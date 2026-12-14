import csv
import uuid
from copy import deepcopy
from itertools import pairwise
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.interpolate import PchipInterpolator

from .audio import digest, read, rmvpe
from .project import BLICK, PPQ, constant_bpm, encode, load, midi, save, simulator


def check_doc(doc):
    bpm = constant_bpm(doc)
    if doc["version"] >= 200 or doc["time"]["meter"] != [
        {"index": 0, "numerator": 4, "denominator": 4}
    ]:
        raise ValueError("仅支持 SynthV 1、4/4 工程")
    for tr in doc["tracks"]:
        ref = tr["mainRef"]
        if ref["isInstrumental"]:
            continue
        if tr.get("groups") or ref.get("blickOffset", 0) or ref.get("pitchOffset", 0):
            raise ValueError("暂不支持音符组引用、移调或非零人声轨偏移")
        ns = tr["mainGroup"]["notes"]
        if (
            tr["mainGroup"].get("pitchControls")
            or len({n.get("uuid") for n in ns}) != len(ns)
            or any(not n.get("uuid") for n in ns)
        ):
            raise ValueError("只支持带唯一音符 UUID 的 SVP1 参数曲线工程")
        last = 0
        for n in ns:
            if (
                n["onset"] < last
                or n["duration"] <= 0
                or not 0 <= n["pitch"] <= 127
                or not n["lyrics"].strip()
            ):
                raise ValueError(f"音符重叠、时值/歌词/音高异常: {n}")
            last = n["onset"] + n["duration"]
        p = tr["mainGroup"]["parameters"]["pitchDelta"]["points"]
        if (
            len(p) % 2
            or not np.isfinite(p).all()
            or any(a >= b for a, b in pairwise(p[::2]))
        ):
            raise ValueError("PIT 时间非递增或数值无效")
    return bpm * PPQ / 60


def parsed(path):
    from libresvip.plugins.svp.synthv_studio_converter import SynthVStudioConverter

    return SynthVStudioConverter.load(path, {"pitch": "full"})


def audit(path):
    doc = load(path)
    tps = check_doc(doc)
    model = parsed(path)
    report = {
        "file": str(path.resolve()),
        "sha256": digest(path),
        "bpm": constant_bpm(doc),
        "tracks": [],
        "review": [],
    }
    if abs(model.song_tempo_list[0].bpm - report["bpm"]) > 0.001:
        raise ValueError("速度回读失败")
    for i, (tr, sv) in enumerate(zip(doc["tracks"], model.track_list, strict=True)):
        ref = tr["mainRef"]
        if ref["isInstrumental"]:
            if sv.offset != 0 or not Path(sv.audio_file_path).is_file():
                raise ValueError(f"伴奏引用丢失或起点偏移: {sv.audio_file_path}")
            report["backing"] = sv.audio_file_path
            continue
        g = tr["mainGroup"]
        ns = g["notes"]
        review = report["review"]
        for n, r in zip(ns, sv.note_list, strict=True):
            if (
                (n["pitch"], n["lyrics"]) != (r.key_number, r.lyric)
                or abs(n["onset"] / BLICK - r.start_pos) > 1
                or abs((n["onset"] + n["duration"]) / BLICK - r.end_pos) > 1
            ):
                raise ValueError(f"回读音符不一致: {n}")
            t = n["onset"] / BLICK / tps
            if n["duration"] / BLICK / tps < 0.065:
                review.append([i, round(t, 3), "短音", n["lyrics"]])
        for a, b in pairwise(ns):
            t = b["onset"] / BLICK / tps
            gap = (b["onset"] - a["onset"] - a["duration"]) / BLICK / tps
            if 0 < gap < 0.23 or (gap > 0 and b["lyrics"] == "-"):
                review.append(
                    [
                        i,
                        round(t, 3),
                        "字间空隙 ms",
                        round(gap * 1000),
                        a["lyrics"] + b["lyrics"],
                    ]
                )
            if gap < 0.06 and abs(a["pitch"] - b["pitch"]) >= 8:
                review.append([i, round(t, 3), "大跳", a["pitch"], b["pitch"]])
        p = g["parameters"]["pitchDelta"]["points"]
        report["tracks"].append(
            dict(index=i, name=tr["name"], notes=len(ns), pit=len(p) // 2)
        )
        if not any(p[1::2]):
            review.append([i, 0, "PIT 为空或全零"])
        last = -1
        ends = np.asarray([(n["onset"] + n["duration"]) / BLICK for n in ns])
        starts = np.asarray([n["onset"] / BLICK for n in ns])
        for a, b in pairwise(sv.edited_params.pitch.points.root):
            if min(a.y, b.y) <= 0 or not 0 < b.x - a.x <= 0.015 * tps:
                continue
            t = (b.x - 1920) / tps
            if abs(a.y - b.y) * tps / (b.x - a.x) > 10500 and t - last > 0.08:
                # 模拟器会在休止中央切换基准音，静音中的跳变不记作破音。
                idx = np.searchsorted(ends, b.x - 1920)
                if idx >= len(ns) or starts[idx] > b.x - 1920:
                    continue
                review.append(
                    [
                        i,
                        round(t, 3),
                        "实音高陡变，音分/10ms",
                        round(abs(a.y - b.y) * tps / (b.x - a.x) * 0.01),
                    ]
                )
                last = t
    return report


def select(doc, i, a, b):
    tps = check_doc(doc)
    if (
        not 0 <= i < len(doc["tracks"])
        or doc["tracks"][i]["mainRef"]["isInstrumental"]
        or not 0 <= a < b
    ):
        raise ValueError("请指定有效人声轨和时间窗")
    ns = doc["tracks"][i]["mainGroup"]["notes"]
    ids = [
        j
        for j, n in enumerate(ns)
        if n["onset"] < b * tps * BLICK
        and (n["onset"] + n["duration"]) > a * tps * BLICK
    ]
    if not ids:
        raise ValueError("时间窗内没有音符")
    return ns, ids, tps


def window(path, i, a, b, out, audio=None, model=None):
    doc = load(path)
    ns, ids, tps = select(doc, i, a, b)
    notes = []
    for j in ids:
        n = ns[j]
        notes.append(
            dict(
                id=n["uuid"],
                start=n["onset"] / (BLICK * tps),
                end=(n["onset"] + n["duration"]) / (BLICK * tps),
                key=n["pitch"],
                lyric=n["lyrics"],
                attributes=n["attributes"],
                phonemes=n.get("phonemes", ""),
            )
        )
    patch = dict(
        source=str(path.resolve()),
        sha256=digest(path),
        track=i,
        window=[a, b],
        reason="",
        remove_ids=[],
        notes=notes,
        pitch=[],
    )
    pts = [
        ((p.x - 1920) / tps, p.y / 100)
        for p in parsed(path).track_list[i].edited_params.pitch.points.root
        if p.y > 0
    ]
    out.mkdir(parents=True, exist_ok=False)
    save(out / "patch.json", patch)
    ref = None
    if audio:
        y = read(audio, 16000, a, b)
        sf.write(out / "reference.wav", y, 16000, subtype="FLOAT")
        if model:
            ref = rmvpe(y, model)
    with (out / "compare.csv").open("x", encoding="utf-8", newline="") as file:
        w = csv.writer(file)
        w.writerow(
            [
                "second",
                "lyric",
                "key",
                "svp_midi",
                "rmvpe_midi",
                "confidence",
                "rms",
                "difference_cents",
            ]
        )
        t, y = np.array(pts).T if pts else (np.array([]), np.array([]))
        for k, pos in enumerate(np.arange(a, b, 0.01)):
            n = next((x for x in notes if x["start"] <= pos < x["end"]), None)
            j = np.searchsorted(t, pos)
            sv = (
                round(float(np.interp(pos, t, y)), 3)
                if n and j and j < len(t) and t[j] - t[j - 1] < 0.04
                else None
            )
            row = [
                round(float(pos), 3),
                n["lyric"] if n else "",
                n["key"] if n else "",
                sv,
            ]
            if ref is not None and k < len(ref):
                f, c, e = ref[k]
                valid = c >= 0.2 and e > 0.001
                row.extend(
                    [
                        round(f, 3) if valid else "",
                        round(c, 3),
                        round(e, 5),
                        round((sv - f) * 100) if valid and sv else "",
                    ]
                )
            else:
                row.extend([""] * 4)
            w.writerow(row)


def compare(before, after):
    """只在两次回读共有的可靠有声帧上比较，另列缺失帧，防止删音换分。"""

    def frames(folder):
        with (folder / "compare.csv").open(encoding="utf-8") as f:
            return {r["second"]: r for r in csv.DictReader(f)}

    left, right = frames(before), frames(after)
    if (
        not left
        or left.keys() != right.keys()
        or load(before / "patch.json")["track"] != load(after / "patch.json")["track"]
    ):
        raise ValueError("轨号或时间窗不同")
    # FLOAT WAV 可含带时间戳的 PEAK 块。比较解码后的样本，忽略容器元数据。
    x, sr = sf.read(before / "reference.wav", dtype="float32")
    y, sr2 = sf.read(after / "reference.wav", dtype="float32")
    if sr != sr2 or not np.array_equal(x, y):
        raise ValueError("参考音频不同，不可比较")
    if any(left[k]["rmvpe_midi"] != right[k]["rmvpe_midi"] for k in left):
        raise ValueError("参考基频不同，不可比较")
    valid = [
        k for k, r in left.items() if r["rmvpe_midi"] and float(r["confidence"]) >= 0.5
    ]
    common = [
        k for k in valid if left[k]["difference_cents"] and right[k]["difference_cents"]
    ]
    if len(common) < 5:
        raise ValueError("共同可靠帧不足，先检查窗口、模型与参考声部")
    result = {"reliable_frames": len(valid), "common_frames": len(common)}
    for label, rows in [("before", left), ("after", right)]:
        err = np.abs([float(rows[k]["difference_cents"]) for k in common])
        result[label] = {
            "missing_frames": sum(not rows[k]["svp_midi"] for k in valid),
            "median_abs_cents": float(np.median(err)),
            "p90_abs_cents": round(float(np.percentile(err, 90)), 2),
            "over_100_cents": int(sum(err > 100)),
        }
    return result


def repitch(doc, i, anchors, tps, a, b):
    curve = doc["tracks"][i]["mainGroup"]["parameters"]["pitchDelta"]
    if curve["mode"] != "linear":
        raise ValueError("补丁只支持 linear PIT")
    old = np.asarray(curve["points"]).reshape(-1, 2)
    x, y = old.T
    t, keys = np.array(anchors, dtype=float).T
    ticks = np.rint(t * tps).astype(int)
    if len(ticks):
        ticks[0] = max(ticks[0], int(np.ceil(a * tps)))
        ticks[-1] = min(ticks[-1], int(np.floor(b * tps)))
    if (
        len(t) < 3
        or not np.isfinite([t, keys]).all()
        or np.any(np.diff(ticks) <= 0)
        or min(keys) < 0
        or max(keys) > 127
        or t[0] < a
        or t[-1] > b
    ):
        raise ValueError("需至少 3 个窗内严格递增的 [秒,绝对 MIDI 音高] 锚点")
    model = simulator(doc, i)
    ns = doc["tracks"][i]["mainGroup"]["notes"]
    for left, right in pairwise(ns):
        gap_start = (left["onset"] + left["duration"]) / BLICK
        gap_end = right["onset"] / BLICK
        if gap_start < gap_end and max(ticks[0], gap_start) < min(ticks[-1], gap_end):
            raise ValueError("禁止跨休止拟合音高，请分开处理")
    # 区间边界沿用原偏差，避免局部编辑产生新折角。
    for k in (0, -1):
        keys[k] = (
            model.pitch_at_ticks(int(ticks[k]))
            + (np.interp(ticks[k] * BLICK, x, y) if len(x) else 0)
        ) / 100
    grid = np.union1d(ticks, np.arange(ticks[0], ticks[-1], max(1, round(tps * 0.003))))
    cents = PchipInterpolator(ticks, keys)(grid) * 100
    delta = cents - np.array([model.pitch_at_ticks(int(k)) for k in grid])
    if not np.isfinite(delta).all() or max(abs(delta)) > 350:
        raise ValueError("局部 PIT 超出 350 音分，请调整音符或增加延音后再拟合")
    start, stop = map(int, [ticks[0] * BLICK, ticks[-1] * BLICK])
    inside = [
        z for k, d in zip(grid, delta) for z in (int(k) * BLICK, round(float(d), 3))
    ]
    p = curve["points"]
    curve["points"] = (
        p[: 2 * np.searchsorted(x, start)]
        + inside
        + p[2 * np.searchsorted(x, stop, side="right") :]
    )


def apply_patch(patch_file, out):
    patch = load(patch_file)
    src = patch_file.parent / patch["source"]
    if digest(src) != patch["sha256"]:
        raise ValueError("基版 SHA256 已变化，重新生成 window，禁止套旧补丁")
    if not patch["reason"].strip():
        raise ValueError("请填写 reason，记录证据和修改理由")
    doc = load(src)
    if patch.get("notes") is None:
        raise ValueError("缺少音符清单")
    i = patch["track"]
    a, b = patch["window"]
    ns, ids, tps = select(doc, i, a, b)
    original = {ns[j]["uuid"]: ns[j] for j in ids}
    kept = {item["id"] for item in patch["notes"] if item["id"] != "new"}
    removed = set(patch.get("remove_ids", []))
    if kept & removed or kept | removed != set(original):
        raise ValueError("选区 ID 不匹配；不得遗漏音符，明确删除请填写 remove_ids")
    selected = []
    for item in patch["notes"]:
        if item["id"] == "new":
            n = {
                "uuid": str(uuid.uuid4()),
                "musicalType": "singing",
                "instantMode": False,
            }
        else:
            n = deepcopy(original[item["id"]])
        if not isinstance(item["key"], int) or not item["lyric"].strip():
            raise ValueError("key 必须是整数，歌词不能为空")
        n["onset"] = round(item["start"] * tps * BLICK)
        n["duration"] = round(item["end"] * tps * BLICK) - n["onset"]
        n.update(
            pitch=item["key"],
            lyrics=item["lyric"],
            attributes=item["attributes"],
            phonemes=item["phonemes"],
        )
        selected.append(n)
    if not selected or len({n["uuid"] for n in selected}) != len(selected):
        raise ValueError("选区不能为空或使用重复 ID")
    if selected[0]["onset"] < min(
        ns[ids[0]]["onset"], round(a * tps * BLICK)
    ) or selected[-1]["onset"] + selected[-1]["duration"] > max(
        ns[ids[-1]]["onset"] + ns[ids[-1]]["duration"], round(b * tps * BLICK)
    ):
        raise ValueError("越过选区，请扩大 window")
    ns[ids[0] : ids[-1] + 1] = selected
    check_doc(doc)
    if patch["pitch"]:
        repitch(doc, i, patch["pitch"], tps, a, b)
    out.mkdir(parents=True, exist_ok=False)
    target = out / "vocals.svp"
    target.write_bytes(encode(doc))
    report = audit(target)
    save(out / "patch.json", dict(patch, source=str(src.resolve())))
    save(out / "audit.json", report)
    tracks = []
    for tr in doc["tracks"]:
        if not tr["mainRef"]["isInstrumental"]:
            notes = [
                dict(
                    start=n["onset"] / BLICK / tps,
                    end=(n["onset"] + n["duration"]) / BLICK / tps,
                    key=n["pitch"],
                    lyric=n["lyrics"],
                )
                for n in tr["mainGroup"]["notes"]
            ]
            tracks.append(dict(name=tr["name"], notes=notes))
    midi(dict(bpm=constant_bpm(doc), voices=tracks, instruments={}), out / "vocals.mid")
