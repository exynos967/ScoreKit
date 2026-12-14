import re
from itertools import pairwise
from pathlib import Path

import numpy as np
from scipy import ndimage, signal

from .audio import basic, cached, read


def lrc(path, mode, starts=None):
    if mode not in ("all", "main", "brackets"):
        raise ValueError(f"未知歌词类型: {mode}")
    lines = []
    raw = Path(path).read_text("utf-8-sig")
    offset = re.search(r"\[offset:([+-]?\d+)\]", raw, re.I)
    delta = int(offset[1]) / 1000 if offset else 0
    for row in raw.splitlines():
        tags = list(re.finditer(r"\[(\d+):(\d+(?:\.\d+)?)\]", row))
        if not tags or not row.lstrip().startswith("["):
            continue
        body = row[tags[-1].end() :].strip()
        if mode != "all" and (mode == "brackets") != body.startswith(("（", "(")):
            continue
        chars = "".join(c for c in body if c.isalnum())
        if re.search(r"[^\u3400-\u9fff]", chars):
            raise ValueError(f"请先将非汉字歌词整理成实际唱词: {body}")
        if chars:
            for tag in tags:
                lines.append((int(tag[1]) * 60 + float(tag[2]) + delta, chars))
    if not lines:
        raise ValueError(f"{path} 未找到 {mode} 汉字歌词")
    if starts:
        missing = set(starts) - {f"{t:.3f}" for t, _ in lines}
        if missing:
            raise ValueError(f"找不到要修订的 LRC 时间: {missing}")
        lines = [(float(starts.get(f"{t:.3f}", t)), s) for t, s in lines]
    if any(t < 0 or not np.isfinite(t) for t, _ in lines):
        raise ValueError("行起点应为非负秒数")
    lines.sort()
    if any(a[0] == b[0] for a, b in pairwise(lines)):
        raise ValueError("同一声部存在重复时间戳，请拆分声部或删除译文")
    return lines


def spans(mask):
    return np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)


def split_pitch(f):
    pitch = ndimage.median_filter(f, 9, mode="nearest")
    cuts = [0]
    for i in range(9, len(f) - 8):
        a = np.median(pitch[max(cuts[-1], i - 9) : i])
        b = np.median(pitch[i : i + 7])
        if i - cuts[-1] >= 9 and abs(a - b) >= 1.18 and abs(pitch[i] - b) < 0.48:
            cuts.append(i)
    return cuts + [len(f)]


def vocal(data, config, lines, warnings, timed=None):
    f, conf, energy = data.T
    start = max(0, round(config.get("start", 0) * 100))
    end = min(len(f), round(config.get("end", len(f) / 100) * 100))
    if not 0 <= start < end:
        raise ValueError("声部起止时间超出音频")
    valid = (conf >= config.get("confidence", 0.19)) & (
        energy >= max(0.0001, np.percentile(energy, 99.5) * 0.045)
    )
    valid &= (f >= config.get("low", 36)) & (f <= config.get("high", 90))
    valid[:start] = False
    valid[end:] = False
    ix = np.flatnonzero(valid)
    if len(ix) < 6:
        raise ValueError(f"{config['name']} 没有可靠的有声帧，请检查输入/时间窗")
    smooth = np.interp(np.arange(len(f)), ix, f[ix])
    active = valid.copy()
    for a, b in spans(~valid):
        if a > start and b < end and b - a <= config.get("join_ms", 110) / 10:
            active[a:b] = True
    for a, b in spans(active):
        if b - a < 6:
            active[a:b] = False
    labels = {}
    if timed is not None and set(timed) - {f"{t:.3f}" for t, _ in lines}:
        raise ValueError("对齐文件时间戳过期，修改行起点后请重做 align")
    if lines:
        # LRC 是行锚点；没有对齐模型时仅用局部能量谷估计字头。
        valleys = signal.find_peaks(
            -ndimage.gaussian_filter1d(energy, 1.5), distance=6
        )[0]
        for j, (sec, chars) in enumerate(lines):
            if not start <= round(sec * 100) < end:
                continue
            left = round(sec * 100)
            right = min(
                end, round(lines[j + 1][0] * 100) if j + 1 < len(lines) else end
            )
            sung = np.flatnonzero(active[left:right]) + left
            if len(sung) == 0:
                raise ValueError(f"{sec:.2f}s {chars} 行内无有效音高，请校时或另设声部")
            if right - left < 5 * len(chars):
                raise ValueError(f"{sec:.2f}s 歌词时间窗过短: {chars}")
            keys = None if timed is None else timed.get(f"{sec:.3f}")
            if keys is not None and (
                len(keys) != len(chars) or "".join(k[0] for k in keys) != chars
            ):
                raise ValueError(f"{sec:.2f}s 对齐文件与歌词不一致")
            if keys is not None and any(
                not left <= round(p[1] * 100) < right
                or min(abs(sung - round(p[1] * 100))) > 20
                for p in keys
            ):
                warnings.append(
                    [config["name"], sec, "对齐点偏离发声区，整行退回估算", chars]
                )
                keys = None
            if keys is None:
                warnings.append([config["name"], sec, "歌词为估算字头，需复核", chars])
            prev = left - 5
            for k, char in enumerate(chars):
                if keys is not None:
                    t = round(keys[k][1] * 100)
                    if len(keys[k]) > 2 and keys[k][2] < 0.08:
                        warnings.append(
                            [config["name"], t / 100, "字头置信度偏低", char]
                        )
                    voiced = sung[(sung >= t) & (sung <= t + 10)]
                    if len(voiced) and not active[t]:
                        t = int(voiced[0])
                else:
                    t = int(sung[round((len(sung) - 1) * k / len(chars))])
                    near = valleys[(valleys >= t - 6) & (valleys <= t + 6)]
                    if k and len(near):
                        t = int(near[np.argmin(energy[near])])
                original = t
                t = max(prev + 5, min(t, right - 5 * (len(chars) - k)))
                if original != t:
                    warnings.append([config["name"], t / 100, "字头过密，需校订", char])
                if not active[t]:
                    if min(abs(sung - t)) > 20:
                        raise ValueError(
                            f"{t / 100:.2f}s {char} 离发声区过远，请修订行锚点"
                        )
                    warnings.append([config["name"], t / 100, "字头落在低置信处", char])
                labels[t] = char
                following = sung[(sung >= t) & (sung <= t + 14)]
                active[
                    t : max(t + 5, int(following[0]) + 1 if len(following) else t + 5)
                ] = True
                prev = t
    if lines:
        if not labels:
            raise ValueError("所选声部时间窗没有歌词")
        active[: min(labels)] = False
    notes = []
    for a, b in spans(active):
        fixed = [int(a)] + sorted(t for t in labels if a < t < b) + [int(b)]
        for lo, hi in pairwise(fixed):
            boundaries = [lo + i for i in split_pitch(smooth[lo:hi])]
            for l, r in pairwise(boundaries):
                key = round(float(np.median(smooth[l:r])))
                if (
                    l not in labels
                    and notes
                    and notes[-1]["key"] == key
                    and notes[-1]["end"] == l / 100
                ):
                    notes[-1]["end"] = r / 100
                    continue
                lyric = labels.get(l, "-" if notes and lines else "啦")
                if lyric == "-" and notes and l / 100 - notes[-1]["end"] > 0.15:
                    warnings.append(
                        [config["name"], l / 100, "跨休止延音，核对漏字/串声", "-"]
                    )
                notes.append(dict(start=l / 100, end=r / 100, key=key, lyric=lyric))
    if not notes:
        raise ValueError("没有生成音符，核对歌词时间窗和输入分轨")
    if lines and "".join(n["lyric"] for n in notes if n["lyric"] != "-") != "".join(
        c for t, c in lines if start <= round(t * 100) < end
    ):
        raise ValueError("歌词回读不一致，请检查行时间或声部范围")
    return notes


def instrument(path, name, model, cache, bpm, origin):
    grid = 60 / bpm / 4

    def snap(t):
        return max(0, round((t - origin) / grid) * grid + origin)

    out = []
    if name == "drums":
        y = read(path, 22050)
        for low, high, key in [(35, 130, 36), (160, 380, 38), (6500, 10000, 42)]:
            z = signal.sosfilt(
                signal.butter(3, [low, high], fs=22050, btype="bandpass", output="sos"),
                y,
            )
            e = np.sqrt(np.mean(z[: len(z) // 220 * 220].reshape(-1, 220) ** 2, axis=1))
            delta = np.diff(e, prepend=0)
            ref = np.percentile(delta, 99.8)
            if ref < 0.0005:
                continue
            for i in signal.find_peaks(delta, height=ref * 0.22, distance=9)[0]:
                a = snap(i * 220 / 22050)
                out.append(
                    (a, a + grid, key, int(np.clip(35 + delta[i] / ref * 68, 35, 119)))
                )
    else:
        prob, onset = cached(path, model, cache, basic)
        prob = ndimage.gaussian_filter1d(prob, 0.95, axis=0)
        lower, upper = {"bass": (26, 53), "guitar": (39, 85), "piano": (27, 99)}.get(
            name, (32, 96)
        )
        if name == "bass":
            prob = prob * (
                prob == prob[:, lower - 21 : upper - 20].max(axis=1, keepdims=True)
            )
        for k in range(lower, upper + 1):
            p = prob[:, k - 21]
            hits = signal.find_peaks(
                onset[:, k - 21], height=0.53, prominence=0.18, distance=10
            )[0]
            for a, b in spans(ndimage.maximum_filter1d(p, 5) > 0.28):
                cuts = [a] + list(hits[(hits > a + 8) & (hits < b - 5)]) + [b]
                for i, j in pairwise(cuts):
                    level = float(p[i:j].max())
                    if level < 0.43 or j - i < 6:
                        continue
                    u = snap((i + 2) * 256 / 22050)
                    out.append(
                        (
                            u,
                            max(u + grid, snap((j - 2) * 256 / 22050)),
                            k,
                            round(35 + 70 * level),
                        )
                    )
    result = []
    for a, b, k, v in sorted(out, key=lambda item: (item[2], item[0])):
        if result and result[-1]["key"] == k and result[-1]["end"] > a:
            if result[-1]["start"] == a:
                continue
            result[-1]["end"] = a
        result.append(dict(start=float(a), end=float(b), key=k, velocity=v))
    return sorted(result, key=lambda n: n["start"])
