import json
from pathlib import Path

import mido
import numpy as np
import soundfile as sf
from scipy import ndimage

from .audio import cached, digest, rmvpe
from .transcribe import instrument, lrc, vocal

PPQ = 480
BLICK = 1470000
PROGRAM = {"bass": 33, "guitar": 27, "piano": 0, "other": 48, "drums": 0}


def save(path, obj):
    with Path(path).open("x", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)


def load(path):
    return json.loads(Path(path).read_bytes().rstrip(b"\0").decode("utf-8-sig"))


def draft(path, out):
    cfg = load(path)
    bpm = float(cfg["bpm"])
    if not 20 <= bpm <= 400:
        raise ValueError("需确认恒定 BPM，支持 20..400")

    def resolve(name):
        return (path.parent / name).resolve(strict=True)

    voices = cfg["voices"]
    if not voices or len(voices) > 8:
        raise ValueError("需要 1–8 条独立人声")
    cache = out.parent / "cache"
    score = {
        "bpm": bpm,
        "backing": str(resolve(cfg["backing"])) if cfg.get("backing") else None,
        "voices": [],
        "instruments": {},
    }
    warnings = []
    frames = []
    for v in voices:
        p = resolve(v["audio"])
        if (
            score["backing"]
            and abs(sf.info(p).duration - sf.info(score["backing"]).duration) > 0.5
        ):
            raise ValueError(f"{p} 时长与伴奏相差超过 0.5s，请先从同一零点补齐分轨")
        data = cached(p, resolve(cfg["rmvpe"]), cache, rmvpe)
        frames.append(data)
        lines = (
            lrc(resolve(v["lrc"]), v.get("lines", "all"), v.get("line_starts"))
            if v.get("lrc")
            else []
        )
        timed = load(resolve(v["timing"])) if v.get("timing") else None
        notes = vocal(data, v, lines, warnings, timed)
        score["voices"].append(
            dict(name=v["name"], audio=str(p), sha256=digest(p), notes=notes)
        )
        print(v["name"], len(notes), "音符")
    for name, file in cfg.get("instruments", {}).items():
        if name not in PROGRAM:
            raise ValueError(f"不支持的乐器: {name}")
        model = None if name == "drums" else resolve(cfg["basic_pitch"])
        notes = instrument(
            resolve(file), name, model, cache, bpm, float(cfg.get("beat_origin", 0))
        )
        print(name, len(notes), "音符")
        score["instruments"][name] = notes
    out.mkdir(parents=True, exist_ok=False)
    for i, data in enumerate(frames):
        np.save(out / f"voice{i}.npy", data)
        score["voices"][i]["frames"] = f"voice{i}.npy"
    save(out / "score.json", score)
    save(out / "review.json", warnings)
    save(
        out / "input.json",
        dict(
            config=cfg,
            source=str(path.resolve()),
            models={
                k: digest(resolve(cfg[k]))
                for k in ("rmvpe", "basic_pitch")
                if cfg.get(k)
            },
        ),
    )


def ticks(n, bpm):
    start, end = [round(n[k] * PPQ * bpm / 60) for k in ("start", "end")]
    if (
        start < 0
        or end <= start
        or not isinstance(n["key"], int)
        or not 0 <= n["key"] <= 127
    ):
        raise ValueError(f"音符越界或时值错误: {n}")
    return start, end


def midi(score, path):
    bpm = score["bpm"]
    song = mido.MidiFile(type=1, ticks_per_beat=PPQ, charset="utf-8")
    meta = song.add_track("Tempo")
    meta.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(bpm)))
    meta.append(mido.MetaMessage("time_signature", numerator=4, denominator=4))
    tracks = [(v["name"], v["notes"], 73) for v in score["voices"]]
    tracks += [(k, notes, PROGRAM[k]) for k, notes in score["instruments"].items()]
    for idx, (title, notes, program) in enumerate(tracks):
        ch = (
            9
            if idx >= len(score["voices"]) and title == "drums"
            else idx + int(idx >= 9)
        )
        track = song.add_track(title)
        if ch != 9:
            track.append(mido.Message("program_change", channel=ch, program=program))
        events = []
        for n in notes:
            a, b = ticks(n, bpm)
            if "lyric" in n:
                events.append((a, 1, mido.MetaMessage("lyrics", text=n["lyric"])))
            events.append(
                (
                    a,
                    2,
                    mido.Message(
                        "note_on",
                        channel=ch,
                        note=n["key"],
                        velocity=n.get("velocity", 85),
                    ),
                )
            )
            events.append(
                (b, 0, mido.Message("note_off", channel=ch, note=n["key"], velocity=0))
            )
        prev = 0
        for t, _, msg in sorted(events, key=lambda e: e[:2]):
            track.append(msg.copy(time=t - prev))
            prev = t
    song.save(path)
    check = mido.MidiFile(path, charset="utf-8")
    for tr, (_, notes, _) in zip(check.tracks[1:], tracks, strict=True):
        if [m.text for m in tr if m.type == "lyrics"] != [
            n["lyric"] for n in notes if "lyric" in n
        ]:
            raise ValueError("MIDI 歌词回读失败")
        if sum(m.type == "note_on" and m.velocity > 0 for m in tr) != len(notes):
            raise ValueError("MIDI 音符回读失败")


def simulator(doc, index):
    from libresvip.core.time_sync import TimeSynchronizer
    from libresvip.model.base import SongTempo
    from libresvip.model.synthv_pitch import SynthVPitchSimulator
    from libresvip.plugins.svp.model import SVProject
    from libresvip.plugins.svp.param_expression import to_note_struct

    tr = SVProject.model_validate_json(encode(doc).rstrip(b"\0")).tracks[index]
    sync = TimeSynchronizer([SongTempo(position=0, bpm=constant_bpm(doc))])
    voice = tr.main_ref.voice.to_attributes()
    seq = []
    for n in tr.main_group.notes:
        n.merge_attributes(voice)
        seq.append(to_note_struct(n, sync, n.attributes))
    return SynthVPitchSimulator(sync, seq)


def constant_bpm(doc):
    tempo = doc["time"]["tempo"]
    if len(tempo) != 1 or tempo[0]["position"] != 0 or not 20 <= tempo[0]["bpm"] <= 400:
        raise ValueError("当前仅支持从零点开始的恒定速度")
    return tempo[0]["bpm"]


def pit(doc, i, data):
    track = doc["tracks"][i]
    notes = track["mainGroup"]["notes"]
    model = simulator(doc, i)
    tps = constant_bpm(doc) * PPQ / 60
    points = []
    for j, n in enumerate(notes):
        a, b = [round(t / BLICK) for t in (n["onset"], n["onset"] + n["duration"])]
        pos = np.arange(a, b, max(1, round(0.005 * tps)))
        ix = np.rint(pos * 100 / tps).astype(int).clip(0, len(data) - 1)
        pitch, conf, level = data[ix].T
        base = np.array([model.pitch_at_ticks(int(t)) for t in pos])
        diff = 100 * pitch - base
        good = (conf > 0.19) & (level > 0.001) & (abs(diff) < 225)
        # 只拟合同一枚音符内可靠的残差；换气和声部交叉不强行外推。
        residual = np.zeros(len(pos))
        if good.any():
            residual = np.interp(pos, pos[good], diff[good])
            dist = ndimage.distance_transform_edt(~good) * 0.005
            residual *= np.clip(1 - dist / 0.05, 0, 1)
            residual = ndimage.gaussian_filter1d(residual, 2)
            residual *= np.clip(np.minimum(pos - a, b - pos) / (0.03 * tps), 0, 1)
        for t, d in zip(pos, residual):
            points.extend([int(t) * BLICK, round(float(d), 2)])
        if j + 1 == len(notes) or notes[j + 1]["onset"] > b * BLICK:
            points.extend([b * BLICK, 0])
    track["mainGroup"]["parameters"]["pitchDelta"] = {
        "mode": "linear",
        "points": points,
    }


def build(path, out):
    import tempfile

    from libresvip.model.base import (
        InstrumentalTrack,
        Note,
        Project,
        SingingTrack,
        SongTempo,
        TimeSignature,
    )
    from libresvip.plugins.svp.options import SVProjectVersionCompatibility as V
    from libresvip.plugins.svp.synthv_studio_converter import (
        SynthVStudioConverter as Converter,
    )

    score = load(path)
    bpm = score["bpm"]
    proj = Project(
        song_tempo_list=[SongTempo(bpm=bpm)], time_signature_list=[TimeSignature()]
    )
    for v in score["voices"]:
        track = SingingTrack(title=v["name"])
        prev = 0
        for n in v["notes"]:
            a, b = ticks(n, bpm)
            if a < prev or not n["lyric"].strip():
                raise ValueError(f"重叠或空歌词: {n}")
            track.note_list.append(
                Note(start_pos=a, length=b - a, key_number=n["key"], lyric=n["lyric"])
            )
            prev = b
        if not track.note_list:
            raise ValueError("空人声轨")
        proj.track_list.append(track)
    if score.get("backing"):
        p = Path(score["backing"]).resolve(strict=True)
        proj.track_list.append(
            InstrumentalTrack(title="伴奏", audio_file_path=str(p), offset=0)
        )
    with tempfile.TemporaryDirectory() as work:
        tmp = Path(work) / "base.svp"
        Converter.dump(
            tmp,
            proj,
            {
                "version_compatibility": V.BETWEEN_1_10_0_AND_1_11_2,
                "down_sample": 0,
                "vibrato": "none",
            },
        )
        doc = load(tmp)
    for i, v in enumerate(score["voices"]):
        ns = doc["tracks"][i]["mainGroup"]["notes"]
        for n, raw in zip(ns, v["notes"], strict=True):
            n["lyrics"] = raw["lyric"]
            n["phonemes"] = raw.get("phonemes", "")
            n["attributes"].update(raw.get("attributes", {}))
        for l, r in zip(ns, ns[1:]):
            if l["onset"] + l["duration"] == r["onset"] and l["pitch"] != r["pitch"]:
                width = min(
                    0.05 + 0.008 * abs(l["pitch"] - r["pitch"]),
                    0.6 * min(l["duration"], r["duration"]) / BLICK / (bpm * 8),
                )
                l["attributes"].setdefault("tF0Right", round(width, 4))
                r["attributes"].setdefault("tF0Left", round(width, 4))
        pit(doc, i, np.load(path.parent / v["frames"], allow_pickle=False))
    if score.get("backing"):
        doc["tracks"][-1]["mainRef"]["audio"]["duration"] = sf.info(
            score["backing"]
        ).duration
    out.mkdir(parents=True, exist_ok=False)
    svp = out / "vocals.svp"
    svp.write_bytes(encode(doc))
    midi(score, out / "score.mid")
    from .review import audit

    save(out / "audit.json", audit(svp))
    save(out / "provenance.json", dict(source=str(path.resolve()), sha256=digest(path)))


def encode(doc):
    return (
        json.dumps(
            doc, ensure_ascii=True, separators=(",", ":"), allow_nan=False
        ).encode()
        + b"\0"
    )
