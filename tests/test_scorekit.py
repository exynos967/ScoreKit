import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

import mido
import numpy as np
import soundfile as sf

from scorekit.audio import tempo
from scorekit.project import BLICK, build, encode, load, save
from scorekit.review import apply_patch, audit, window
from scorekit.transcribe import lrc, vocal


class Workflow(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.d = Path(folder.name)
        self.path = self.d / "score.json"
        t = np.arange(200) / 100
        sample = np.c_[
            69 + 0.24 * np.sin(32 * t), np.ones(len(t)), np.full(len(t), 0.1)
        ]
        np.save(self.d / "voice.npy", sample)
        audio = self.d / "伴奏.wav"
        sf.write(audio, np.zeros(88200), 44100)
        n = [
            dict(start=0.10, end=0.45, key=69, lyric="笑"),
            dict(start=0.45, end=0.70, key=71, lyric="着"),
            dict(start=0.70, end=1.1, key=72, lyric="-"),
        ]
        self.score = dict(
            bpm=120,
            voices=[
                dict(name=k, notes=deepcopy(n), frames="voice.npy")
                for k in ["主唱", "副旋律"]
            ],
            instruments={"drums": [dict(start=0.12, end=0.20, key=36, velocity=91)]},
            backing=str(audio),
        )
        save(self.path, self.score)

    def test_roundtrip(self):
        build(self.path, self.d / "v1")
        s = self.d / "v1/vocals.svp"
        self.assertEqual(len(audit(s)["tracks"]), 2)
        m = mido.MidiFile(self.d / "v1/score.mid", charset="utf-8")
        self.assertEqual(
            [next(e.channel for e in tr if e.type == "note_on") for tr in m.tracks[1:]],
            [0, 1, 9],
        )
        self.assertEqual(
            [e.text for e in m.tracks[1] if e.type == "lyrics"], ["笑", "着", "-"]
        )
        with self.assertRaises(FileExistsError):
            build(self.path, self.d / "v1")

    def test_patch_preserves_unrelated(self):
        build(self.path, self.d / "v1")
        s = self.d / "v1/vocals.svp"
        old = load(s)
        old["tracks"][0]["mainGroup"]["parameters"]["tension"]["points"] = [0, 0.2]
        s.write_bytes(encode(old))
        window(s, 0, 0.40, 0.73, self.d / "w")
        patch = load(self.d / "w/patch.json")
        patch["reason"] = "验证低起和连滑"
        patch["pitch"] = [[0.41, 69], [0.47, 69.3], [0.58, 71], [0.70, 72]]
        patch["notes"][1]["attributes"]["tF0Offset"] = 0.04
        save(self.d / "apply.json", patch)
        apply_patch(self.d / "apply.json", self.d / "v2")
        new = load(self.d / "v2/vocals.svp")
        self.assertEqual(old["tracks"][1:], new["tracks"][1:])

        def outside(doc):
            params = doc["tracks"][0]["mainGroup"]["parameters"]
            points = params.pop("pitchDelta")["points"]
            return [
                (t, y)
                for t, y in zip(points[::2], points[1::2])
                if t < round(0.41 * 960) * BLICK or t > round(0.70 * 960) * BLICK
            ]

        self.assertEqual(outside(old), outside(new))
        self.assertEqual(
            new["tracks"][0]["mainGroup"]["notes"][1]["attributes"].pop("tF0Offset"),
            0.04,
        )
        self.assertEqual(old, new)
        s.write_bytes(s.read_bytes() + b"\0")
        with self.assertRaisesRegex(ValueError, "SHA256"):
            apply_patch(self.d / "apply.json", self.d / "v3")

    def test_lyric_routing_and_silence(self):
        p = self.d / "input.lrc"
        p.write_text("[00:00.15]我爱你\n[00:00.36]（相遇）\n", encoding="utf-8")
        self.assertEqual(lrc(p, "brackets", {"0.360": 0.26}), [(0.26, "相遇")])
        data = np.tile([68, 0.93, 0.1], (120, 1))
        data[50:85, 1:] = 0
        notes = vocal(data, {"name": "女声"}, lrc(p, "main"), [])
        self.assertEqual(
            "".join(n["lyric"] for n in notes if n["lyric"] != "-"), "我爱你"
        )
        self.assertTrue(
            any(y["start"] - x["end"] > 0.2 for x, y in zip(notes, notes[1:]))
        )

    def test_patch_does_not_drop_boundary_notes(self):
        build(self.path, self.d / "v1")
        window(self.d / "v1/vocals.svp", 0, 0.44, 0.74, self.d / "window")
        patch = load(self.d / "window/patch.json")
        patch["notes"].pop(0)
        patch["reason"] = "误丢边界"
        save(self.d / "bad.json", patch)
        with self.assertRaisesRegex(ValueError, "remove_ids"):
            apply_patch(self.d / "bad.json", self.d / "bad")
        self.assertFalse((self.d / "bad").exists())

    def test_lyrics_never_silently_disappear(self):
        p = self.d / "bad.lrc"
        for text in (
            "[offset:-500]\n[00:00.10]你",
            "[00:00.00]你かな好",
            "[00:00.00]你２好",
        ):
            p.write_text(text, encoding="utf-8")
            with self.assertRaises(ValueError):
                lrc(p, "all")

    def test_bad_ctc_anchor(self):
        y = np.tile([68, 0.93, 0.1], (600, 1))
        y[:500, 1:] = 0
        warnings = []
        n = vocal(y, {"name": "主"}, [(1, "唱")], warnings, {"1.000": [["唱", 1.01]]})
        self.assertGreaterEqual(n[0]["start"], 5)
        self.assertTrue(warnings)

    def test_tempo(self):
        y = np.zeros(16000 * 16)
        for i in range(0, len(y), 8000):
            y[i : i + 100] = np.hanning(100)
        p = self.d / "120.wav"
        sf.write(p, y, 16000)
        self.assertTrue(any(abs(x - 120) < 0.3 for x in tempo(p)))
