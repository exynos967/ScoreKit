"""独立的可选音频环境；主工程无需安装 PyTorch。"""

import json

import soundfile as sf
import torch
from pypinyin import lazy_pinyin

from .audio import read
from .transcribe import lrc


def align(config, track, weights, dest):
    import torchaudio

    if weights.name != "model.pt" or not weights.is_file():
        raise ValueError("指定本地 MMS_FA model.pt")
    voices = json.loads(config.read_text("utf-8-sig"))["voices"]
    if not 0 <= track < len(voices):
        raise ValueError("轨号越界")
    v = voices[track]
    lines = lrc(config.parent / v["lrc"], v.get("lines", "all"), v.get("line_starts"))
    y = read(config.parent / v["audio"], 16000)
    torch.set_num_threads(5)
    bundle = torchaudio.pipelines.MMS_FA
    model = bundle.get_model(
        dl_kwargs={"model_dir": str(weights.resolve().parent), "weights_only": True}
    )
    tokenize = bundle.get_tokenizer()
    aligner = bundle.get_aligner()
    result = {}
    with torch.inference_mode():
        for j, (a, chars) in enumerate(lines):
            if not v.get("start", 0) <= a < v.get("end", len(y) / 16000):
                continue
            b = min(
                lines[j + 1][0] if j + 1 < len(lines) else len(y) / 16000,
                v.get("end", len(y) / 16000),
                a + 25,
            )
            clip = y[round(a * 16000) : round(b * 16000)]
            tokens = tokenize(lazy_pinyin(chars))
            if len(clip) < max(800, 320 * (sum(map(len, tokens)) + 2)):
                print("行过短，降级到估算", a, chars)
                continue
            emission = model(torch.from_numpy(clip)[None])[0][0]
            try:
                spans = aligner(emission, tokens)
            except RuntimeError as err:
                print("对齐失败，需复核", a, err)
                continue
            result[f"{a:.3f}"] = [
                [char, round(a + s[0].start * 0.02, 3), round(s[0].score, 4)]
                for char, s in zip(chars, spans, strict=True)
            ]
    if not result:
        raise ValueError("没有可用行，请检查 LRC 与音频")
    with dest.open("x", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print("对齐行数", len(result), dest)


def separate(path, out, device):
    import numpy as np
    from demucs.apply import apply_model
    from demucs.pretrained import get_model
    from scipy import signal

    x, sr = sf.read(path, dtype="float32", always_2d=True)
    if x.shape[1] not in (1, 2):
        raise ValueError("仅支持单/双声道")
    torch.set_num_threads(6)
    model = get_model("htdemucs_6s").eval().to(device)
    if sr != model.samplerate:
        x = signal.resample_poly(x, model.samplerate, sr, axis=0)
    if x.shape[1] == 1:
        x = np.repeat(x, 2, axis=1)
    w = torch.from_numpy(x.T.copy())
    ref = w.mean(0)
    if not torch.isfinite(w).all() or ref.std() < 1e-7:
        raise ValueError("无有效中心声道")
    with torch.inference_mode():
        stems = (
            apply_model(
                model,
                ((w - ref.mean()) / ref.std())[None],
                device=device,
                shifts=0,
                overlap=0.25,
                progress=True,
            )[0].cpu()
            * ref.std()
            + ref.mean()
        )
    out.mkdir(parents=True, exist_ok=False)
    for name, y in zip(model.sources, stems, strict=True):
        sf.write(out / (name + ".wav"), y.numpy().T, model.samplerate, subtype="FLOAT")
    print(out.resolve())
