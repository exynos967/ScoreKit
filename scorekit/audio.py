import hashlib
import math
from functools import lru_cache
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import fft, signal


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path, rate, start=0, end=None):
    info = sf.info(path)
    sr = info.samplerate
    x, _ = sf.read(
        path,
        dtype="float32",
        always_2d=True,
        start=round(start * sr),
        stop=None if end is None else round(end * sr),
    )
    if not len(x) or not np.isfinite(x).all():
        raise ValueError(f"空音频或非有限值: {path}")
    y = x.mean(axis=1)
    if rate == sr:
        return y
    g = math.gcd(rate, sr)
    return signal.resample_poly(y, rate // g, sr // g)


def tempo(path):
    y = read(path, 11025)
    if len(y) < 11025 * 4:
        return []
    _, t, z = signal.stft(y, 11025, nperseg=1024, noverlap=914)
    flux = np.maximum(0, np.diff(np.log1p(1000 * abs(z)), axis=1)).mean(axis=0)
    n = max(120000, len(flux))
    v = abs(fft.rfft(flux - flux.mean(), n=n))
    bpm = fft.rfftfreq(n, t[1]) * 60
    peaks = signal.find_peaks(v)[0]
    peaks = peaks[(bpm[peaks] >= 55) & (bpm[peaks] <= 205)]
    return [round(float(bpm[i]), 2) for i in sorted(peaks, key=lambda i: -v[i])[:5]]


@lru_cache(maxsize=2)
def session(path):
    import onnxruntime as rt

    options = rt.SessionOptions()
    options.intra_op_num_threads = 4
    return rt.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


def rmvpe(y, model):
    # 与原工程相同的 HTK 频率刻度、Slaney 面积归一化；输入为 16 kHz 单声道。
    net = session(model)
    freq = np.linspace(0, 8000, 513)
    edges = 700 * (
        10 ** np.linspace(np.log10(1 + 30 / 700), np.log10(1 + 8000 / 700), 130) - 1
    )
    slopes = freq[None, :] - edges[:, None]
    step = np.diff(edges)[:, None]
    mel = np.maximum(0, np.minimum(slopes[:-2] / step[:-1], -slopes[2:] / step[1:]))
    mel *= 2 / (step[:-1] + step[1:])
    frames = np.lib.stride_tricks.sliding_window_view(
        np.pad(y, 512, mode="reflect"), 1024
    )[::160]
    win = signal.windows.hann(1024, sym=False).astype("f")
    spec = np.log(np.maximum(1e-5, mel.astype("f") @ abs(fft.rfft(frames * win)).T))
    pad = np.pad(spec, ((0, 0), (128, 1152)))
    out = []
    for j in range(0, len(frames), 768):
        x = pad[None, :, j : j + 1024].copy()
        p = net.run(None, {net.get_inputs()[0].name: x})[0][0]
        if p.shape != (1024, 360):
            raise ValueError(f"RMVPE 模型输出不符: {p.shape}")
        out.append(p[128:896])
    scores = np.vstack(out)[: len(frames)]
    idx = np.argmax(scores, axis=1)[:, None] + np.arange(9)
    w = np.take_along_axis(np.pad(scores, ((0, 0), (4, 4))), idx, axis=1)
    cents = 1997.3794084376191 + 20 * (w * (idx - 4)).sum(1) / np.maximum(
        w.sum(1), 1e-9
    )
    midi = 69 + 12 * np.log2(10 / 440) + cents / 100
    return np.column_stack((midi, scores.max(1), np.std(frames[:, 352:672], axis=1)))


def basic(y, model):
    net = session(model)
    y = np.pad(y, (22 * 256, 43844))
    pieces = []
    for j in range(0, len(y) - 43844, 128 * 256):
        a, b, _ = net.run(
            None, {net.get_inputs()[0].name: y[None, j : j + 43844, None]}
        )
        if b.shape != (1, 172, 88):
            raise ValueError(f"Basic Pitch 输出不符: {b.shape}")
        pieces.append(np.stack((b[0, 22:150], a[0, 22:150])))
    return np.concatenate(pieces, axis=1)[
        :, : math.ceil((len(y) - 43844 - 22 * 256) / 256)
    ]


def cached(path, model, where, method):
    where.mkdir(parents=True, exist_ok=True)
    tag = method.__name__ + "-v1-" + digest(path) + "-" + digest(model)
    target = where / (tag + ".npy")
    if target.exists():
        return np.load(target, allow_pickle=False)
    print("分析", method.__name__, path.name, flush=True)
    result = method(read(path, 16000 if method is rmvpe else 22050), model)
    import tempfile

    with tempfile.NamedTemporaryFile(dir=where, delete=False) as f:
        np.save(f, result, allow_pickle=False)
    Path(f.name).replace(target)
    return result
