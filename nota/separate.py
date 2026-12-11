"""Split a song into the singing voice and everything else.

Uses Kim Vocal 2, an MDX-Net vocal model from Ultimate Vocal Remover
(https://github.com/Anjok07/ultimatevocalremovergui), run with ONNX Runtime
on the CPU. The model takes a spectrogram of about 6 seconds and gives back
the spectrogram of the voice; the rest of the song is the mix minus the voice.
The way it is run (window sizes, overlap, the small gain correction) follows
UVR's own code for this model.
"""

from __future__ import annotations

import urllib.request
from pathlib import Path
from typing import Callable

import numpy as np

MODEL = "Kim_Vocal_2.onnx"
MODEL_URL = f"https://github.com/TRvlvr/model_repo/releases/download/all_public_uvr_models/{MODEL}"
MODEL_SIZE = 66_759_214
SAMPLE_RATE = 44100

# The model's settings, from UVR's model data for this file.
N_FFT = 7680
HOP = 1024
DIM_F = 3072  # frequency bins the model sees (up to about 17.6 kHz)
DIM_T = 256  # frames per window
COMPENSATE = 1.009  # UVR scales this model's output by this much

CHUNK = HOP * (DIM_T - 1)  # samples per window
TRIM = N_FFT // 2


def model_path(cache_dir) -> Path:
    return Path(cache_dir) / "models" / MODEL


def download(cache_dir) -> Path:
    path = model_path(cache_dir)
    if path.exists() and path.stat().st_size == MODEL_SIZE:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".part")
    with urllib.request.urlopen(MODEL_URL, timeout=60) as res, partial.open("wb") as out:
        while chunk := res.read(1 << 20):
            out.write(chunk)
    if partial.stat().st_size != MODEL_SIZE:
        partial.unlink()
        raise OSError(f"{MODEL} download incomplete")
    partial.replace(path)
    return path


def _session(path: Path):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.log_severity_level = 3
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


def _stft(chunk):
    """(2, CHUNK) audio -> (1, 4, DIM_F, DIM_T): real and imaginary parts of both channels."""
    import torch

    window = torch.hann_window(N_FFT, periodic=True)
    spec = torch.stft(torch.from_numpy(chunk), n_fft=N_FFT, hop_length=HOP, window=window, center=True, return_complex=True)
    spec = torch.view_as_real(spec)  # (2, bins, frames, 2)
    spec = spec.permute(0, 3, 1, 2).reshape(4, -1, spec.shape[2])[:, :DIM_F]
    spec[:, :3] = 0  # UVR silences the lowest bins
    return spec.unsqueeze(0).numpy()


def _istft(spec, length: int):
    import torch

    spec = torch.from_numpy(spec[0])
    bins = N_FFT // 2 + 1
    spec = torch.cat([spec, torch.zeros(4, bins - DIM_F, spec.shape[-1])], dim=1)
    spec = spec.reshape(2, 2, bins, -1).permute(0, 2, 3, 1).contiguous()
    window = torch.hann_window(N_FFT, periodic=True)
    audio = torch.istft(torch.view_as_complex(spec), n_fft=N_FFT, hop_length=HOP, window=window, center=True, length=length)
    return audio.numpy()


def vocals(mix: np.ndarray, model: Path, progress: Callable[[float], None] | None = None) -> np.ndarray:
    """The voice in `mix` ((2, samples) float32 at 44.1 kHz), same shape."""
    session = _session(model)
    samples = mix.shape[-1]
    step = CHUNK // 2  # windows overlap by half, blended with a Hann window
    padded = np.concatenate([np.zeros((2, TRIM), np.float32), mix.astype(np.float32), np.zeros((2, CHUNK + TRIM), np.float32)], axis=1)
    out = np.zeros_like(padded)
    weight = np.zeros(padded.shape[-1], np.float32)
    fade = np.hanning(CHUNK).astype(np.float32) + 1e-3
    starts = range(0, samples + TRIM, step)
    for i, start in enumerate(starts):
        chunk = padded[:, start : start + CHUNK]
        spec = session.run(None, {"input": _stft(chunk)})[0]
        out[:, start : start + CHUNK] += _istft(spec, CHUNK) * fade
        weight[start : start + CHUNK] += fade
        if progress:
            progress((i + 1) / len(starts))
    return (out / np.maximum(weight, 1e-3))[:, TRIM : TRIM + samples] * COMPENSATE


def split(wav, cache_dir, progress: Callable[[float], None] | None = None) -> tuple[np.ndarray, np.ndarray, int]:
    """(voice, rest, sample rate) of a stereo WAV, both (2, samples)."""
    import soundfile

    audio, rate = soundfile.read(str(wav), dtype="float32", always_2d=True)
    if rate != SAMPLE_RATE:
        raise ValueError(f"expected {SAMPLE_RATE} Hz audio, got {rate}")
    mix = audio.T
    if mix.shape[0] == 1:
        mix = np.repeat(mix, 2, axis=0)
    voice = vocals(mix[:2], download(cache_dir), progress)
    return voice, mix[:2] - voice, rate
