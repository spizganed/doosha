"""Band aperiodicity of each frame of the recordings, as an extra vocoder input.

Usage (in train/): python -m hift.aperiodicity features-gta features-ap
For each clip of features-gta (train, validation, test), writes features-ap/<split>/<name>.pt: a [T, 5] float16 tensor.
Per frame and band (0-1, 1-2, 2-4, 4-8, 8-12 kHz): the share of the energy between the harmonics of the recorded
pitch, 10 * log10(between / all) / 30, clipped to -1 .. 0. Near 0: noise. Lower: harmonic.
Unvoiced frames are 0 (all noise). The STFT frames (hop 256, centered) line up with the feature frames.
"""
import json, sys
from pathlib import Path
import torch

SR, HOP, N = 24000, 256, 1024
BANDS = ((0, 1000), (1000, 2000), (2000, 4000), (4000, 8000), (8000, 12000))


def aperiodicity(wave, prosody):
    """wave [samples], prosody [T, 2] (log(f0 / 200), voiced) -> [T, 5] in -1 .. 0."""
    frames = prosody.shape[0]
    spec = torch.stft(wave, N, HOP, N, torch.hann_window(N, device=wave.device), return_complex=True).abs()[:, :frames] ** 2
    freqs = torch.linspace(0, SR / 2, N // 2 + 1, device=wave.device)[:, None]
    f0 = 200 * torch.exp(prosody[:, 0])
    phase = (freqs / f0) % 1.0
    between = (phase > 0.2) & (phase < 0.8)
    out = torch.zeros(frames, len(BANDS), device=wave.device)
    for b, (lo, hi) in enumerate(BANDS):
        band = (freqs >= lo) & (freqs < hi) & (freqs >= 0.5 * f0)
        total = (spec * band).sum(0) + 1e-10
        share = (spec * (band & between)).sum(0) / total
        out[:, b] = (10 * torch.log10(share.clamp(min=1e-3)) / 30).clamp(-1, 0)
    return torch.where(prosody[:, 1:2] > 0.5, out, torch.zeros_like(out))


def aperiodicity_batch(wave, f0, voiced):
    """Batched GPU version: wave [B, samples], f0 [B, T] Hz, voiced [B, T] -> [B, 5, T] in -1 .. 0."""
    B, frames = f0.shape
    dev = wave.device
    spec = torch.stft(wave, N, HOP, N, torch.hann_window(N, device=dev), return_complex=True).abs()[:, :, :frames] ** 2
    freqs = torch.linspace(0, SR / 2, N // 2 + 1, device=dev)[None, :, None]
    f0_ = f0[:, None, :].clamp(min=1.0)
    phase = (freqs / f0_) % 1.0
    between = (phase > 0.2) & (phase < 0.8)
    out = torch.zeros(B, len(BANDS), frames, device=dev, dtype=wave.dtype)
    for b, (lo, hi) in enumerate(BANDS):
        band = (freqs >= lo) & (freqs < hi) & (freqs >= 0.5 * f0_)
        total = (spec * band).sum(1) + 1e-10
        share = (spec * (band & between)).sum(1) / total
        out[:, b] = (10 * torch.log10(share.clamp(min=1e-3)) / 30).clamp(-1, 0)
    return torch.where(voiced[:, None, :] > 0.5, out, torch.zeros_like(out))


def main():
    source, target = Path(sys.argv[1]), Path(sys.argv[2])
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for split in ("validation", "test", "train"):
        (target / split).mkdir(parents=True, exist_ok=True)
        rows = [json.loads(l) for l in open(source / f"{split}.jsonl")]
        for i, r in enumerate(rows):
            d = torch.load(source / r["path"], map_location=dev, weights_only=True)
            torch.save(aperiodicity(d["wave"].float(), d["prosody"].float()).half().cpu(), target / r["path"])
            if i % 5000 == 0:
                print(split, i, "of", len(rows), flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
