"""Canonical 100-band 24 kHz log-mel spectrogram matching BigVGAN-base-24kHz-100band.

Shared by Track 1 (hift-snake-mel vocoder) and Track 2 (doosha-cfm-v2 acoustic model) so there is zero mel mismatch.
"""
import librosa
import torch
import torch.nn as nn
import torch.nn.functional as F

SR = 24000
N_FFT = 1024
HOP = 256
N_MELS = 100
FMIN = 0.0
FMAX = 12000.0
PAD = (N_FFT - HOP) // 2  # 384 (reflect padding, matches BigVGAN)


class Mel100(nn.Module):
    """wave [B, samples] -> log-mel [B, 100, T] (T = samples // 256)."""
    def __init__(self):
        super().__init__()
        basis = librosa.filters.mel(sr=SR, n_fft=N_FFT, n_mels=N_MELS, fmin=FMIN, fmax=FMAX)
        self.register_buffer("basis", torch.from_numpy(basis).float())
        self.register_buffer("window", torch.hann_window(N_FFT))

    def forward(self, y: torch.Tensor) -> torch.Tensor:
        if y.dim() == 1:
            y = y[None]
        y = F.pad(y.float(), (PAD, PAD), mode="reflect")
        spec = torch.stft(y, N_FFT, HOP, N_FFT, self.window, center=False, return_complex=True)
        mag = torch.sqrt(spec.real.pow(2) + spec.imag.pow(2) + 1e-9)
        mel = torch.matmul(self.basis, mag)
        return torch.log(torch.clamp(mel, min=1e-5))
