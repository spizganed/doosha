"""Floor EQ for quiet frames: cut the hiss of the student where the teacher is silent.

silence.py shows the floor of our models is +2 to +10 dB above the teacher, most at 3-9 kHz. This tool applies
that curve (CURVE, dB per band centre) as a cut by STFT. The cut fades in only for frames FADE_HI..FADE_LO dB
below the loudest frame, so breaths (louder) stay untouched.

Usage (bench venv): python quietfloor.py eval-small SRC DST   (all 60 clips: {i}-SRC.wav -> {i}-DST.wav)
"""
import sys
import numpy as np
import soundfile as sf

N, HOP = 1024, 256
CENTRES = (250, 1000, 2250, 3750, 5500, 7750, 10500)
CURVE = (1.6, 3.1, 6.8, 9.6, 10.3, 8.9, 6.8)   # measured on joint-noise-avg-13500 (silence.py)
FADE_HI, FADE_LO = -30.0, -42.0                 # dB under the loudest frame: no cut above, full cut below


def quiet_floor(y, sr=24000, strength=1.0):
    win = np.hanning(N)
    pad = np.pad(y, (N, N + HOP))
    n_fr = (len(pad) - N) // HOP + 1
    idx = np.arange(n_fr)[:, None] * HOP + np.arange(N)
    spec = np.fft.rfft(pad[idx] * win, axis=1)
    level = 10 * np.log10((np.abs(spec) ** 2).sum(1) + 1e-12)
    rel = level - level.max()
    w = np.clip((FADE_HI - rel) / (FADE_HI - FADE_LO), 0, 1)
    w = np.convolve(np.pad(w, 2, mode="edge"), np.hanning(7)[1:-1] / np.hanning(7)[1:-1].sum(), mode="valid")
    f = np.linspace(0, sr / 2, N // 2 + 1)
    cut = np.interp(f, CENTRES, CURVE) * strength            # dB
    gain = 10 ** (-(w[:, None] * cut[None, :]) / 20)
    out = np.zeros(len(pad)); norm = np.zeros(len(pad))
    frames = np.fft.irfft(spec * gain, axis=1) * win
    for k in range(n_fr):
        out[k * HOP:k * HOP + N] += frames[k]
        norm[k * HOP:k * HOP + N] += win ** 2
    return (out / np.maximum(norm, 1e-3))[N:N + len(y)].astype(np.float32)


if __name__ == "__main__":
    d, src, dst = sys.argv[1:4]
    for i in range(60):
        y, sr = sf.read(f"{d}/{i}-{src}.wav", dtype="float32")
        sf.write(f"{d}/{i}-{dst}.wav", quiet_floor(y, sr), sr)
