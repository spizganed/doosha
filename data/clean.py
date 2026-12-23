"""Clean one speaker's clips the way a dialogue editor would (picked by ear on VCTK p307, 2026-12-23).

1. De-rumble: 6th-order Butterworth high-pass at 85 Hz, zero phase, at the native rate.
2. Spectral de-noise from room tone: a stationary noise profile from the quietest 20% of 20 ms frames,
   75% reduction, masks smoothed over 500 Hz and 100 ms so the background stays steady (no pumping).
Neural denoisers were rejected: they skip sub-80 Hz rumble, and DeepFilterNet3 drops whole frames to
digital zero in pauses, which sounds like a stutter.

usage: clean.py in_dir out_dir    (every .flac/.wav in in_dir -> FLAC at the same rate in out_dir)
"""
import os, sys
import numpy as np
import noisereduce as nr
import soundfile as sf
from scipy.signal import butter, sosfiltfilt


def clean(x, sr, profile=None):
    x = sosfiltfilt(butter(6, 85, "highpass", fs=sr, output="sos"), x.astype(np.float64)).astype(np.float32)
    if profile is None:
        profile = room_tone(x, sr)
    return nr.reduce_noise(y=x, sr=sr, y_noise=profile, stationary=True, prop_decrease=0.75,
                           n_std_thresh_stationary=1.5, freq_mask_smooth_hz=500, time_mask_smooth_ms=100).astype(np.float32)


def room_tone(x, sr):
    """Quietest 20% of 20 ms frames, concatenated (call on high-passed audio)."""
    n = sr // 50
    fr = x[: len(x) // n * n].reshape(-1, n)
    e = (fr ** 2).mean(1)
    return fr[e <= np.percentile(e, 20)].ravel()


if __name__ == "__main__":
    src, dst = sys.argv[1:3]
    os.makedirs(dst, exist_ok=True)
    for f in sorted(os.listdir(src)):
        if f.endswith((".flac", ".wav")):
            x, sr = sf.read(os.path.join(src, f), dtype="float32")
            sf.write(os.path.join(dst, os.path.splitext(f)[0] + ".flac"), clean(x, sr), sr)
