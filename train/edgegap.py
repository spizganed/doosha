"""The floor gap by distance to speech (AUDIT 50): in the frames that are more than 50 dB under the peak of the teacher,
ours against the teacher at 3-9 kHz (power sum), by the distance in frames to the nearest frame less than 35 dB under the peak.
Usage (bench venv, in train/): python edgegap.py eval-small NAME...
"""
import sys
import numpy as np
import soundfile as sf

N, HOP = 1024, 256
f = np.linspace(0, 12000, N // 2 + 1)
BAND = (f >= 3000) & (f < 9000)


def spec(p, frames):
    y = sf.read(p)[0]
    y = np.pad(y, (N // 2, N // 2 + frames * HOP))
    return np.abs(np.fft.rfft(y[np.arange(frames)[:, None] * HOP + np.arange(N)] * np.hanning(N), axis=1)) ** 2


names = sys.argv[2:]
acc = {n: {} for n in names}
for i in range(60):
    fr = len(sf.read(f"{sys.argv[1]}/{i}-teacher.flac")[0]) // HOP
    T = spec(f"{sys.argv[1]}/{i}-teacher.flac", fr)
    rel = 10 * np.log10(T.sum(1) + 1e-12)
    rel -= rel.max()
    speech = np.where(rel > -35)[0]
    dist = np.array([np.abs(speech - k).min() for k in range(fr)])
    for n in names:
        O = spec(f"{sys.argv[1]}/{i}-{n}.wav", fr)
        for k in np.where(rel < -50)[0]:
            a = acc[n].setdefault(min(dist[k], 4), [0, 0, 0])
            a[0] += O[k][BAND].sum(); a[1] += T[k][BAND].sum(); a[2] += 1
print("ours/teacher dB at 3-9 kHz in teacher frames < -50 dB, by distance to speech (1, 2, 3, 4+ frames):")
for n in names:
    print(f"  {n:26s}" + "  ".join(f"{10 * np.log10(v[0] / v[1]):+6.1f} ({v[2]})" for _, v in sorted(acc[n].items())))
