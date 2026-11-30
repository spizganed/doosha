"""Prototype of a pulse-synchronous high-band post-filter.

The band above CUT Hz is multiplied by an envelope that peaks at each pulse of
the pulse train at the model's own pitch, in voiced frames only, so the high
frequencies come in bursts with the voice, as in natural speech, and not as a
steady hiss. Usage (in the container, in train/):
  python postfx.py CKPT OUTDIR N DEPTH...   writes <i>-pfx<DEPTH>.wav for the
  first N test sentences, plus <i>-teacher.flac, <i>-base.wav and texts.txt.
"""
import json, shutil, sys
from pathlib import Path
import numpy as np, soundfile as sf, torch
from doosha.infer import load_model
from doosha.model import pulse_train
from doosha.text import phonemize

CUT = 4000.0


def smooth(x, width):
    k = np.hanning(width + 2)[1:-1]
    return np.convolve(x, k / k.sum(), mode="same")


def postfilter(wave, f0, voiced, c, depth):
    n = len(wave)
    pulses = pulse_train(torch.tensor(f0)[None].float(), c.sample_rate, c.hop, c.harmonic_limit)[0].numpy()[:n]
    peaks = smooth(np.maximum(pulses, 0), 48)                               # about 2 ms bursts, soft
    period = int(c.sample_rate / max(np.median(f0[voiced]) if voiced.any() else 200.0, 60.0))
    env = peaks / (smooth(peaks, 2 * period) + 1e-9)                      # mean 1 over a period
    gate = smooth(np.repeat(voiced.astype(float), c.hop)[:n], 2 * c.hop)  # voiced frames, faded
    gain = np.clip(1 + depth * gate * (env - 1), 0, None)
    spectrum = np.fft.rfft(wave)
    freqs = np.fft.rfftfreq(n, 1 / c.sample_rate)
    high = np.fft.irfft(spectrum * (freqs >= CUT), n=n)
    # Keep the high-band energy of each voiced stretch: modulation, not boost.
    scale = np.sqrt((high ** 2).sum() / max(((high * gain) ** 2).sum(), 1e-12))
    return wave - high + high * gain * scale


def main():
    ck, out, count, depths = sys.argv[1], Path(sys.argv[2]), int(sys.argv[3]), [float(x) for x in sys.argv[4:]]
    out.mkdir(parents=True, exist_ok=True)
    model = load_model(ck, "cpu")
    c = model.config
    rows = [json.loads(l) for l in open("test.jsonl")][:count]
    for i, r in enumerate(rows):
        p = phonemize(r["text"])
        tokens, stress = torch.tensor([p.ids]), torch.tensor([p.stress])
        with torch.no_grad():
            wave, samples, d = model.synthesize(tokens, stress, torch.tensor([tokens.shape[1]]), torch.tensor([0]))
        wave = wave[0, :int(samples[0])].numpy()
        prosody = d["prosody"][0].numpy()
        f0 = model.frequency(torch.tensor(prosody[:, 0])).numpy()
        voiced = prosody[:, 1] > 0
        peak = 0.99 / max(np.abs(wave).max(), 1e-9)
        sf.write(out / f"{i}-base.wav", wave * peak, c.sample_rate)
        for depth in depths:
            sf.write(out / f"{i}-pfx{depth:g}.wav", postfilter(wave, f0, voiced, c, depth) * peak, c.sample_rate)
        shutil.copy(r["audio"], out / f"{i}-teacher.flac")
    (out / "texts.txt").write_text("\n".join(r["text"] for r in rows) + "\n")


if __name__ == "__main__":
    main()
