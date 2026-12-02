"""ONNX export of the whole Doosha synthesis: text -> student frames -> noise head -> HiFT vocoder -> waveform.

Usage (bench venv, in train/):
  python -m hift.export --run runs/joint-noise-avg/last.pt --output ../bench/models/doosha/model.onnx
The student part is the Doosha Exportable (src/doosha/export.py); only the waveform head differs:
the NoiseHead (when the run has one) and the HiFT generator replace the student's own head. The inputs and outputs are
the same as the student model, so the phone code and bench/bench.py run it as they run the other models.
"""
import argparse, json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from doosha.export import Exportable, INPUTS, OUTPUTS, example_inputs, metadata
from doosha.infer import load_model
from .joint import NoiseHead
from .models import Generator
from .train import BANDS, config


def eq_filter(points, sample_rate=24000, taps=255):
    """{Hz: dB} -> a linear phase FIR [1, 1, taps] with that gain (interpolated on log frequency, flat outside)."""
    hz = np.array(sorted(float(k) for k in points))
    db = np.array([points[k] if k in points else points[str(int(k))] for k in sorted(points, key=float)])
    f = np.linspace(0, sample_rate / 2, 513)
    gain = 10 ** (np.interp(np.log(np.maximum(f, 1.0)), np.log(hz), db) / 20)
    h = np.fft.fftshift(np.fft.irfft(gain))[512 - taps // 2:512 + taps // 2 + 1] * np.hanning(taps)
    return torch.tensor(h / h.sum() * gain[1:60].mean(), dtype=torch.float32)[None, None]


class ExportableHift(Exportable):
    def __init__(self, model, generator, noise_head=None, eq=None):
        super().__init__(model, external_noise=False)
        self.generator = generator
        self.noise_head = noise_head
        if eq:
            self.register_buffer("eq", eq_filter(eq), persistent=False)
        else:
            self.eq = None

    def _waveform(self, acoustic, f0, voiced, total, noise):
        x = acoustic.transpose(1, 2)
        if self.noise_head is not None:
            x = torch.cat([x, self.noise_head(x, voiced)], 1)
        spec, phase = self.generator(x, f0, voiced)
        wave = self.generator.stft.inverse(spec, phase)
        if self.eq is not None:
            wave = F.conv1d(wave, self.eq, padding=self.eq.shape[-1] // 2)
        return wave[:, 0]


def load(run):
    """A hift.joint last.pt -> (student, generator, noise head)."""
    c = torch.load(run, map_location="cpu", weights_only=False)
    m = load_model(c["student"], "cpu")
    m.acoustic_stack.load_state_dict(c["acoustic"])
    if "frames_state" in c:
        m.load_state_dict(c["frames_state"], strict=False)
    noise = None
    if "noise" in c:
        noise = NoiseHead()
        noise.load_state_dict(c["noise"])
        noise.eval()
    g = Generator(config(c["channels"], c["resblock"], 192 + (BANDS if noise else 0)))
    g.load_state_dict(c["g"])
    g.remove_weight_norm()
    return m.eval(), g.eval(), noise, c


def export(run, output, opset=17, eq=None, fp16_vocoder=False):
    m, g, noise, c = load(run)
    if fp16_vocoder:
        g.half_body()
    wrapper = ExportableHift(m, g, noise, eq).eval()
    axes = {"tokens": {1: "tokens"}, "stress": {1: "tokens"}, "audio": {1: "samples"}, "durations": {1: "tokens"}}
    with torch.no_grad():
        torch.onnx.export(wrapper, example_inputs(), str(output), input_names=list(INPUTS), output_names=list(OUTPUTS),
                          dynamic_axes=axes, opset_version=opset, do_constant_folding=True, dynamo=False)
    meta = metadata(m, c["student"])
    meta.update({"vocoder": "hift", "noise_head": noise is not None, "eq": eq is not None,
                 "fp16_vocoder": fp16_vocoder, "joint_step": c.get("step")})
    Path(output).with_suffix(".json").write_text(json.dumps(meta, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, required=True, help="hift.joint last.pt")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--opset", type=int, default=17)
    p.add_argument("--eq", type=Path, help="json with hz_db: {Hz: dB}, a matched EQ as a FIR at the end (eqfile.py fits it)")
    p.add_argument("--fp16-vocoder", action="store_true", help="export HiFT Conv/ConvTranspose body in native FP16 (faster on ARM64)")
    a = p.parse_args()
    a.output.parent.mkdir(parents=True, exist_ok=True)
    export(a.run, a.output, a.opset, json.load(open(a.eq))["hz_db"] if a.eq else None, fp16_vocoder=a.fp16_vocoder)
    print(f"wrote {a.output} ({a.output.stat().st_size / 1e6:.1f} MB)")
