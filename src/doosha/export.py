"""ONNX export of free-running synthesis.

    python -m doosha.export --checkpoint inference.pt --output doosha.onnx

The exported graph speaks one utterance: phoneme ids and stress in, waveform
out. Text is turned into ids outside the graph (``doosha.text.phonemize``).

``Exportable`` computes the same audio as ``Doosha.synthesize`` for a single
utterance, written with operations ONNX has: the short-time Fourier transforms
of the source-filter head become real convolutions with fixed kernels, the
complex filter responses are kept as separate real and imaginary parts, and
the frame expansion uses a comparison instead of a sorted search.

Inputs
    tokens       int64 [1, N]   phoneme ids, with the edge tokens
    stress       int64 [1, N]
    voice        int64 [1]      index into ``voices`` in the metadata
    speed        float32 [1]    1.0 = as predicted, larger is faster
    pitch_shift  float32 [1]    added to log F0 (0.058 is about a semitone)
    pitch_range  float32 [1]    scales pitch movement around the mean
Outputs
    audio        float32 [1, samples]
    durations    int64 [1, N]   frames per token (``hop`` samples each)
"""

import argparse
import json
import math
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F

from .infer import load_model, match_frontend
from .model import forced_voicing, pulse_postfilter, voicing_gate
from .text import SYMBOLS, frontend_fingerprint, frontend_identity

INPUTS = ("tokens", "stress", "voice", "speed", "pitch_shift", "pitch_range")
OUTPUTS = ("audio", "durations")


def _cepstrum_matrices(positions, fft):
    """Real and imaginary parts of rfft for unit coefficients at ``positions``."""
    buffer = torch.zeros(len(positions), fft, dtype=torch.float64)
    buffer[torch.arange(len(positions)), torch.tensor(positions)] = 1
    spectrum = torch.fft.rfft(buffer, dim=-1)
    return spectrum.real.float(), spectrum.imag.float()


def _analysis_kernels(window):
    """Convolution kernels [bins, 1, fft] giving the real and imaginary STFT."""
    fft = len(window)
    spectrum = torch.fft.rfft(torch.eye(fft, dtype=torch.float64) * window.double(), dim=-1)
    return spectrum.real.T[:, None].float().contiguous(), spectrum.imag.T[:, None].float().contiguous()


def _synthesis_kernel(window):
    """Transposed-convolution kernel [2 * bins, 1, fft]: windowed inverse rfft
    of the real parts (first half of the channels) and imaginary parts."""
    fft = len(window)
    bins = fft // 2 + 1
    unit = torch.eye(bins, dtype=torch.complex128)
    real = torch.fft.irfft(unit, n=fft, dim=-1)
    imaginary = torch.fft.irfft(unit * 1j, n=fft, dim=-1)
    return (torch.cat((real, imaginary)) * window.double())[:, None].float().contiguous()


def _constant(g, values):
    return g.op("Constant", value_t=torch.tensor(values, dtype=torch.int64))


class _RealDFT(torch.autograd.Function):
    """[B, T, N] real frames -> real and imaginary rfft [B, T, N/2 + 1] each.
    Exports as the ONNX DFT operator (an FFT: far fewer operations than a matrix)."""

    @staticmethod
    def forward(ctx, frames):
        spectrum = torch.fft.rfft(frames, dim=-1)
        return spectrum.real.contiguous(), spectrum.imag.contiguous()

    @staticmethod
    def symbolic(g, frames):
        spectrum = g.op("DFT", g.op("Unsqueeze", frames, _constant(g, [-1])), axis_i=2, onesided_i=1)
        parts = g.op("Split", spectrum, _constant(g, [1, 1]), axis_i=3, outputs=2)
        return tuple(g.op("Squeeze", part, _constant(g, [3])) for part in parts)


class _InverseRealDFT(torch.autograd.Function):
    """Real and imaginary rfft [B, T, N/2 + 1] -> real frames [B, T, N] (irfft).
    Exports as the ONNX DFT operator on the full, mirrored spectrum."""

    @staticmethod
    def forward(ctx, real, imaginary, bins):
        return torch.fft.irfft(torch.complex(real, imaginary), dim=-1)

    @staticmethod
    def symbolic(g, real, imaginary, bins):
        # Bins N/2 - 1 down to 1, mirrored and conjugated, complete the spectrum.
        mirror = lambda x: g.op("Slice", x, _constant(g, [bins - 2]), _constant(g, [0]), _constant(g, [2]), _constant(g, [-1]))
        full_real = g.op("Concat", real, mirror(real), axis_i=2)
        full_imaginary = g.op("Concat", imaginary, g.op("Neg", mirror(imaginary)), axis_i=2)
        last = _constant(g, [-1])
        spectrum = g.op("Concat", g.op("Unsqueeze", full_real, last), g.op("Unsqueeze", full_imaginary, last), axis_i=3)
        frames = g.op("DFT", spectrum, axis_i=2, inverse_i=1)
        return g.op("Squeeze", g.op("Slice", frames, _constant(g, [0]), _constant(g, [1]), _constant(g, [3])), _constant(g, [3]))


class Exportable(nn.Module):
    """Single-utterance synthesis in ONNX-friendly operations."""

    def __init__(self, model, external_noise=False):
        super().__init__()
        self.model = model
        self.external_noise = external_noise
        c = model.config
        v = model.vocoder
        if c.vocoder == "vocos":
            # The FFTs are ONNX DFT operators. The framing and the overlap-add are
            # slices and sums of hop-sized pieces. A fixed matrix would cost about
            # 2.6 times more time and int8 quantization would round it.
            if c.synthesis_fft % c.hop:
                raise ValueError("the ONNX framing and overlap-add need n_fft to be a multiple of hop")
            window = v.window.double()
            self.register_buffer("window", window.float(), persistent=False)
            self.register_buffer("window_square", (window ** 2).float(), persistent=False)
            if c.vocos_harmonic or c.vocos_phase_prior or c.pulse_postfilter:
                self.register_buffer("prior_window", (window * (2.0 / window.sum())).float(), persistent=False)
                self.register_buffer("ramp", torch.arange(c.hop, dtype=torch.float32) / c.hop, persistent=False)
                self.phase_steps = 1 << 24
            return
        causal = list(range(c.cep_causal))
        anti = [c.synth_fft - 1 - i for i in range(c.cep_anti)]
        for name, (real, imaginary) in (("harmonic", _cepstrum_matrices(causal + anti, c.synth_fft)),
                                        ("noise", _cepstrum_matrices(list(range(c.noise_cep)), c.noise_fft))):
            self.register_buffer(f"{name}_real", real, persistent=False)
            self.register_buffer(f"{name}_imaginary", imaginary, persistent=False)
        for name, window in (("synth", v.synth_window), ("noise", v.noise_window)):
            real, imaginary = _analysis_kernels(window)
            self.register_buffer(f"{name}_analysis_real", real, persistent=False)
            self.register_buffer(f"{name}_analysis_imaginary", imaginary, persistent=False)
            self.register_buffer(f"{name}_synthesis", _synthesis_kernel(window), persistent=False)
            self.register_buffer(f"{name}_envelope", (window.double() ** 2).float()[None, None].contiguous(), persistent=False)
        self.register_buffer("ramp", torch.arange(c.hop, dtype=torch.float32) / c.hop, persistent=False)
        self.phase_steps = 1 << 24

    def _filter(self, source, real, imaginary, name, fft, hop):
        """Multiply the STFT of ``source`` [1, samples] by a response given as
        real and imaginary parts [1, frames, bins], and resynthesize."""
        samples = source.shape[1]
        padded = F.pad(source[:, None], (fft // 2, fft))
        s_real = F.conv1d(padded, getattr(self, f"{name}_analysis_real"), stride=hop)
        s_imaginary = F.conv1d(padded, getattr(self, f"{name}_analysis_imaginary"), stride=hop)
        real, imaginary = real.transpose(1, 2), imaginary.transpose(1, 2)
        product = torch.cat((s_real * real - s_imaginary * imaginary, s_real * imaginary + s_imaginary * real), dim=1)
        wave = F.conv_transpose1d(product, getattr(self, f"{name}_synthesis"), stride=hop)
        envelope = F.conv_transpose1d(torch.ones_like(s_real[:, :1]), getattr(self, f"{name}_envelope"), stride=hop)
        return (wave / envelope)[:, 0, fft // 2:fft // 2 + samples]

    @staticmethod
    def _response(cepstrum, real, imaginary):
        magnitude = torch.exp((cepstrum @ real).clamp(-14, 6))
        angle = cepstrum @ imaginary
        return magnitude * torch.cos(angle), magnitude * torch.sin(angle)

    def _pulses(self, f0):
        """``pulse_train`` for one utterance, without 64-bit floats (the web
        runtime has none). The phase is summed inside each frame in float32,
        where it stays below a few cycles, and across frames as 24-bit integer
        fractions of a cycle, which wrap exactly however long the utterance is."""
        c = self.model.config
        knots = torch.log(f0.clamp_min(1.0))
        knots = torch.cat((knots, knots[:, -1:]), dim=1)
        low, high = knots[:, :-1, None], knots[:, 1:, None]
        frequency = torch.exp(low * (1 - self.ramp) + high * self.ramp)
        within = torch.cumsum(frequency / c.sample_rate, dim=2)
        whole_frame = within[:, :, -1]
        steps = torch.round((whole_frame - torch.floor(whole_frame)) * self.phase_steps).long()
        start = torch.remainder(torch.cumsum(steps, dim=1) - steps, self.phase_steps).to(within.dtype) / self.phase_steps
        cycles = within + start[:, :, None]
        theta = (2 * math.pi * (cycles - torch.floor(cycles))).reshape(1, -1)
        frequency = frequency.reshape(1, -1)
        harmonics = (c.harmonic_limit * c.sample_rate / frequency).clamp_min(1.0)
        whole = torch.floor(harmonics)
        denominator = 2 * torch.sin(theta / 2)
        tiny = denominator.abs() < 1e-6
        core = torch.where(tiny, whole, torch.sin((whole + 0.5) * theta) / torch.where(tiny, torch.ones_like(denominator), denominator) - 0.5)
        wave = core + (harmonics - whole) * torch.cos((whole + 1) * theta)
        return wave * torch.sqrt(2.0 / harmonics)

    def _vocoder(self, hidden, f0, total, noise):
        c = self.model.config
        v = self.model.vocoder
        last = total - 1
        # Harmonic branch.
        h = v.harmonic(hidden)
        split = c.cep_causal + c.cep_anti
        steps = v.harmonic_steps
        sub = torch.minimum(torch.arange(steps * total + 3, device=hidden.device), steps * total - 1)
        here = torch.div(sub, steps, rounding_mode="floor")
        following = torch.minimum(torch.div(sub + 1, steps, rounding_mode="floor"), last)
        envelope = 0.5 * (h[..., :split].index_select(1, here) + h[..., :split].index_select(1, following))
        envelope = envelope * torch.cat((v.causal_lifter, v.anti_lifter))
        gain = h[..., split:].flatten(1).index_select(1, sub)[..., None]
        envelope = torch.cat((envelope[..., :1] + gain, envelope[..., 1:]), dim=-1)
        harmonic_real, harmonic_imaginary = self._response(envelope, self.harmonic_real, self.harmonic_imaginary)
        # Noise branch.
        n = v.noise(hidden)
        steps = v.noise_steps
        sub = torch.minimum(torch.arange(steps * total + 3, device=hidden.device), steps * total - 1)
        shape = n[..., :c.noise_cep].index_select(1, torch.div(sub, steps, rounding_mode="floor")) * v.noise_lifter
        gain = n[..., c.noise_cep:].flatten(1).index_select(1, sub)[..., None]
        shape = torch.cat((shape[..., :1] + gain, shape[..., 1:]), dim=-1)
        noise_real, noise_imaginary = self._response(shape, self.noise_real, self.noise_imaginary)
        pulses = self._pulses(f0)
        if noise is None:
            noise = torch.randn_like(pulses)
        else:
            noise = noise.index_select(1, torch.arange(c.hop * total, device=hidden.device))
        return (self._filter(pulses, harmonic_real, harmonic_imaginary, "synth", c.synth_fft, c.synth_hop)
                + self._filter(noise, noise_real, noise_imaginary, "noise", c.noise_fft, c.noise_hop))

    def _vocos(self, hidden, f0, total, voiced):
        c = self.model.config
        v = self.model.vocoder
        x = v.input(torch.cat((hidden, torch.log(f0 / c.pitch_reference_hz)[..., None]), dim=-1))
        if c.vocos_harmonic or c.vocos_phase_prior:
            # The same pulse train as the source-filter head, then its STFT.
            pulses = self._pulses(f0)
            if c.prior_gate:
                pulses = pulses * voicing_gate(voiced, c.hop, pulses.shape[1])
            pulses = F.pad(pulses, (c.synthesis_fft // 2, c.synthesis_fft // 2))
            prior_real, prior_imaginary = _RealDFT.apply(self._frames(pulses, total) * self.prior_window)
            if c.prior_cutoff:
                prior_real, prior_imaginary = prior_real * v.prior_mask, prior_imaginary * v.prior_mask
            prior_size = torch.sqrt(prior_real ** 2 + prior_imaginary ** 2)
        if c.vocos_harmonic:
            x = x + v.harmonic_input(v.harmonic_features(prior_size))
        x = x.transpose(1, 2)
        mask = torch.ones_like(x[:, :1])
        for block in v.blocks:
            x = block(x, mask)
        x = v.norm(x.transpose(1, 2))
        out = v.output(x)
        bins = c.synthesis_fft // 2 + 1
        magnitude = torch.exp(out[..., :bins].clamp(max=7.0))
        angle = out[..., bins:]
        real, imaginary = magnitude * torch.cos(angle), magnitude * torch.sin(angle)
        if c.vocos_phase_prior:
            # Multiply by the unit phasor of the prior (1 where the prior is zero).
            zero = prior_size <= 1e-12
            unit_real = torch.where(zero, torch.ones_like(prior_size), prior_real / prior_size.clamp_min(1e-12))
            unit_imaginary = torch.where(zero, torch.zeros_like(prior_size), prior_imaginary / prior_size.clamp_min(1e-12))
            real, imaginary = real * unit_real - imaginary * unit_imaginary, real * unit_imaginary + imaginary * unit_real
        if c.vocos_harmonic:
            gain = v.harmonic_gain(x)
            real, imaginary = real + gain * prior_real, imaginary + gain * prior_imaginary
        if c.output_eq:
            real, imaginary = real * v.eq, imaginary * v.eq
        frames = _InverseRealDFT.apply(real, imaginary, c.synthesis_fft // 2 + 1) * self.window
        wave = self._overlap_add(frames)
        weight = self._overlap_add(self.window_square.expand(1, frames.shape[1], -1))
        wave = wave / weight.clamp_min(1e-5)
        return wave.index_select(1, c.synthesis_fft // 2 + torch.arange(c.hop * total, device=hidden.device))

    def _frames(self, signal, total):
        """[1, (total + pieces - 1) * hop] -> [1, total, n_fft]: frame t is
        hop-sized blocks t to t + pieces - 1."""
        c = self.model.config
        pieces = c.synthesis_fft // c.hop
        blocks = signal[:, :(total + pieces - 1) * c.hop].reshape(1, -1, c.hop)
        return torch.cat([blocks[:, k:k + total] for k in range(pieces)], dim=-1)

    def _overlap_add(self, frames):
        """[1, T, n_fft] -> [1, (T - 1) * hop + n_fft]. Piece k of frame t lands on
        output block t + k, so the sum of the pieces, each padded by its shift, is
        the overlap-add. Only slices, pads and adds: no large kernel."""
        c = self.model.config
        pieces = c.synthesis_fft // c.hop
        total = frames[:, :, :c.hop]
        total = F.pad(total, (0, 0, 0, pieces - 1))
        for k in range(1, pieces):
            total = total + F.pad(frames[:, :, k * c.hop:(k + 1) * c.hop], (0, 0, k, pieces - 1 - k))
        return total.reshape(1, -1)

    def forward(self, tokens, stress, voice, speed, pitch_shift, pitch_range, noise=None):
        m = self.model
        c = m.config
        token_mask = torch.ones_like(tokens, dtype=torch.bool)
        hidden = m.encoder(m.tokens(tokens) + m.stress(stress) + m.voices(voice)[:, None], None)
        # Durations.
        if c.flow_layers:
            sampled = m.flow.sample(hidden, token_mask, torch.randn_like(hidden[..., :4]) * c.flow_temperature, c.flow_steps)
            frames = torch.round((torch.exp(sampled[..., 0].clamp(0, math.log1p(400))) - 1) / speed).long()
            durations = torch.where(m.phone_tokens[tokens], frames.clamp_min(1), frames)
            sampled = torch.cat((torch.log1p(durations.to(sampled.dtype))[..., None], sampled[..., 1:]), dim=-1)
            hidden = hidden + m.token_prosody_projection(sampled)
        else:
            output = m.duration(hidden, token_mask)
            frames = torch.round((torch.exp(output[..., 0].clamp(0, math.log1p(400))) - 1) / speed).long().clamp_min(1)
            present = m.phone_tokens[tokens] | (output[..., 1] > 0)
            durations = torch.where(present, frames, torch.zeros_like(frames))
        # Repeat token states by duration.
        ends = durations.cumsum(1)
        total = ends[0, -1]
        frame = torch.arange(total, device=tokens.device)[None]
        index = (ends[:, None, :] <= frame[:, :, None]).sum(-1)
        owned = durations.gather(1, index).clamp_min(1)
        offset = frame - (ends.gather(1, index) - durations.gather(1, index))
        relative = (offset.to(hidden.dtype) + 0.5) / owned
        features = torch.stack((relative, 1 - relative, torch.log1p(owned.to(hidden.dtype)) / 4), dim=-1)
        expanded = hidden.gather(1, index[..., None].expand(-1, -1, hidden.shape[-1]))
        expanded = expanded + m.frame_position(features) + m.frame_voices(voice)[:, None]
        # Pitch, voicing, energy.
        prosody_hidden = m.prosody_stack(expanded, None)
        prosody = m.prosody_head(prosody_hidden)
        vowel = forced_voicing(tokens, index, offset, owned, m.vowel_tokens, m.voiceless_tokens, c.voicing_edge,
                               m.pause_tokens, c.pause_edge)
        voicing = torch.where(vowel, prosody[..., 1].clamp_min(2.0), prosody[..., 1])
        voiced = (voicing > 0).to(prosody.dtype)
        mean = (prosody[..., 0] * voiced).sum(1, keepdim=True) / voiced.sum(1, keepdim=True).clamp_min(1)
        pitch = mean + (prosody[..., 0] - mean) * pitch_range
        condition = torch.stack((pitch.clamp(-2.0, 1.5), voiced, prosody[..., 2].clamp(-4.5, 3.0)), dim=-1)
        acoustic = m.acoustic_stack(prosody_hidden + m.prosody_projection(condition), None)
        if c.pitch_jitter:
            # As Doosha.pitch_wobble: two thirds slow drift (17-frame mean), one third per frame.
            fast = torch.randn_like(pitch)
            slow = F.avg_pool1d(torch.randn_like(F.pad(pitch, (8, 8)))[:, None], 17, stride=1)[:, 0]
            slow = slow / torch.sqrt((slow ** 2).mean() - slow.mean() ** 2 + 1e-12)
            pitch = pitch + (2 * slow + fast) / 5 ** 0.5 * c.pitch_jitter * math.log(2) / 12
        f0 = (c.pitch_reference_hz * torch.exp(pitch + pitch_shift)).clamp(c.f0_min, c.f0_max)
        return self._waveform(acoustic, f0, voiced, total, noise), durations

    def _waveform(self, acoustic, f0, voiced, total, noise):
        """The waveform head: features [1, T, C], pitch in Hz and voicing of each frame -> [1, samples]. A subclass
        replaces it with another vocoder."""
        c = self.model.config
        if c.vocoder == "vocos":
            wave = self._vocos(acoustic, f0, total, voiced)
            if c.pulse_postfilter:
                wave = pulse_postfilter(wave, self._pulses(f0), voiced, c.hop, c.sample_rate, c.pulse_postfilter)
            return wave
        return self._vocoder(acoustic, f0, total, noise)


def example_inputs(length=24):
    tokens = torch.randint(5, len(SYMBOLS), (1, length))
    one = lambda value: torch.tensor([value], dtype=torch.float32)
    return tokens, torch.zeros_like(tokens), torch.tensor([0]), one(1.0), one(0.0), one(1.0)


def export(model, path, external_noise=False, opset=17):
    wrapper = Exportable(model, external_noise).eval()
    inputs = example_inputs()
    names = list(INPUTS)
    axes = {"tokens": {1: "tokens"}, "stress": {1: "tokens"}, "audio": {1: "samples"}, "durations": {1: "tokens"}}
    if external_noise:
        inputs = (*inputs, torch.randn(1, model.config.hop * model.config.max_frames))
        names.append("noise")
        axes["noise"] = {1: "noise_samples"}
    with torch.no_grad():
        torch.onnx.export(wrapper, inputs, str(path), input_names=names, output_names=list(OUTPUTS), dynamic_axes=axes,
                          opset_version=opset, do_constant_folding=True, dynamo=False)
    return path


def metadata(model, checkpoint):
    c = model.config
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    return {"sample_rate": c.sample_rate, "hop": c.hop, "voices": list(c.speakers), "symbols": list(SYMBOLS),
            "max_tokens": c.max_tokens, "max_frames": c.max_frames, "step": state.get("step"),
            "frontend": frontend_identity().get("phonemizer", "espeak"), "frontend_fingerprint": frontend_fingerprint(),
            "inputs": list(INPUTS), "outputs": list(OUTPUTS)}


def main():
    parser = argparse.ArgumentParser(description="Export a Doosha inference checkpoint to ONNX")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--external-noise", action="store_true", help="Take the noise signal as an input (for exact comparisons)")
    parser.add_argument("--opset", type=int, default=17)
    args = parser.parse_args()
    match_frontend(args.checkpoint)
    model = load_model(args.checkpoint, "cpu")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    export(model, args.output, args.external_noise, args.opset)
    args.output.with_suffix(".json").write_text(json.dumps(metadata(model, args.checkpoint), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {args.output} ({args.output.stat().st_size / 1e6:.1f} MB) and {args.output.with_suffix('.json').name}")


if __name__ == "__main__":
    main()
