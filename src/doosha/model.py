"""Doosha student model: feed-forward transformer with a pitch-driven source-filter head.

All weights start random. Tensor conventions: hidden [B,T,C], frame features
[B,T], waveform [B,S]. Acoustic frame i is centred on sample ``i * hop``.

    phoneme + stress + voice -> transformer encoder -> duration predictor
        -> repeat tokens by duration (supervised durations while training)
        -> frame transformer A -> pitch / voicing / energy
        -> frame transformer B -> filter parameters
        -> harmonic pulse train (from pitch) and noise, each shaped by its
           time-varying filter in the STFT domain -> 24 kHz waveform

The waveform head has no neural upsampling network. The oscillator supplies the
periodicity that a tiny decoder cannot render reliably on its own; the network
only has to predict slowly varying spectral envelopes (complex cepstra), which
is what keeps the voice from sounding buzzy or unstable at this size.
"""

import math
import torch
from torch import nn
from torch.nn import functional as F
from .config import Config
from .text import BOS, EOS, PHONE_IDS, PUNCTUATION, SYMBOL_TO_ID, VOICELESS, VOWELS


class UtteranceTooLong(ValueError):
    """The utterance needs more frames than ``max_frames``: split the input."""


def length_mask(lengths, size=None):
    size = int(lengths.max()) if size is None else size
    return torch.arange(size, device=lengths.device)[None, :] < lengths[:, None]


def rotary_table(size, width, device):
    inverse = 1.0 / (10000 ** (torch.arange(0, width, 2, device=device, dtype=torch.float32) / width))
    angle = torch.arange(size, device=device, dtype=torch.float32)[:, None] * inverse[None]
    return angle.cos(), angle.sin()


def rotate(x, table):
    cos, sin = table[0].to(x.dtype), table[1].to(x.dtype)
    a, b = x[..., 0::2], x[..., 1::2]
    return torch.stack((a * cos - b * sin, a * sin + b * cos), dim=-1).flatten(-2)


class Attention(nn.Module):
    """Self-attention with rotary (relative) positions: no absolute position
    table, so utterances longer than those seen in training stay in range."""

    def __init__(self, channels, heads, dropout):
        super().__init__()
        self.heads, self.dropout = heads, dropout
        self.qkv = nn.Linear(channels, 3 * channels)
        self.out = nn.Linear(channels, channels)

    def forward(self, x, mask, table):
        b, t, c = x.shape
        q, k, v = self.qkv(x).view(b, t, 3, self.heads, c // self.heads).permute(2, 0, 3, 1, 4)
        # mask None: every position is real (the ONNX export), so no masking ops.
        y = F.scaled_dot_product_attention(rotate(q, table), rotate(k, table), v, attn_mask=None if mask is None else mask[:, None, None, :],
                                           dropout_p=self.dropout if self.training else 0.0)
        return self.out(y.transpose(1, 2).reshape(b, t, c))


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.norm1 = nn.LayerNorm(c.channels)
        self.attention = Attention(c.channels, c.heads, c.dropout)
        self.norm2 = nn.LayerNorm(c.channels)
        self.depthwise = nn.Conv1d(c.channels, c.channels, c.kernel, padding=c.kernel // 2, groups=c.channels)
        self.expand = nn.Linear(c.channels, c.feedforward)
        self.project = nn.Linear(c.feedforward, c.channels)
        self.dropout = nn.Dropout(c.dropout)

    def forward(self, x, mask, table):
        keep = 1.0 if mask is None else mask[..., None]
        x = (x + self.dropout(self.attention(self.norm1(x), mask, table))) * keep
        # Mask before the convolution so padded positions cannot leak back in.
        y = self.depthwise((self.norm2(x) * keep).transpose(1, 2)).transpose(1, 2)
        y = self.project(self.dropout(F.gelu(self.expand(y))))
        return (x + self.dropout(y)) * keep


class Stack(nn.Module):
    def __init__(self, c, layers):
        super().__init__()
        self.blocks = nn.ModuleList(Block(c) for _ in range(layers))
        self.norm = nn.LayerNorm(c.channels)
        self.width = c.channels // c.heads

    def forward(self, x, mask):
        table = rotary_table(x.shape[1], self.width, x.device)
        for block in self.blocks:
            x = block(x, mask, table)
        return self.norm(x) if mask is None else self.norm(x) * mask[..., None]


class Predictor(nn.Module):
    def __init__(self, c, outputs):
        super().__init__()
        p = c.predictor_channels
        self.conv1 = nn.Conv1d(c.channels, p, 3, padding=1)
        self.conv2 = nn.Conv1d(p, p, 3, padding=1)
        self.norm1, self.norm2 = nn.LayerNorm(p), nn.LayerNorm(p)
        self.drop = nn.Dropout(c.dropout)
        self.out = nn.Linear(p, outputs)

    def forward(self, x, mask):
        x = self.conv1((x * mask[..., None]).transpose(1, 2)).transpose(1, 2)
        x = self.drop(self.norm1(F.gelu(x))) * mask[..., None]
        x = self.conv2(x.transpose(1, 2)).transpose(1, 2)
        x = self.drop(self.norm2(F.gelu(x)))
        return self.out(x) * mask[..., None]


def pulse_train(f0, sample_rate, hop, limit=0.47, phase=None):
    """Band-limited pulse train [B, T*hop] with unit power for f0 [B, T] in Hz.

    Frame values sit at samples i*hop and are interpolated in the log domain.
    The sum of all harmonics below ``limit * sample_rate`` has the closed form
    sin((K+1/2)x) / (2 sin(x/2)) - 1/2; the top harmonic fades in and out so the
    signal stays continuous while the pitch glides. Float64 keeps the phase exact.
    """
    frames = f0.shape[1]
    knots = torch.log(f0.double().clamp_min(1.0))
    knots = torch.cat((knots, knots[:, -1:]), dim=1)
    position = torch.arange(frames * hop, device=f0.device, dtype=torch.float64) / hop
    low = position.floor().long()
    weight = position - low
    frequency = torch.exp(knots[:, low] * (1 - weight) + knots[:, low + 1] * weight)
    theta = 2 * math.pi * torch.cumsum(frequency / sample_rate, dim=1)
    if phase is not None:
        theta = theta + phase.double()[:, None]
    theta = torch.remainder(theta, 2 * math.pi)
    harmonics = (limit * sample_rate / frequency).clamp_min(1.0)
    whole = torch.floor(harmonics)
    denominator = 2 * torch.sin(theta / 2)
    tiny = denominator.abs() < 1e-7
    core = torch.where(tiny, whole, torch.sin((whole + 0.5) * theta) / torch.where(tiny, torch.ones_like(denominator), denominator) - 0.5)
    wave = core + (harmonics - whole) * torch.cos((whole + 1) * theta)
    return (wave * torch.sqrt(2.0 / harmonics)).float()


def filtered(source, response, fft, hop, window):
    """Time-varying filtering: response [B, frames, bins] multiplies the STFT."""
    spectrum = torch.stft(source, fft, hop, window=window, center=True, pad_mode="constant", return_complex=True)
    if spectrum.shape[-1] != response.shape[1]:
        raise ValueError("filter frames do not match the source")
    return torch.istft(spectrum * response.transpose(1, 2), fft, hop, window=window, center=True, length=source.shape[-1])


def cepstrum_response(causal, anticausal, fft):
    """Complex frequency response exp(FFT(cepstrum)). Causal coefficients give a
    minimum-phase filter; anticausal ones add a maximum-phase part (glottal pulse)."""
    buffer = causal.new_zeros(*causal.shape[:-1], fft)
    buffer[..., :causal.shape[-1]] = causal
    if anticausal is not None:
        buffer[..., fft - anticausal.shape[-1]:] = anticausal.flip(-1)
    spectrum = torch.fft.rfft(buffer, dim=-1)
    return torch.polar(torch.exp(spectrum.real.clamp(-14, 6)), spectrum.imag)


class SourceFilter(nn.Module):
    """Harmonic-plus-noise synthesis controlled per frame by two linear heads."""

    def __init__(self, c):
        super().__init__()
        self.config = c
        self.harmonic_steps, self.noise_steps = c.hop // c.synth_hop, c.hop // c.noise_hop
        self.harmonic = nn.Linear(c.channels, c.cep_causal + c.cep_anti + self.harmonic_steps)
        self.noise = nn.Linear(c.channels, c.noise_cep + self.noise_steps)
        for head, level in ((self.harmonic, -1.5), (self.noise, -2.5)):   # start quiet and spectrally flat
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)
            head.bias.data[0] = level

        def lifter(size, first):
            scale = 1.0 / (1.0 + torch.arange(first, first + size, dtype=torch.float32) / 4)
            if first == 0:
                scale[0] = 2.0      # coefficient 0 is the log gain and needs range
            return scale
        self.register_buffer("causal_lifter", lifter(c.cep_causal, 0), persistent=False)
        self.register_buffer("anti_lifter", lifter(c.cep_anti, 1), persistent=False)
        self.register_buffer("noise_lifter", lifter(c.noise_cep, 0), persistent=False)
        self.register_buffer("synth_window", torch.hann_window(c.synth_fft), persistent=False)
        self.register_buffer("noise_window", torch.hann_window(c.noise_fft), persistent=False)

    @staticmethod
    def _take(values, index):
        return values.gather(1, index[..., None].expand(-1, -1, values.shape[-1]))

    def _subframes(self, frames, lengths, steps):
        """Sub-frame j uses frame j // steps; indices past an utterance's end
        repeat its last sub-frame so padding never changes real audio. Two extra
        sub-frames cover the half window of zeros appended to the source."""
        sub = torch.arange(steps * frames + 3, device=lengths.device)[None].expand(len(lengths), -1)
        return torch.minimum(sub, (steps * lengths - 1).clamp_min(0)[:, None])

    @staticmethod
    def _shape(source, response, fft, hop, window):
        # Half a window of trailing zeros: the frames around an utterance's end are
        # then the same whether it stands alone or is padded inside a batch.
        return filtered(F.pad(source, (0, fft // 2)), response, fft, hop, window)[:, :source.shape[-1]]

    def forward(self, hidden, f0, lengths, noise=None, phase=None, voiced=None):     # voiced: unused here
        c = self.config
        frames = hidden.shape[1]
        samples = frames * c.hop
        with torch.autocast(device_type=hidden.device.type, enabled=False):
            hidden = hidden.float()
            audible = length_mask(lengths * c.hop, samples)
            last = (lengths - 1).clamp_min(0)[:, None]
            # Harmonic branch: envelope interpolated between frames, one gain per sub-frame.
            h = self.harmonic(hidden)
            split = c.cep_causal + c.cep_anti
            sub = self._subframes(frames, lengths, self.harmonic_steps)
            here, following = sub // self.harmonic_steps, torch.minimum((sub + 1) // self.harmonic_steps, last)
            causal = 0.5 * (self._take(h[..., :c.cep_causal], here) + self._take(h[..., :c.cep_causal], following)) * self.causal_lifter
            anti = 0.5 * (self._take(h[..., c.cep_causal:split], here) + self._take(h[..., c.cep_causal:split], following)) * self.anti_lifter
            causal = torch.cat((causal[..., :1] + h[..., split:].flatten(1).gather(1, sub)[..., None], causal[..., 1:]), dim=-1)
            harmonic_response = cepstrum_response(causal, anti, c.synth_fft)
            # Noise branch: one envelope per frame, four gains per frame for sharp consonants.
            n = self.noise(hidden)
            sub = self._subframes(frames, lengths, self.noise_steps)
            shape = self._take(n[..., :c.noise_cep], sub // self.noise_steps) * self.noise_lifter
            shape = torch.cat((shape[..., :1] + n[..., c.noise_cep:].flatten(1).gather(1, sub)[..., None], shape[..., 1:]), dim=-1)
            noise_response = cepstrum_response(shape, None, c.noise_fft)
            # Hold the last real pitch value through padding: the pitch glide inside an
            # utterance's final frame must not depend on what the batch was padded with.
            f0 = f0.float().gather(1, torch.minimum(torch.arange(frames, device=f0.device)[None], last))
            pulses = pulse_train(f0, c.sample_rate, c.hop, c.harmonic_limit, phase) * audible
            if noise is None:
                noise = torch.randn(hidden.shape[0], samples, device=hidden.device)
            wave = (self._shape(pulses, harmonic_response, c.synth_fft, c.synth_hop, self.synth_window)
                    + self._shape(noise * audible, noise_response, c.noise_fft, c.noise_hop, self.noise_window))
            return wave * audible


def _hann(size, device):
    window = torch.hann_window(size + 2, periodic=False, device=device)[1:-1]
    return (window / window.sum())[None, None]


def _highpass(cut, sample_rate, taps=63):
    """Windowed-sinc linear-phase high-pass FIR [1, 1, taps]."""
    n = torch.arange(taps, dtype=torch.float64) - (taps - 1) / 2
    low = 2 * cut / sample_rate * torch.sinc(2 * cut / sample_rate * n) * torch.hann_window(taps, periodic=False, dtype=torch.float64)
    low = low / low.sum()
    high = -low
    high[(taps - 1) // 2] += 1
    return high.float()[None, None]


def forced_voicing(tokens, owner, offset, owned, vowel_tokens, voiceless_tokens, edge, pause_tokens=None, pause_edge=0):
    """Frames whose voicing is forced on [B, T]: the frames of vowels, except ``edge``
    frames at a vowel side whose neighbour token is a voiceless consonant, and the last
    ``pause_edge`` frames of a vowel before a pause token. ``owner`` is each frame's
    token index, ``offset`` its frame index inside that token and ``owned`` that
    token's duration (all [B, T]). A vowel keeps at least half of its frames."""
    vowel = vowel_tokens[tokens].gather(1, owner)
    if edge <= 0 and pause_edge <= 0:
        return vowel
    voiceless = voiceless_tokens[tokens]
    none = torch.zeros_like(voiceless[:, :1])
    before = torch.cat((none, voiceless[:, :-1]), dim=1).gather(1, owner)
    after = torch.cat((voiceless[:, 1:], none), dim=1).gather(1, owner)
    cut = ((before & (offset < edge)) | (after & (offset >= owned - edge))) & (owned > 2 * edge)
    if pause_edge > 0:
        pause_next = torch.cat((pause_tokens[tokens][:, 1:], torch.ones_like(none)), dim=1).gather(1, owner)
        cut = cut | (pause_next & (offset >= owned - torch.minimum(owned // 2, torch.full_like(owned, pause_edge))))
    return vowel & ~cut


def voicing_gate(voiced, hop, length):
    """Per-sample gain [B, length] from frame voicing [B, T] (0 or 1), faded over 2 hops."""
    same = lambda x, k: F.conv1d(F.pad(x[:, None], ((k.shape[-1] - 1) // 2, k.shape[-1] // 2)), k)[:, 0]
    return same(voiced.float().repeat_interleave(hop, dim=1)[:, :length], _hann(2 * hop, voiced.device))


def pulse_postfilter(wave, pulses, voiced, hop, sample_rate, depth, cut=4000.0):
    """Bursts in the band above ``cut`` at each pulse, in voiced frames.

    wave and pulses [B, N] (the pulse train at the synthesis pitch), voiced
    [B, T] frame flags (0 or 1, T * hop >= N). The burst envelope is the positive
    part of the pulse train smoothed over 2 ms, divided by its 20 ms mean, so it
    averages 1 and the band keeps its level. Only convolutions, so it exports to ONNX."""
    n = wave.shape[-1]
    same = lambda x, k: F.conv1d(F.pad(x[:, None], ((k.shape[-1] - 1) // 2, k.shape[-1] // 2)), k)[:, 0]
    peaks = same(pulses.clamp_min(0), _hann(48, wave.device))
    envelope = peaks / (same(peaks, _hann(480, wave.device)) + 1e-6)
    gate = voicing_gate(voiced, hop, n)
    high = same(wave, _highpass(cut, sample_rate).to(wave.device))
    return wave + high * (depth * gate * (envelope - 1)).clamp_min(-1)


def eq_gains(points, fft, sample_rate):
    """Linear gain per rfft bin for (Hz, dB) points, interpolated over log
    frequency and flat beyond the ends. No points: all ones."""
    bins = fft // 2 + 1
    if not points:
        return torch.ones(bins)
    hz = torch.tensor([p[0] for p in points], dtype=torch.float64)
    db = torch.tensor([p[1] for p in points], dtype=torch.float64)
    if (hz <= 0).any() or (hz[1:] <= hz[:-1]).any():
        raise ValueError("output_eq needs rising, positive frequencies")
    where = torch.log(torch.linspace(0, sample_rate / 2, bins, dtype=torch.float64).clamp_min(hz[0]).clamp_max(hz[-1]))
    knots = torch.log(hz)
    index = torch.searchsorted(knots, where).clamp(1, len(knots) - 1) if len(knots) > 1 else torch.zeros_like(where, dtype=torch.long)
    if len(knots) == 1:
        return torch.full((bins,), 10 ** (float(db[0]) / 20)).float()
    left, right = knots[index - 1], knots[index]
    weight = ((where - left) / (right - left)).clamp(0, 1)
    gain = db[index - 1] * (1 - weight) + db[index] * weight
    return (10 ** (gain / 20)).float()


class ConvNeXt(nn.Module):
    def __init__(self, width, feedforward, layers):
        super().__init__()
        self.depthwise = nn.Conv1d(width, width, 7, padding=3, groups=width)
        self.norm = nn.LayerNorm(width)
        self.up = nn.Linear(width, feedforward)
        self.down = nn.Linear(feedforward, width)
        self.scale = nn.Parameter(torch.full((width,), 1.0 / layers))

    def forward(self, x, mask):                       # x [B,C,T], mask [B,1,T]
        y = self.depthwise(x * mask).transpose(1, 2)
        y = self.down(F.gelu(self.up(self.norm(y))))
        return (x + (self.scale * y).transpose(1, 2)) * mask


class Vocos(nn.Module):
    """ConvNeXt blocks predict log magnitude and phase per frame; an inverse STFT
    (hop = acoustic hop, Hann window of n_fft) gives the waveform. There is no
    upsampling network, so it stays fast on a CPU. The irfft plus overlap-add is
    written out (no torch.istft), so the same code exports to ONNX."""

    def __init__(self, c):
        super().__init__()
        self.config = c
        self.input = nn.Linear(c.channels + 1, c.vocos_channels)
        self.blocks = nn.ModuleList(ConvNeXt(c.vocos_channels, c.vocos_feedforward, c.vocos_layers) for _ in range(c.vocos_layers))
        self.norm = nn.LayerNorm(c.vocos_channels)
        self.output = nn.Linear(c.vocos_channels, c.synthesis_fft + 2)
        self.register_buffer("window", torch.hann_window(c.synthesis_fft), persistent=False)
        self.register_buffer("eq", eq_gains(c.output_eq, c.synthesis_fft, c.sample_rate), persistent=False)
        bins_hz = torch.fft.rfftfreq(c.synthesis_fft, 1 / c.sample_rate)
        self.register_buffer("prior_mask", (bins_hz <= c.prior_cutoff).float() if c.prior_cutoff else torch.ones_like(bins_hz),
                             persistent=False)
        if c.vocos_harmonic:
            bins = c.synthesis_fft // 2 + 1
            self.harmonic_input = nn.Linear(bins, c.vocos_channels)
            self.harmonic_gain = nn.Linear(c.vocos_channels, bins)
            for layer in (self.harmonic_input, self.harmonic_gain):
                nn.init.zeros_(layer.weight)
                nn.init.zeros_(layer.bias)

    def harmonic_spectrum(self, f0, lengths, phase=None, voiced=None):
        """STFT [B, T, bins] of a pulse train at f0, in the frames of the head
        (frame i centred on sample i * hop). Scaled so a pure tone of amplitude 1
        has a peak near 1. The last real pitch is held through padding. With
        ``prior_gate`` and frame ``voiced`` [B, T], the pulses follow the voicing."""
        c = self.config
        frames = f0.shape[1]
        last = (lengths - 1).clamp_min(0)[:, None]
        f0 = f0.float().gather(1, torch.minimum(torch.arange(frames, device=f0.device)[None], last))
        pulses = pulse_train(f0, c.sample_rate, c.hop, c.harmonic_limit, phase) * length_mask(lengths * c.hop, frames * c.hop)
        if c.prior_gate and voiced is not None:
            pulses = pulses * voicing_gate(voiced, c.hop, pulses.shape[1])
        padded = F.pad(pulses, (c.synthesis_fft // 2, c.synthesis_fft // 2))
        windowed = padded.unfold(1, c.synthesis_fft, c.hop)[:, :frames] * self.window
        return torch.fft.rfft(windowed) * (2.0 / self.window.sum()) * self.prior_mask

    @staticmethod
    def unit_phase(spectrum):
        """spectrum / |spectrum|, and 1 where the spectrum is zero (padding)."""
        size = spectrum.abs()
        return torch.where(size > 1e-12, spectrum / size.clamp_min(1e-12), torch.ones_like(spectrum))

    @staticmethod
    def harmonic_features(magnitude):
        # Zero between the harmonics and below 1 at a peak, so the new input layer
        # gets small, sparse values and does not swamp the trained input.
        return torch.log1p(magnitude / 0.01) / 4

    def overlap_add(self, frames, mask):             # frames [B,T,n_fft], mask [B,T] -> [B,(T-1)*hop+n_fft]
        c = self.config
        size = (frames.shape[1] - 1) * c.hop + c.synthesis_fft
        fold = lambda x: F.fold(x.transpose(1, 2), (1, size), (1, c.synthesis_fft), stride=(1, c.hop))[:, 0, 0]
        # Only real frames count in the window normalization, so padding never changes a row's audio.
        weight = fold(self.window ** 2 * mask[..., None])
        return fold(frames * self.window * mask[..., None]) / weight.clamp_min(1e-5)

    def forward(self, hidden, f0, lengths, noise=None, phase=None, voiced=None):
        c = self.config
        frames = hidden.shape[1]
        with torch.autocast(device_type=hidden.device.type, enabled=False):
            mask = length_mask(lengths, frames)[:, None].float()
            pitch = torch.log(f0.float() / c.pitch_reference_hz)[..., None]
            x = self.input(torch.cat((hidden.float(), pitch), dim=-1))
            if c.vocos_harmonic or c.vocos_phase_prior:
                prior = self.harmonic_spectrum(f0, lengths, phase, voiced)
            if c.vocos_harmonic:
                x = x + self.harmonic_input(self.harmonic_features(prior.abs()))
            x = x.transpose(1, 2) * mask
            for block in self.blocks:
                x = block(x, mask)
            x = self.norm(x.transpose(1, 2))
            out = self.output(x)
            bins = c.synthesis_fft // 2 + 1
            magnitude = torch.exp(out[..., :bins].clamp(max=7.0))
            angle = out[..., bins:]
            spectrum = torch.complex(magnitude * torch.cos(angle), magnitude * torch.sin(angle))
            if c.vocos_phase_prior:
                spectrum = spectrum * self.unit_phase(prior)
            if c.vocos_harmonic:
                # Amplitude scale on purpose: a factor here also multiplies the
                # effective learning rate of the gain (Adam steps are fixed in size).
                # Was: STFT scale (x 256), and the branched run diverged.
                spectrum = spectrum + self.harmonic_gain(x) * prior
            if c.output_eq:
                spectrum = spectrum * self.eq
            wave = self.overlap_add(torch.fft.irfft(spectrum, n=c.synthesis_fft), mask[:, 0])
            # Frame i is centred on sample i * hop, as in the source-filter head.
            wave = wave[:, c.synthesis_fft // 2:c.synthesis_fft // 2 + frames * c.hop]
            return wave * length_mask(lengths * c.hop, frames * c.hop)


class FlowProsody(nn.Module):
    """Samples prosody per token by flow matching: log(1 + frames), mean log
    pitch, pitch change across the token and mean energy. The network predicts
    the velocity from noise to the target; a few Euler steps follow it at
    inference. A regression predicts the average delivery, which sounds flat;
    a sample gives a delivery that the speaker could have used. It runs on
    tokens, not frames, so it costs little time."""

    DIM = 4

    def __init__(self, c):
        super().__init__()
        self.input = nn.Linear(self.DIM + 5, c.channels)
        self.stack = Stack(c, c.flow_layers)
        self.output = nn.Linear(c.channels, self.DIM)

    def velocity(self, x, t, hidden, mask):          # x [B,N,DIM], t [B], hidden [B,N,C]
        t = t[:, None, None].expand(-1, x.shape[1], 1)
        time = torch.cat((t, torch.sin(2 * math.pi * t), torch.cos(2 * math.pi * t),
                          torch.sin(4 * math.pi * t), torch.cos(4 * math.pi * t)), dim=-1)
        h = (hidden + self.input(torch.cat((x, time), dim=-1))) * mask[..., None]
        return self.output(self.stack(h, mask)) * mask[..., None]

    def loss(self, target, hidden, mask):
        noise = torch.randn_like(target)
        t = torch.rand(target.shape[0], device=target.device, dtype=target.dtype)
        moved = (1 - t[:, None, None]) * noise + t[:, None, None] * target
        error = (self.velocity(moved, t, hidden, mask) - (target - noise)).square().mean(-1)
        return (error * mask).sum() / mask.sum().clamp_min(1)

    def sample(self, hidden, mask, noise, steps):
        x, step = noise * mask[..., None], 1.0 / steps
        for i in range(steps):
            t = torch.full((x.shape[0],), i * step, device=x.device, dtype=x.dtype)
            x = x + step * self.velocity(x, t, hidden, mask)
        return x


class Doosha(nn.Module):
    def __init__(self, config=Config()):
        super().__init__()
        self.config = c = config
        self.tokens = nn.Embedding(c.vocab_size, c.channels, padding_idx=0)
        self.stress = nn.Embedding(3, c.channels)
        self.voices = nn.Embedding(len(c.speakers), c.channels)
        self.encoder = Stack(c, c.encoder_layers)
        # Outputs per token: log(1 + frames) and, for pause-capable tokens, a
        # "has frames at all" logit. A pause is absent more often than present, so
        # one regression would average both cases into a pause that is too short.
        self.duration = Predictor(c, 2)
        if c.flow_layers:
            self.flow = FlowProsody(c)
            self.token_prosody_projection = nn.Linear(FlowProsody.DIM, c.channels)
        self.frame_voices = nn.Embedding(len(c.speakers), c.channels)
        self.frame_position = nn.Linear(3, c.channels)
        self.prosody_stack = Stack(c, c.prosody_layers)
        # Outputs: continuous log(F0/reference), voiced logit, normalized log RMS energy.
        self.prosody_head = nn.Linear(c.channels, 3)
        self.prosody_projection = nn.Linear(3, c.channels)
        self.acoustic_stack = Stack(c, c.acoustic_layers)
        self.vocoder = Vocos(c) if c.vocoder == "vocos" else SourceFilter(c)
        phones = torch.zeros(c.vocab_size, dtype=torch.bool)
        phones[sorted(PHONE_IDS)] = True
        self.register_buffer("phone_tokens", phones, persistent=False)
        vowels = torch.zeros(c.vocab_size, dtype=torch.bool)
        vowels[[SYMBOL_TO_ID[v] for v in VOWELS]] = True
        self.register_buffer("vowel_tokens", vowels, persistent=False)
        voiceless = torch.zeros(c.vocab_size, dtype=torch.bool)
        voiceless[[SYMBOL_TO_ID[v] for v in VOICELESS]] = True
        self.register_buffer("voiceless_tokens", voiceless, persistent=False)
        pauses = torch.zeros(c.vocab_size, dtype=torch.bool)
        pauses[[SYMBOL_TO_ID[p] for p in (BOS, EOS) + PUNCTUATION]] = True
        self.register_buffer("pause_tokens", pauses, persistent=False)

    def encode(self, tokens, stress, lengths, speakers):
        if tokens.ndim != 2 or stress.shape != tokens.shape or lengths.shape != (tokens.shape[0],) or speakers.shape != lengths.shape:
            raise ValueError("expected tokens[B,N], stress[B,N], lengths[B], speakers[B]")
        if tokens.shape[1] > self.config.max_tokens or bool((lengths < 1).any()) or bool((lengths > tokens.shape[1]).any()):
            raise ValueError("invalid token length")
        mask = length_mask(lengths, tokens.shape[1])
        x = (self.tokens(tokens) + self.stress(stress) + self.voices(speakers)[:, None]) * mask[..., None]
        return self.encoder(x, mask), mask

    def expand(self, hidden, durations, token_mask, speakers, size=None):
        """Repeat token states by integer durations (zero is allowed for pause
        tokens) and add each frame's position inside its token. ``size`` pads the
        frame axis to the padded size of the batch (default: the longest utterance)."""
        if durations.shape != token_mask.shape or bool((durations < 0).any()) or bool((durations[~token_mask] != 0).any()):
            raise ValueError("invalid durations")
        lengths = durations.sum(1)
        if bool((lengths < 1).any()):
            raise ValueError("utterance has no frames")
        if bool((lengths > self.config.max_frames).any()):
            raise UtteranceTooLong("utterance exceeds max_frames; split the input")
        size = int(lengths.max()) if size is None else size
        ends = durations.cumsum(1)
        frame = torch.arange(size, device=hidden.device)[None].expand(hidden.shape[0], size).contiguous()
        index = torch.searchsorted(ends, frame, right=True).clamp(max=durations.shape[1] - 1)
        owned = durations.gather(1, index).clamp_min(1)
        offset = frame - (ends.gather(1, index) - durations.gather(1, index))
        relative = (offset.to(hidden.dtype) + 0.5) / owned
        features = torch.stack((relative, 1 - relative, torch.log1p(owned.to(hidden.dtype)) / 4), dim=-1)
        mask = frame < lengths[:, None]
        expanded = hidden.gather(1, index[..., None].expand(-1, -1, hidden.shape[-1]))
        expanded = expanded + self.frame_position(features) + self.frame_voices(speakers)[:, None]
        return expanded * mask[..., None], mask, lengths

    @staticmethod
    def token_prosody(durations, prosody, token_mask):
        """Targets of ``FlowProsody`` from frame targets [B,T,3]: log(1 + frames),
        mean log pitch, last minus first log pitch, mean energy. The recorded
        pitch is continuous (unvoiced stretches are interpolated). A token with
        no frames takes the pitch and energy of the frame where it sits."""
        last_frame = prosody.shape[1] - 1
        ends = durations.cumsum(1)
        starts = ends - durations
        values = prosody[..., (0, 2)].float()
        total = F.pad(values.cumsum(1), (0, 0, 1, 0))
        take = lambda x, index: x.gather(1, index[..., None].expand(-1, -1, x.shape[-1]))
        mean = (take(total, ends) - take(total, starts)) / durations.clamp_min(1)[..., None]
        first = starts.clamp(max=last_frame)
        last = torch.where(durations > 0, ends - 1, starts).clamp(max=last_frame)
        has = (durations > 0)[..., None]
        mean = torch.where(has, mean, take(values, first))
        slope = take(values[..., :1], last) - take(values[..., :1], first)
        result = torch.cat((torch.log1p(durations.float())[..., None], mean[..., :1], slope, mean[..., 1:]), dim=-1)
        return result * token_mask[..., None]

    def condition_tokens(self, hidden, token_prosody, mask):
        """Add the token prosody to the token states before the frame expansion."""
        return (hidden + self.token_prosody_projection(token_prosody.to(hidden.dtype))) * mask[..., None]

    def sample_durations(self, sampled, mask, tokens, speed=1.0):
        """Frames per token from sampled log(1 + frames). A phoneme lasts at
        least one frame; a pause-capable token is absent below half a frame."""
        frames = torch.round(torch.expm1(sampled[..., 0].float().clamp(0, math.log1p(400))) / speed).long()
        frames = torch.where(self.phone_tokens[tokens], frames.clamp_min(1), frames)
        return frames * mask

    def predict_prosody(self, frames, frame_mask):
        hidden = self.prosody_stack(frames, frame_mask)
        return hidden, self.prosody_head(hidden) * frame_mask[..., None]

    @staticmethod
    def hard_prosody(prediction):
        """What the decoder is conditioned on when it is not teacher-forced."""
        return torch.stack((prediction[..., 0].clamp(-2.0, 1.5), (prediction[..., 1] > 0).to(prediction.dtype),
                            prediction[..., 2].clamp(-4.5, 3.0)), dim=-1)

    def decode(self, prosody_hidden, condition, frame_mask):
        return self.acoustic_stack((prosody_hidden + self.prosody_projection(condition)) * frame_mask[..., None], frame_mask)

    def frequency(self, log_f0):
        c = self.config
        return (c.pitch_reference_hz * torch.exp(log_f0.float())).clamp(c.f0_min, c.f0_max)

    def predict_durations(self, hidden, mask, tokens, speed=1.0):
        output = self.duration(hidden, mask).float()
        frames = torch.round(torch.expm1(output[..., 0].clamp(0, math.log1p(400))) / speed).long().clamp_min(1)
        # Every phoneme is audible for at least one frame. A pause-capable token
        # (edge, punctuation, word boundary) lasts its predicted length when the
        # presence logit says there is a pause, and vanishes otherwise.
        present = self.phone_tokens[tokens] | (output[..., 1] > 0)
        return torch.where(present, frames, torch.zeros_like(frames)) * mask

    @staticmethod
    def widen_pitch(prosody, frame_mask, pitch_range):
        """Scale the predicted pitch movement around each utterance's voiced mean.
        Regression predicts a flatter contour than the recordings; values above 1
        restore range (1.0 leaves the prediction untouched)."""
        if pitch_range == 1.0:
            return prosody
        voiced = ((prosody[..., 1] > 0) & frame_mask).to(prosody.dtype)
        mean = (prosody[..., 0] * voiced).sum(1, keepdim=True) / voiced.sum(1, keepdim=True).clamp_min(1)
        pitch = mean + (prosody[..., 0] - mean) * pitch_range
        return torch.cat((pitch[..., None], prosody[..., 1:]), dim=-1) * frame_mask[..., None]

    @staticmethod
    def pitch_wobble(shape, semitones, seed, device):
        """Small random pitch movement for the oscillator only (log-F0 units).
        Recorded pitch has cycle-to-cycle irregularity that a predicted contour
        lacks; two thirds of the wobble is slow drift, one third frame-level."""
        generator = torch.Generator().manual_seed(seed + 7919)
        fast = torch.randn(shape, generator=generator)
        slow = F.avg_pool1d(torch.randn(shape[0], 1, shape[1] + 16, generator=generator), 17, stride=1)[:, 0]
        slow = slow / slow.std().clamp_min(1e-6)
        return ((2 * slow + fast) / 5 ** 0.5 * semitones * math.log(2) / 12).to(device)

    @torch.inference_mode()
    def synthesize(self, tokens, stress, lengths, speakers, speed=1.0, pitch_shift=0.0, seed=0, pitch_range=1.0, pitch_jitter=0.0,
                   voiced_vowels=True):
        """Free-running synthesis: predicted durations, pitch, voicing and energy."""
        if not math.isfinite(speed) or not 0.25 <= speed <= 4 or not math.isfinite(pitch_shift) or not 0 <= pitch_range <= 3:
            raise ValueError("speed must be between 0.25 and 4, pitch_shift finite and pitch_range between 0 and 3")
        hidden, mask = self.encode(tokens, stress, lengths, speakers)
        if self.config.flow_layers:
            # One noise row per utterance at its own length, as for the waveform noise.
            noise = nn.utils.rnn.pad_sequence([torch.randn(int(n), FlowProsody.DIM, generator=torch.Generator().manual_seed(seed + 104729 + row))
                                               for row, n in enumerate(lengths)], batch_first=True).to(hidden.device, hidden.dtype)
            sampled = self.flow.sample(hidden, mask, noise * self.config.flow_temperature, self.config.flow_steps)
            durations = self.sample_durations(sampled, mask, tokens, speed)
            sampled = torch.cat((torch.log1p(durations.to(sampled.dtype))[..., None], sampled[..., 1:]), dim=-1) * mask[..., None]
            hidden = self.condition_tokens(hidden, sampled, mask)
        else:
            durations = self.predict_durations(hidden, mask, tokens, speed)
        frames, frame_mask, frame_lengths = self.expand(hidden, durations, mask, speakers)
        prosody_hidden, prosody = self.predict_prosody(frames, frame_mask)
        if voiced_vowels:
            # The pitch tracker missed creaky vowels in the recordings, and the
            # voicing predictor learned to drop whole vowels (heard as a whispered
            # word). A vowel is voiced by definition, so its frames are kept voiced.
            ends = durations.cumsum(1)
            frame = torch.arange(frames.shape[1], device=tokens.device)[None].expand(len(lengths), -1).contiguous()
            owner = torch.searchsorted(ends, frame, right=True).clamp(max=tokens.shape[1] - 1)
            owned = durations.gather(1, owner)
            offset = frame - (ends.gather(1, owner) - owned)
            vowel = forced_voicing(tokens, owner, offset, owned, self.vowel_tokens, self.voiceless_tokens,
                                   self.config.voicing_edge, self.pause_tokens, self.config.pause_edge) & frame_mask
            prosody = torch.cat((prosody[..., :1], torch.where(vowel, prosody[..., 1].clamp_min(2.0), prosody[..., 1])[..., None],
                                 prosody[..., 2:]), dim=-1)
        prosody = self.widen_pitch(prosody, frame_mask, pitch_range)
        acoustic = self.decode(prosody_hidden, self.hard_prosody(prosody), frame_mask)
        # One noise stream per row, drawn at the row's own length, so batching or
        # padding never changes a row's audio.
        noise = nn.utils.rnn.pad_sequence([torch.randn(int(n) * self.config.hop, generator=torch.Generator().manual_seed(seed + row))
                                           for row, n in enumerate(frame_lengths)], batch_first=True)
        pitch = prosody[..., 0] + pitch_shift
        pitch_jitter = pitch_jitter or self.config.pitch_jitter
        if pitch_jitter > 0:
            pitch = pitch + self.pitch_wobble(pitch.shape, pitch_jitter, seed, pitch.device)
        voiced = ((prosody[..., 1] > 0) & frame_mask).float()
        wave = self.vocoder(acoustic, self.frequency(pitch), frame_lengths, noise=noise.to(hidden.device), voiced=voiced)
        if self.config.pulse_postfilter:
            c = self.config
            last = (frame_lengths - 1).clamp_min(0)[:, None]
            f0 = self.frequency(pitch).gather(1, torch.minimum(torch.arange(pitch.shape[1], device=pitch.device)[None], last))
            # Pulses stop at each row's end, so padding in a batch never changes a row.
            pulses = pulse_train(f0, c.sample_rate, c.hop, c.harmonic_limit) * length_mask(frame_lengths * c.hop, f0.shape[1] * c.hop)
            voiced = (prosody[..., 1] > 0) & frame_mask
            wave = pulse_postfilter(wave, pulses, voiced, c.hop, c.sample_rate, c.pulse_postfilter)
            wave = wave * length_mask(frame_lengths * c.hop, wave.shape[1])
        return wave, frame_lengths * self.config.hop, {"durations": durations, "prosody": prosody, "frame_mask": frame_mask}
