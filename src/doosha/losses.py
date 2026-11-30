import math
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.parametrizations import weight_norm


def masked_mean(value, mask):
    return (value * mask).sum() / mask.sum().clamp_min(1)


def magnitude(wave, fft, hop, window):
    spectrum = torch.stft(wave.float(), fft, hop, window=window, center=True, pad_mode="constant", return_complex=True)
    # sqrt(re^2 + im^2 + eps): finite gradient at exact zeros (padding, silence).
    return torch.view_as_real(spectrum).square().sum(-1).add(1e-9).sqrt()


def mel_filterbank(sample_rate, fft, n_mels):
    """Slaney-scale triangular filters with area normalisation, [n_mels, bins]."""
    step, knee, slope = 200.0 / 3, 1000.0, math.log(6.4) / 27

    def to_hz(mel):
        return torch.where(mel < knee / step, mel * step, knee * torch.exp((mel - knee / step) * slope))
    top = knee / step + math.log(sample_rate / 2 / knee) / slope if sample_rate / 2 > knee else sample_rate / 2 / step
    points = to_hz(torch.linspace(0, top, n_mels + 2, dtype=torch.float64))
    bins = torch.linspace(0, sample_rate / 2, fft // 2 + 1, dtype=torch.float64)
    rising = (bins[None] - points[:-2, None]) / (points[1:-1] - points[:-2])[:, None]
    falling = (points[2:, None] - bins[None]) / (points[2:] - points[1:-1])[:, None]
    weights = torch.minimum(rising, falling).clamp_min(0) * (2.0 / (points[2:] - points[:-2]))[:, None]
    return weights.float()


class SpectralLoss(nn.Module):
    """Multi-resolution STFT and log-mel distances over whole utterances.

    Frames whose centre lies beyond an utterance's length are masked, so padded
    batches give the same value as the utterances would alone. No parameters.
    """

    def __init__(self, sample_rate, resolutions=((512, 128), (1024, 256), (2048, 512)), mel=(1024, 256, 80)):
        super().__init__()
        self.resolutions, self.mel, self.sample_rate = tuple(resolutions), tuple(mel), sample_rate
        for fft in {fft for fft, _ in self.resolutions} | {self.mel[0]}:
            self.register_buffer(f"window_{fft}", torch.hann_window(fft), persistent=False)
        self.register_buffer("filters", mel_filterbank(sample_rate, self.mel[0], self.mel[2]), persistent=False)

    def log_mel(self, wave):
        fft, hop, _ = self.mel
        return torch.log((self.filters @ magnitude(wave, fft, hop, getattr(self, f"window_{fft}"))).clamp_min(1e-5))

    def phase_time_difference(self, predicted, target, lengths, fft=1024, hop=256):
        """Anti-wrapped loss on the phase change from frame to frame (the
        instantaneous frequency), as in APNet/APNet2. A constant phase offset per
        bin cancels, so a random start phase of the pulse train does not matter.
        Each bin counts by the recorded magnitude, so noise-like bins with no
        energy do not drive it."""
        window = getattr(self, f"window_{fft}")
        stft = lambda w: torch.stft(w.float(), fft, hop, window=window, center=True, pad_mode="constant", return_complex=True)
        p, t = stft(predicted), stft(target)
        mask = (torch.arange(p.shape[-1], device=p.device)[None] * hop < lengths[:, None]).float()[:, None]
        pair = mask[..., 1:] * mask[..., :-1]
        # Phase change of each bin between frames, from the product with the
        # conjugate of the previous frame (no explicit unwrapping).
        change = lambda x: torch.angle(x[..., 1:] * x[..., :-1].conj())
        error = torch.remainder(change(p) - change(t) + math.pi, 2 * math.pi) - math.pi
        weight = (t.abs()[..., 1:] * t.abs()[..., :-1]).sqrt() * pair
        return (error.abs() * weight).sum() / weight.sum().clamp_min(1e-9)

    def high_envelope(self, predicted, target, lengths, low_hz=5000.0, fft=128, hop=32, smooth=15):
        """Timing of the energy above ``low_hz``: its log envelope in 5 ms windows every
        1.3 ms, minus its own 20 ms moving average, predicted against recorded (L1).
        Natural speech has a burst there at each glottal pulse; a steady hiss has a flat
        envelope. The level is left to the spectral losses: only the modulation counts."""
        window = torch.hann_window(fft, device=predicted.device)
        bins = torch.fft.rfftfreq(fft, 1 / self.sample_rate).to(predicted.device) >= low_hz
        def modulation(x):
            power = magnitude(x, fft, hop, window)[:, bins].square().sum(1)
            level = torch.log(power + 1e-7)
            kernel = torch.ones(1, 1, smooth, device=x.device) / smooth
            return level - F.conv1d(F.pad(level[:, None], (smooth // 2, smooth // 2), mode="replicate"), kernel)[:, 0]
        p, t = modulation(predicted), modulation(target)
        mask = (torch.arange(p.shape[-1], device=p.device)[None] * hop < lengths[:, None]).float()
        return ((p - t).abs() * mask).sum() / mask.sum().clamp_min(1)

    def texture(self, predicted, target, lengths, low_hz=2000.0):
        """Fine detail above ``low_hz``: for each log-mel band there, the mean
        absolute change from frame to frame in each utterance, predicted against
        recorded. A point-wise loss rewards the average and smooths this detail
        away; this term matches its amount, not its values."""
        hop = self.mel[1]
        p, t = self.log_mel(predicted), self.log_mel(target)
        centres = self.filters.argmax(-1).float() * self.sample_rate / self.mel[0]
        high = centres >= low_hz
        frames = torch.arange(p.shape[-1], device=p.device)
        pair = ((frames[1:][None] * hop < lengths[:, None]).float())[:, None]       # both frames real
        change = lambda x: ((x[:, high, 1:] - x[:, high, :-1]).abs() * pair).sum(-1) / pair.sum(-1).clamp_min(1)
        return (change(p) - change(t)).abs().mean()

    def forward(self, predicted, target, lengths):
        total = predicted.new_zeros((), dtype=torch.float32)
        for fft, hop in self.resolutions:
            window = getattr(self, f"window_{fft}")
            p, t = magnitude(predicted, fft, hop, window), magnitude(target, fft, hop, window)
            mask = (torch.arange(p.shape[-1], device=p.device)[None] * hop < lengths[:, None]).float()[:, None]
            logarithmic = ((p.clamp_min(1e-5).log() - t.clamp_min(1e-5).log()).abs() * mask).sum() / (mask.sum() * p.shape[1]).clamp_min(1)
            # Spectral convergence per utterance; the floor keeps silent input finite.
            convergence = (((p - t).square() * mask).sum((1, 2)) + 1e-9).sqrt() / (t.square() * mask).sum((1, 2)).sqrt().clamp_min(1.0)
            total = total + logarithmic + convergence.mean()
        hop = self.mel[1]
        p, t = self.log_mel(predicted), self.log_mel(target)
        mask = (torch.arange(p.shape[-1], device=p.device)[None] * hop < lengths[:, None]).float()[:, None]
        mel = ((p - t).abs() * mask).sum() / (mask.sum() * p.shape[1]).clamp_min(1)
        return total / len(self.resolutions), mel


class PeriodDiscriminator(nn.Module):
    def __init__(self, period, channels=(1, 32, 96, 192, 384)):
        super().__init__()
        self.period = period
        self.layers = nn.ModuleList(weight_norm(nn.Conv2d(a, b, (5, 1), (3, 1), (2, 0))) for a, b in zip(channels[:-1], channels[1:]))
        self.output = weight_norm(nn.Conv2d(channels[-1], 1, (3, 1), padding=(1, 0)))

    def forward(self, wave):
        wave = F.pad(wave, (0, (-wave.shape[-1]) % self.period))
        x = wave.reshape(wave.shape[0], 1, -1, self.period)
        features = []
        for layer in self.layers:
            x = F.leaky_relu(layer(x), 0.1)
            features.append(x)
        return self.output(x), features


class SpectrogramDiscriminator(nn.Module):
    """``low_hz`` > 0: a high-band critic. It sees only the bins above ``low_hz``, on a
    log scale, so the quiet high band is not drowned by the loud low frequencies."""

    def __init__(self, fft, hop, channels=32, low_hz=0.0, sample_rate=24000):
        super().__init__()
        self.fft, self.hop, self.low = fft, hop, int(math.ceil(low_hz * fft / sample_rate)) if low_hz else 0
        self.register_buffer("window", torch.hann_window(fft), persistent=False)
        self.layers = nn.ModuleList([
            weight_norm(nn.Conv2d(1, channels, (3, 9), padding=(1, 4))),
            weight_norm(nn.Conv2d(channels, channels, (3, 9), stride=(1, 2), padding=(1, 4))),
            weight_norm(nn.Conv2d(channels, channels, (3, 9), stride=(1, 2), padding=(1, 4))),
            weight_norm(nn.Conv2d(channels, channels, (3, 9), stride=(1, 2), padding=(1, 4))),
            weight_norm(nn.Conv2d(channels, channels, (3, 3), padding=(1, 1))),
        ])
        self.output = weight_norm(nn.Conv2d(channels, 1, (3, 3), padding=(1, 1)))

    def forward(self, wave):
        x = magnitude(wave, self.fft, self.hop, self.window)
        if self.low:
            x = torch.log(x[:, self.low:] + 1e-5)
        x = x.transpose(1, 2)[:, None]                                         # [B,1,frames,bins]
        features = []
        for layer in self.layers:
            x = F.leaky_relu(layer(x), 0.1)
            features.append(x)
        return self.output(x), features


class Discriminators(nn.Module):
    """Training-only waveform critics. Never included in an inference export."""

    def __init__(self, periods=(2, 3, 5, 7, 11), resolutions=((512, 128), (1024, 256), (2048, 512)), high_band=()):
        super().__init__()
        self.networks = nn.ModuleList([PeriodDiscriminator(p) for p in periods]
                                      + [SpectrogramDiscriminator(fft, hop) for fft, hop in resolutions]
                                      + [SpectrogramDiscriminator(fft, hop, low_hz=low) for fft, hop, low in high_band])

    def forward(self, wave):
        return [network(wave) for network in self.networks]


def discriminator_loss(real, fake):
    # float32 sums: under bf16 autocast the critic outputs are bf16.
    return sum((r.float() - 1).square().mean() + f.float().square().mean()
               for (r, _), (f, _) in zip(real, fake)) / len(real)


def generator_gan_loss(real, fake):
    adversarial = sum((f.float() - 1).square().mean() for f, _ in fake) / len(fake)
    matching = sum(F.l1_loss(f.float(), r.detach().float())
                   for (_, rs), (_, fs) in zip(real, fake) for r, f in zip(rs, fs))
    matching = matching / sum(len(fs) for _, fs in fake)
    return adversarial, matching
