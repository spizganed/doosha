import math
import unittest
import torch
from doosha.config import Config
from doosha.model import Doosha


class VocosTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.c = Config(vocoder="vocos")
        self.v = Doosha(self.c).vocoder.eval()

    def test_padding_does_not_change_a_row(self):
        c = self.c
        h, f0, lengths = torch.randn(2, 50, c.channels), torch.full((2, 50), 200.0), torch.tensor([50, 30])
        batch = self.v(h, f0, lengths)
        alone = self.v(h[1:, :30], f0[1:, :30], lengths[1:])
        self.assertEqual(tuple(batch.shape), (2, 50 * c.hop))
        self.assertLess((batch[1, :30 * c.hop] - alone[0]).abs().max().item(), 1e-5)
        self.assertEqual(batch[1, 30 * c.hop:].abs().max().item(), 0.0)

    def test_harmonic_prior_starts_silent_and_keeps_padding_rules(self):
        c = Config(vocoder="vocos", vocos_harmonic=True)
        torch.manual_seed(0)
        plain = Doosha(self.c).vocoder.eval()
        v = Doosha(c).vocoder.eval()
        v.load_state_dict(plain.state_dict(), strict=False)
        h, f0, lengths = torch.randn(2, 50, c.channels), torch.full((2, 50), 200.0), torch.tensor([50, 30])
        # Zero layers: the branched model sounds the same as the old one.
        self.assertLess((v(h, f0, lengths) - plain(h, f0, lengths)).abs().max().item(), 1e-5)
        torch.nn.init.normal_(v.harmonic_input.weight, std=0.05)
        torch.nn.init.normal_(v.harmonic_gain.weight, std=0.05)
        batch = v(h, f0, lengths)
        alone = v(h[1:, :30], f0[1:, :30], lengths[1:])
        self.assertLess((batch[1, :30 * c.hop] - alone[0]).abs().max().item(), 1e-5)
        self.assertEqual(batch[1, 30 * c.hop:].abs().max().item(), 0.0)

    def test_phase_prior_keeps_padding_rules(self):
        c = Config(vocoder="vocos", vocos_harmonic=True, vocos_phase_prior=True)
        torch.manual_seed(0)
        v = Doosha(c).vocoder.eval()
        h, f0, lengths = torch.randn(2, 50, c.channels), torch.full((2, 50), 200.0), torch.tensor([50, 30])
        batch = v(h, f0, lengths)
        alone = v(h[1:, :30], f0[1:, :30], lengths[1:])
        self.assertLess((batch[1, :30 * c.hop] - alone[0]).abs().max().item(), 1e-4 * batch.abs().max().item())
        self.assertEqual(batch[1, 30 * c.hop:].abs().max().item(), 0.0)

    def test_phase_prior_with_zero_head_phase_follows_the_pulse_train(self):
        # Head phase 0 and a flat magnitude: each bin takes the phase of the prior.
        # The hop is two pitch periods, so every frame of the prior is the same,
        # and the output repeats with the hop: no phase jumps between frames.
        c = Config(vocoder="vocos", vocos_phase_prior=True)
        v = Doosha(c).vocoder.eval()
        torch.nn.init.zeros_(v.output.weight)
        torch.nn.init.zeros_(v.output.bias)
        f0, lengths = torch.full((1, 80), 187.5), torch.tensor([80])
        wave = v(torch.zeros(1, 80, c.channels), f0, lengths)[0]
        period = c.hop                                         # 2 periods of 187.5 Hz
        middle = wave[20 * c.hop:60 * c.hop]
        shifted = wave[20 * c.hop + period:60 * c.hop + period]
        self.assertLess(float((middle - shifted).abs().max()), 0.05 * float(middle.abs().max()))

    def test_harmonic_spectrum_peaks_at_the_harmonics(self):
        c = Config(vocoder="vocos", vocos_harmonic=True)
        v = Doosha(c).vocoder
        spectrum = v.harmonic_spectrum(torch.full((1, 40), 187.5), torch.tensor([40]))[0, 20].abs()
        step = 187.5 / (c.sample_rate / c.n_fft)               # 8 bins between harmonics
        peaks = torch.topk(spectrum[:200], 5).indices.sort().values.float()
        self.assertTrue(torch.allclose(peaks / step, torch.round(peaks / step), atol=0.01))

    def test_output_eq_gains(self):
        from doosha.model import eq_gains
        c = self.c
        gains = eq_gains(((100.0, -6.0), (1000.0, 6.0)), c.n_fft, c.sample_rate)
        hz = torch.linspace(0, c.sample_rate / 2, c.n_fft // 2 + 1)
        db = 20 * torch.log10(gains)
        self.assertAlmostEqual(float(db[0]), -6.0, places=4)                     # flat below the first point
        self.assertAlmostEqual(float(db[-1]), 6.0, places=4)                     # flat above the last point
        middle = int(torch.argmin((hz - 316.2).abs()))                            # log-midpoint of 100 and 1000 Hz
        self.assertAlmostEqual(float(db[middle]), 0.0, delta=0.5)                # bins are 23 Hz apart
        self.assertTrue(torch.equal(eq_gains((), c.n_fft, c.sample_rate), torch.ones(c.n_fft // 2 + 1)))
        # A flat +6 dB EQ doubles the output.
        torch.manual_seed(0)
        plain = Doosha(c).vocoder.eval()
        louder = Doosha(Config(vocoder="vocos", output_eq=((1000.0, 20 * math.log10(2)),))).vocoder.eval()
        louder.load_state_dict(plain.state_dict())
        h, f0, lengths = torch.randn(1, 40, c.channels), torch.full((1, 40), 200.0), torch.tensor([40])
        torch.testing.assert_close(louder(h, f0, lengths), 2 * plain(h, f0, lengths), atol=1e-5, rtol=1e-4)
        self.assertEqual(Config.from_dict(louder.config.to_dict()).output_eq, louder.config.output_eq)

    def test_overlap_add_inverts_windowed_frames(self):
        c = self.c
        x = torch.randn(1, 40 * c.hop + c.n_fft)
        frames = x.unfold(1, c.n_fft, c.hop) * self.v.window
        out = self.v.overlap_add(frames, torch.ones(1, frames.shape[1]))
        inner = slice(c.n_fft, out.shape[1] - c.n_fft)
        self.assertLess((out[0, inner] - x[0, inner]).abs().max().item(), 1e-4)
