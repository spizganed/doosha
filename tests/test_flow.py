"""Flow-matching token prosody and the Vocos ONNX rewrite."""

import dataclasses
import math
import unittest

import torch

from helpers import sample, small_config
from doosha.data import collate
from doosha.export import Exportable
from doosha.model import Doosha
from doosha.train import TrainingSystem, keep_moments, load_compatible


def flow_config(**changes):
    return dataclasses.replace(small_config(), vocoder="vocos", vocos_channels=32, vocos_feedforward=64, vocos_layers=2,
                               flow_layers=1, flow_steps=3, **changes)


class FlowTest(unittest.TestCase):
    def test_token_prosody_targets(self):
        durations = torch.tensor([[2, 0, 3]])
        pitch = torch.tensor([0.0, 1.0, 2.0, 3.0, 4.0])
        energy = torch.tensor([1.0, 1.0, 5.0, 5.0, 5.0])
        prosody = torch.stack((pitch, torch.ones(5), energy), dim=-1)[None]
        result = Doosha.token_prosody(durations, prosody, torch.ones(1, 3, dtype=torch.bool))[0]
        torch.testing.assert_close(result[:, 0], torch.log1p(torch.tensor([2.0, 0.0, 3.0])))
        torch.testing.assert_close(result[:, 1], torch.tensor([0.5, 2.0, 3.0]))      # empty token: pitch where it sits
        torch.testing.assert_close(result[:, 2], torch.tensor([1.0, 0.0, 2.0]))      # last minus first frame
        torch.testing.assert_close(result[:, 3], torch.tensor([1.0, 5.0, 5.0]))

    def test_training_reaches_the_flow_and_synthesis_runs(self):
        torch.manual_seed(0)
        c = flow_config()
        system = TrainingSystem(c)
        batch = collate([sample(c), sample(c, voice=1)], "cpu")
        loss, terms, _ = system.objective(batch, 0.5)
        self.assertIn("flow", terms)
        loss.backward()
        self.assertGreater(float(system.model.flow.output.weight.grad.abs().sum()), 0)
        self.assertGreater(float(system.model.token_prosody_projection.weight.grad.abs().sum()), 0)
        model = system.model.eval()
        a = sample(c)
        wave, samples, details = model.synthesize(a["tokens"][None], a["stress"][None], torch.tensor([len(a["tokens"])]), torch.tensor([0]))
        phones = model.phone_tokens[a["tokens"]]
        self.assertTrue(bool((details["durations"][0][phones] >= 1).all()))
        self.assertEqual(wave.shape[1], int(samples[0]))

    def test_branch_with_harmonic_prior_keeps_the_adam_moments(self):
        torch.manual_seed(0)
        old_config, new_config = flow_config(), flow_config(vocos_harmonic=True)
        old = TrainingSystem(old_config)
        optimizer = torch.optim.AdamW(old.parameters())
        batch = collate([sample(old_config)], "cpu")
        old.objective(batch, 1.0)[0].backward()
        optimizer.step()
        state = {"config": old_config.to_dict(), "system": old.state_dict(), "optimizer": optimizer.state_dict()}
        new = TrainingSystem(new_config)
        loaded = load_compatible(new, state["system"])
        self.assertEqual(sorted(loaded["new"]), sorted(f"model.vocoder.harmonic_{a}.{b}" for a in ("input", "gain") for b in ("weight", "bias")))
        fresh = torch.optim.AdamW(new.parameters())
        kept = keep_moments(fresh, new, state, loaded)
        self.assertEqual(kept, len(list(old.parameters())))
        torch.testing.assert_close(fresh.state[new.model.vocoder.input.weight]["exp_avg"], optimizer.state[old.model.vocoder.input.weight]["exp_avg"])
        self.assertNotIn(new.model.vocoder.harmonic_gain.weight, fresh.state)
        # The first loss of the branch is the loss of its parent: the new layers start at zero.
        torch.manual_seed(1)
        a = old.objective(batch, 1.0, random_phase=False)[2]["reconstruction"]
        torch.manual_seed(1)
        b = new.objective(batch, 1.0, random_phase=False)[2]["reconstruction"]
        torch.testing.assert_close(a, b)

    def test_branch_to_a_deeper_vocos_head_starts_as_identity(self):
        import re
        from doosha.train import load_compatible
        torch.manual_seed(0)
        old_config = flow_config(vocos_harmonic=True)
        new_config = dataclasses.replace(old_config, vocos_layers=4)
        old, new = TrainingSystem(old_config), TrainingSystem(new_config)
        loaded = load_compatible(new, old.state_dict())
        self.assertIn("model.vocoder.blocks.3.scale", loaded["new"])
        parameters = dict(new.named_parameters())
        with torch.no_grad():   # the same rule as train.main
            for name in loaded["new"]:
                if re.search(r"vocoder\.blocks\.\d+\.scale$", name):
                    parameters[name].zero_()
        batch = collate([sample(old_config)], "cpu")
        torch.manual_seed(1)
        a = old.objective(batch, 1.0, random_phase=False)[2]["reconstruction"]
        torch.manual_seed(1)
        b = new.objective(batch, 1.0, random_phase=False)[2]["reconstruction"]
        torch.testing.assert_close(a, b)

    def test_branch_to_a_shorter_synthesis_window(self):
        from doosha.train import load_compatible, resample_head
        torch.manual_seed(0)
        old_config = flow_config(vocos_harmonic=True, vocos_phase_prior=True)
        new_config = dataclasses.replace(old_config, vocos_fft=512)
        old, new = TrainingSystem(old_config), TrainingSystem(new_config)
        weights, changed = resample_head(old.state_dict(), 1024, 512)
        loaded = load_compatible(new, weights)
        self.assertEqual(loaded["grown"] + loaded["new"], [])
        self.assertEqual(len(changed), 5)
        w = old.model.vocoder.output.weight
        torch.testing.assert_close(new.model.vocoder.output.weight[:257], w[:513][::2])     # same frequencies
        torch.testing.assert_close(new.model.vocoder.output.weight[257:], w[513:][::2])
        torch.testing.assert_close(new.model.vocoder.output.bias[:257], old.model.vocoder.output.bias[:513][::2] - math.log(2))
        batch = collate([sample(new_config)], "cpu")
        loss, terms, _ = new.objective(batch, 1.0)
        self.assertTrue(math.isfinite(float(loss)))

    def test_high_envelope_loss_sees_pulsed_highs(self):
        from doosha.losses import SpectralLoss
        torch.manual_seed(0)
        loss = SpectralLoss(24000)
        n = 24000
        noise = torch.randn(1, n)
        pulses = (torch.arange(n) % 120 < 12).float()                   # 200 Hz bursts
        lengths = torch.tensor([n])
        steady, pulsed = noise * 0.1, noise * 0.1 * (0.2 + 2 * pulses)
        self.assertLess(float(loss.high_envelope(pulsed, pulsed, lengths)), 1e-6)
        self.assertGreater(float(loss.high_envelope(steady, pulsed, lengths)), 0.3)
        self.assertLess(float(loss.high_envelope(steady * 3, steady, lengths)), 1e-3)          # the level does not count

    def test_prior_gate_and_cutoff(self):
        c = flow_config(vocos_phase_prior=True, prior_gate=True, prior_cutoff=3000.0)
        v = Doosha(c).vocoder
        f0, lengths = torch.full((1, 20), 200.0), torch.tensor([20])
        voiced = torch.cat((torch.ones(1, 10), torch.zeros(1, 10)), dim=1)
        prior = v.harmonic_spectrum(f0, lengths, voiced=voiced).abs()
        bins = torch.fft.rfftfreq(c.synthesis_fft, 1 / c.sample_rate)
        self.assertEqual(float(prior[..., bins > 3000].max()), 0.0)              # nothing above the cutoff
        self.assertGreater(float(prior[0, 3].max()), 0.1)                      # voiced frames keep their pulses
        self.assertLess(float(prior[0, 18].max()), 1e-6)                       # unvoiced frames get none

    def test_training_with_the_prior_gate(self):
        torch.manual_seed(0)
        c = flow_config(vocos_harmonic=True, vocos_phase_prior=True, prior_gate=True)
        system = TrainingSystem(c)
        batch = collate([sample(c), sample(c, voice=1)], "cpu")
        loss, _, _ = system.objective(batch, 1.0)
        loss.backward()
        self.assertTrue(math.isfinite(float(loss)))

    def test_pitch_jitter_in_the_export(self):
        torch.manual_seed(0)
        c = flow_config(flow_temperature=0.0, vocos_phase_prior=True, pitch_jitter=0.25)
        model = Doosha(c).eval()
        a = sample(c)
        tokens, stress = a["tokens"][None], a["stress"][None]
        one = lambda value: torch.tensor([value])
        with torch.no_grad():
            first, d1 = Exportable(model)(tokens, stress, torch.tensor([1]), one(1.0), one(0.0), one(1.0))
            second, d2 = Exportable(model)(tokens, stress, torch.tensor([1]), one(1.0), one(0.0), one(1.0))
        self.assertTrue(torch.equal(d1, d2))                                   # timing is not touched
        self.assertTrue(bool(torch.isfinite(first).all()))
        self.assertGreater(float((first - second).abs().max()), 0)            # the oscillator pitch moves

    def test_high_band_critics(self):
        from doosha.losses import Discriminators
        critics = Discriminators(high_band=((256, 64, 4000.0),))
        out = critics(torch.randn(2, 8192))
        self.assertEqual(len(out), 9)
        self.assertEqual(critics.networks[-1].low, 43)                     # bins above 4 kHz at FFT 256

    def test_short_stft_windows_see_pulsed_high_frequencies(self):
        # Noise that bursts once per pitch period against steady noise of the same
        # power. Windows shorter than the period tell them apart much better than
        # the default windows, which average over several periods.
        from doosha.losses import SpectralLoss
        torch.manual_seed(0)
        n, period = 24000, 120
        bursts = (torch.arange(n) % period < 24).float()
        pulsed = torch.randn(1, n) * bursts / bursts.square().mean().sqrt()
        steady, other = torch.randn(1, n), torch.randn(1, n)
        lengths = torch.tensor([n])
        ratio = lambda loss: float(loss(pulsed, steady, lengths)[0] / loss(other, steady, lengths)[0])
        long_windows = ratio(SpectralLoss(24000))
        short_windows = ratio(SpectralLoss(24000, resolutions=((64, 16), (128, 32))))
        self.assertGreater(short_windows, 2 * long_windows)

    def test_texture_loss_sees_smoothed_high_frequencies(self):
        # The same high-band level, once with its frame-to-frame changes and once
        # smoothed: the texture term is near zero for the first and large for the second.
        from doosha.losses import SpectralLoss
        torch.manual_seed(0)
        n = 48000
        noise = torch.randn(1, n)
        gate = (torch.rand(1, n // 256 + 1) * 2).repeat_interleave(256, -1)[:, :n]     # level jumps each frame
        rough = torch.fft.irfft(torch.fft.rfft(noise * gate) * (torch.linspace(0, 1, n // 2 + 1) > 0.2), n=n)
        smooth = torch.fft.irfft(torch.fft.rfft(noise * gate.mean()) * (torch.linspace(0, 1, n // 2 + 1) > 0.2), n=n)
        loss, lengths = SpectralLoss(24000), torch.tensor([n])
        self.assertLess(float(loss.texture(rough, rough, lengths)), 1e-6)
        self.assertGreater(float(loss.texture(smooth, rough, lengths)), 0.1)

    def test_phase_time_difference_loss(self):
        # A tone and the same tone with another start phase: no loss (the offset
        # cancels). The tone with a phase that jumps each frame: a large loss.
        from doosha.losses import SpectralLoss
        n, sr = 24000, 24000
        time = torch.arange(n) / sr
        tone = torch.sin(2 * math.pi * 440 * time)[None]
        shifted = torch.sin(2 * math.pi * 440 * time + 1.3)[None]
        jumps = torch.sin(2 * math.pi * 440 * time + 2.0 * (torch.arange(n) // 256 % 2))[None]
        loss, lengths = SpectralLoss(sr), torch.tensor([n])
        self.assertLess(float(loss.phase_time_difference(shifted, tone, lengths)), 0.05)
        self.assertGreater(float(loss.phase_time_difference(jumps, tone, lengths)), 0.5)
        # Exact silence in the output (padding) must not give NaN gradients.
        quiet = torch.cat((torch.randn(1, n // 2), torch.zeros(1, n // 2)), -1).requires_grad_(True)
        loss.phase_time_difference(quiet, tone, lengths).backward()
        self.assertTrue(bool(torch.isfinite(quiet.grad).all()))

    def test_pulse_postfilter_changes_only_the_voiced_high_band(self):
        from doosha.model import pulse_postfilter, pulse_train
        torch.manual_seed(0)
        hop, sr, frames = 256, 24000, 40
        n = hop * frames
        wave = torch.randn(1, n)
        f0 = torch.full((1, frames), 150.0)
        pulses = pulse_train(f0, sr, hop)
        voiced = torch.zeros(1, frames)
        voiced[:, 20:] = 1
        out = pulse_postfilter(wave, pulses, voiced, hop, sr, 0.5)
        torch.testing.assert_close(pulse_postfilter(wave, pulses, voiced, hop, sr, 0.0), wave)
        diff = out - wave
        self.assertLess(float(diff[:, :15 * hop].abs().max()), 1e-6)              # unvoiced part untouched
        spectrum = torch.fft.rfft(diff[0, 22 * hop:38 * hop]).abs()
        hz = torch.fft.rfftfreq(16 * hop, 1 / sr)
        self.assertLess(float(spectrum[hz < 2500].square().sum() / spectrum.square().sum()), 0.02)   # high band only

    def test_bf16_training_step(self):
        # One adversarial step under bf16 autocast (CPU here): finite loss and gradients.
        from doosha.losses import Discriminators
        from doosha.train import WEIGHTS, optimize_step
        torch.manual_seed(0)
        c = flow_config(vocos_phase_prior=True)
        system, critics = TrainingSystem(c), Discriminators()
        batch = collate([sample(c), sample(c, voice=1)], "cpu")
        recipe = dict(weights=WEIGHTS, learning_rate=1e-4, warmup=1, lr_half_life=1e9, teacher_hold=0, teacher_ramp=1,
                      teacher_final=0.0, gan_start=0, crop_samples=2048, crops=1, gan_ratio=1.0, gan_ramp=1,
                      feature_matching=2.0, gan_scale_max=100.0, grad_clip=10.0, bf16=True)
        optimizer = torch.optim.AdamW(system.parameters(), lr=1e-4)
        critic_optimizer = torch.optim.AdamW(critics.parameters(), lr=1e-4)
        metrics = optimize_step(system, critics, optimizer, critic_optimizer, batch, 1, recipe)
        self.assertTrue(math.isfinite(metrics["loss"]) and math.isfinite(metrics["grad_norm"]))

    def test_training_with_texture_weight(self):
        torch.manual_seed(0)
        c = flow_config(vocos_phase_prior=True)
        system = TrainingSystem(c)
        batch = collate([sample(c)], "cpu")
        from doosha.train import WEIGHTS
        loss, terms, _ = system.objective(batch, 1.0, weights={**WEIGHTS, "texture": 20.0, "phase_td": 1.0})
        self.assertIn("texture", terms)
        self.assertIn("phase_td", terms)
        loss.backward()
        self.assertNotIn("texture", system.objective(batch, 1.0)[1])

    def test_vocos_and_flow_export_match_synthesize(self):
        # Temperature 0 makes the flow deterministic, so both paths must agree.
        for c in (dataclasses.replace(flow_config(), flow_layers=0), flow_config(flow_temperature=0.0),
                  flow_config(flow_temperature=0.0, vocos_harmonic=True),
                  flow_config(flow_temperature=0.0, vocos_harmonic=True, vocos_phase_prior=True),
                  flow_config(flow_temperature=0.0, vocos_phase_prior=True, pulse_postfilter=0.3),
                  flow_config(flow_temperature=0.0, vocos_phase_prior=True, voicing_edge=1, pause_edge=3),
                  flow_config(flow_temperature=0.0, vocos_harmonic=True, vocos_phase_prior=True, vocos_fft=512),
                  flow_config(flow_temperature=0.0, vocos_harmonic=True, vocos_phase_prior=True, prior_gate=True, prior_cutoff=3000.0)):
            torch.manual_seed(1)
            model = Doosha(c).eval()
            if c.vocos_harmonic:   # the new layers start at zero; give them weight so the test sees them
                torch.nn.init.normal_(model.vocoder.harmonic_input.weight, std=0.05)
                torch.nn.init.normal_(model.vocoder.harmonic_gain.weight, std=0.05)
            a = sample(c)
            tokens, stress = a["tokens"][None], a["stress"][None]
            reference, lengths, details = model.synthesize(tokens, stress, torch.tensor([tokens.shape[1]]), torch.tensor([1]))
            one = lambda value: torch.tensor([value])
            with torch.no_grad():
                audio, durations = Exportable(model)(tokens, stress, torch.tensor([1]), one(1.0), one(0.0), one(1.0))
            self.assertTrue(torch.equal(durations, details["durations"]))
            self.assertEqual(audio.shape, reference.shape)
            self.assertLess(float((audio - reference).abs().max()), 1e-3 * float(reference.abs().max()) + 1e-6)

    def test_vocos_onnx_matches_synthesize(self):
        try:
            import numpy as np
            import onnxruntime as ort
        except ImportError:
            self.skipTest("onnxruntime is not installed")
        from doosha.export import export
        for c in (flow_config(flow_temperature=0.0, vocos_harmonic=True, vocos_phase_prior=True,
                              output_eq=((200.0, -2.0), (700.0, 3.0), (4000.0, 1.0)), pulse_postfilter=0.3, voicing_edge=1, pause_edge=3),
                  flow_config(flow_temperature=0.0, vocos_harmonic=True, vocos_phase_prior=True, vocos_fft=512),
                  flow_config(flow_temperature=0.0, vocos_harmonic=True, vocos_phase_prior=True, prior_gate=True, prior_cutoff=3000.0)):
            self._onnx_matches(c, ort, np, export)

    def _onnx_matches(self, c, ort, np, export):
        import tempfile
        from pathlib import Path
        torch.manual_seed(1)
        model = Doosha(c).eval()
        torch.nn.init.normal_(model.vocoder.harmonic_input.weight, std=0.05)
        torch.nn.init.normal_(model.vocoder.harmonic_gain.weight, std=0.05)
        with tempfile.TemporaryDirectory() as directory:
            session = ort.InferenceSession(str(export(model, Path(directory) / "model.onnx")), providers=["CPUExecutionProvider"])
            for voice in (0, 1):
                a = sample(c, voice=voice)
                tokens, stress = a["tokens"][None], a["stress"][None]
                reference, _, _ = model.synthesize(tokens, stress, torch.tensor([tokens.shape[1]]), torch.tensor([voice]))
                one = lambda value: np.array([value], dtype=np.float32)
                audio, _ = session.run(None, {"tokens": tokens.numpy(), "stress": stress.numpy(), "voice": np.array([voice]),
                                              "speed": one(1.0), "pitch_shift": one(0.0), "pitch_range": one(1.0)})
                self.assertEqual(audio.shape, tuple(reference.shape))
                # 2e-3: the export makes the pulse phase in float32, the model in float64.
                # The last 16 samples are left out: only the tail of one window covers them,
                # so the overlap-add divides by a weight near zero and float32 rounding grows.
                self.assertLess(float(np.abs(audio - reference.numpy())[..., :-16].max()), 2e-3 * float(reference.abs().max()) + 1e-6)


if __name__ == "__main__":
    unittest.main()
