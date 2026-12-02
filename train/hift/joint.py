"""Joint fine-tune: the acoustic stack of the student and the HiFTNet vocoder learn together from the recording.

Usage (in train/, in the container `rocm`, with DOOSHA_FRONTEND=own and DIZIONE_DATA set as in run-hift.sh):
  python -m hift.joint --student runs/labels/inference.pt --vocoder runs/hift-smallw/last.pt --output runs/joint
  python -m hift.joint --output runs/joint --render eval-joint     (the 60 evaluation clips of hift.evaluate)
A second call with the same --output resumes from last.pt.
--features-gta DIR: read the waves and the pitch of each clip from features-gta (gta.py) instead of the prepared
clips of the annotations. The energy of each frame is measured again from the wave. A machine without the
prepared clips (Colab) can then train from the features-gta dataset alone.

The student runs as in gta.py: recorded durations and token prosody, predicted frame prosody. Its encoder and
prosody stacks stay frozen. The acoustic stack is trained by the vocoder losses (mel L1, GAN, feature matching,
WavLM), so the features can carry the random fine structure of breaths and noise that a regression loss averages
out. The vocoder gets the recorded pitch and voicing, as in hift.train. Each save writes:
  last.pt          the full state (vocoder, discriminators, optimizers, acoustic stack),
  g-STEP.pt        the vocoder in the format of hift.train,
  student-STEP.pt  the student in the format of doosha (load_model, gta.py), with the new acoustic stack.

--noise-head: a small network (NoiseHead) gives 5 band aperiodicity values per frame (hift.aperiodicity) from the
features and random noise. They go into 5 new vocoder input channels, which start at zero, so the output starts
the same as the source model. The vocoder losses train the head, and a moment loss keeps the mean and the spread of
each band near those of the recording in voiced frames. AUDIT 32: the recorded values helped, a prediction of
their mean did not; the head must sample the random part, not average it.
--band-weight W: an L1 loss on the level in dB of the 2-4 kHz and 4-10 kHz bands, summed over the sibilant frames
of the batch, plus a quarter of the mean L1 per frame. Both in the sibilant frames of the
recording (as in ears.py: more than half of the energy at 4-10 kHz, level above the median). The log mel L1 did not
keep s and t at the level of the recording (AUDIT 39). Was: all frames, weighted by band energy. Then the vowels
set the 2-4 kHz level and s/t at 2-4 kHz went from -0.2 to +1.3 dB. Was: the mean L1 per frame only. The frame errors
of about 3 dB hid a steady bias of +1.1 dB.
--quiet-weight W: an L1 loss on the level in dB of 7 bands (0-12 kHz), summed over the quiet frames of the batch
(more than --quiet-db dB below the loudest frame of the window; 40 dB also takes the breaths and pulled them 1.5 dB
too low, 50 dB takes only the silence). In the silent frames of the teacher our noise floor is 7 to
11 dB too high at 3-9 kHz (BigVGAN about 0 dB, the Vocos head the same as HiFT: the cause is in the features).
--edge-weight W: a level loss in dB per frame and band (7 bands) on the frames up to 2 frames away from speech that are
more than 35 dB below the loudest frame. AUDIT 50: 92 % of the floor energy of the models sits in the frame next to speech
(+10 dB). Was: summed power of the frames under 50 dB, one frame from speech. It cut the edge frames to -1.8 dB, the
floor to +0.3..+3.9 dB and the onset to -1.2, but breath level fell to -1.67 and the pause floor to -2.70 (AUDIT 51).
--focus-weight W: an extra mel L1 (W times the main weight) on the frames of the stops (p t k b d g), the
affricates (tʃ dʒ), a nasal (m n ŋ) after a pause, and the pauses (<bos>, <eos>, <sp>, punctuation). patterns.py found the largest gaps to the teacher there,
while BigVGAN rebuilding the teacher is close: stops 1.67 against 1.18 mel distance, tʃ +2.6 dB at 2-4 kHz,
nasals after a pause 4 times the hiss. quality.py: in the silent frames of the teacher, our noise floor is
2-5 dB too high (+5.3 dB at 4.5-6.5 kHz; BigVGAN +1.4-3.0 dB).
--train-frames: train the frame level of the student too (frame position, prosody stack, prosody projection), not
only the acoustic stack. The stop and nasal gaps stay with the Vocos head and with the recorded frame prosody, so
they come from the features before the acoustic stack. An anchor loss (--anchor-weight) keeps the predicted
pitch, voicing and energy near a frozen copy of the student. The token level (encoder, flow, durations) stays frozen.
A new run reads the acoustic stack from the --vocoder checkpoint when it has one (a hift.joint last.pt).
"""
import argparse, json, random, time
from pathlib import Path
import librosa
import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from doosha.data import AnnotatedDataset, collate
from doosha.infer import load_model
from doosha.text import PUNCTUATION, SYMBOL_TO_ID
from gta import prosody_frames
from .models import (Generator, MultiPeriodDiscriminator, MultiResSpecDiscriminator, discriminator_loss,
                     discriminator_TPRLS_loss, feature_loss, generator_loss, generator_TPRLS_loss)
from .aperiodicity import aperiodicity_batch
from .train import BANDS, HOP, SR, LossMel, MultiScaleMelLoss, WavLMLoss, config, frame_source, synthesize

NOISE = 8                                               # random channels of the noise head


class NoiseHead(torch.nn.Module):
    """Features [B, 192, T], voicing [B, T] -> aperiodicity [B, 5, T] in -1 .. 0, 0 in unvoiced frames. A fresh
    normal noise of NOISE channels per frame is an input, so equal features can give other values."""
    def __init__(self, features=192, width=128):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Conv1d(features + NOISE, width, 5, padding=2), torch.nn.LeakyReLU(0.1),
            torch.nn.Conv1d(width, width, 5, padding=2), torch.nn.LeakyReLU(0.1),
            torch.nn.Conv1d(width, BANDS, 3, padding=1))

    def forward(self, x, voiced):
        z = torch.randn(x.shape[0], NOISE, x.shape[2], device=x.device, dtype=x.dtype)
        return -torch.sigmoid(self.net(torch.cat([x, z], 1))) * voiced[:, None]


def moments(ap, target, voiced):
    """L1 between the mean and the standard deviation of each band of ap and target [B, 5, T] in voiced frames."""
    v = voiced[:, None].expand_as(ap) > 0.5
    loss = 0.0
    for b in range(ap.shape[1]):
        p, t = ap[:, b][v[:, b]], target[:, b][v[:, b]]
        if len(t) > 1:
            loss = loss + (p.mean() - t.mean()).abs() + (p.std() - t.std()).abs()
    return loss


BANDS_HIGH = ((2000, 4000), (4000, 10000))


def band_loss(yg, y, n=1024, hop=256):
    """Waves [B, samples] -> the mean L1 of the band levels in dB in the sibilant frames of y (see --band-weight)."""
    window = torch.hann_window(n, device=y.device)
    power = lambda w: torch.stft(w.float(), n, hop, n, window, return_complex=True).abs() ** 2
    pg, pt = power(yg), power(y)
    f = torch.linspace(0, SR / 2, n // 2 + 1, device=y.device)
    total = pt.sum(1)
    level = 10 * torch.log10(total + 1e-7)
    sib = (pt[:, (f >= 4000) & (f < 10000)].sum(1) > 0.5 * total) & (level > level.median())
    if sib.sum() < 3:
        return yg.sum() * 0
    loss = 0.0
    for lo, hi in BANDS_HIGH:
        band = (f >= lo) & (f < hi)
        eg, et = pg[:, band].sum(1), pt[:, band].sum(1)
        bias = 10 * torch.log10(eg[sib].sum() + 1e-7) - 10 * torch.log10(et[sib].sum() + 1e-7)
        frame = (10 * torch.log10(eg + 1e-7) - 10 * torch.log10(et + 1e-7)).abs()[sib].mean()
        loss = loss + bias.abs() + 0.25 * frame
    return loss


QUIET_BANDS = ((0, 500), (500, 1500), (1500, 3000), (3000, 4500), (4500, 6500), (6500, 9000), (9000, 12000))


def quiet_loss(yg, y, depth=40.0, n=1024, hop=256):
    """Waves [B, samples] -> the L1 of the band levels in dB, summed over the quiet frames of y (see --quiet-weight)."""
    window = torch.hann_window(n, device=y.device)
    power = lambda w: torch.stft(w.float(), n, hop, n, window, return_complex=True).abs() ** 2
    pg, pt = power(yg), power(y)
    level = 10 * torch.log10(pt.sum(1) + 1e-10)
    quiet = level < level.max(1, keepdim=True).values - depth
    if quiet.sum() < 3:
        return yg.sum() * 0
    f = torch.linspace(0, SR / 2, n // 2 + 1, device=y.device)
    loss = 0.0
    for lo, hi in QUIET_BANDS:
        band = (f >= lo) & (f < hi)
        eg, et = pg[:, band].sum(1)[quiet].sum(), pt[:, band].sum(1)[quiet].sum()
        loss = loss + (10 * torch.log10(eg + 1e-9) - 10 * torch.log10(et + 1e-9)).abs()
    return loss / len(QUIET_BANDS)


def edge_loss(yg, y, speech=35.0, reach=2, clip=20.0, n=1024, hop=256):
    """Waves [B, samples] -> the mean over the frames next to speech of the L1 of the band levels in dB (see --edge-weight).
    The frames: more than `speech` dB below the loudest frame, at most `reach` frames from a frame above that level.
    Each frame counts by itself (not the summed power), and an error counts at most `clip` dB."""
    window = torch.hann_window(n, device=y.device)
    power = lambda w: torch.stft(w.float(), n, hop, n, window, return_complex=True).abs() ** 2
    pg, pt = power(yg), power(y)
    level = 10 * torch.log10(pt.sum(1) + 1e-10)
    top = level.max(1, keepdim=True).values
    loud = (level > top - speech).float()
    near = F.max_pool1d(loud[:, None], 2 * reach + 1, 1, reach)[:, 0] > 0
    edge = (level <= top - speech) & near
    if edge.sum() < 3:
        return yg.sum() * 0
    f = torch.linspace(0, SR / 2, n // 2 + 1, device=y.device)
    loss = 0.0
    for lo, hi in QUIET_BANDS:
        band = (f >= lo) & (f < hi)
        d = 10 * torch.log10(pg[:, band].sum(1) + 1e-9) - 10 * torch.log10(pt[:, band].sum(1) + 1e-9)
        loss = loss + d[edge].abs().clamp(max=clip).mean()
    return loss / len(QUIET_BANDS)


def widen_input(state, features):
    """A generator state with more input channels in conv_pre: the new columns are zero (weight norm keeps the norm)."""
    v = state["conv_pre.weight_v"]
    if v.shape[1] < features:
        state = {**state, "conv_pre.weight_v": F.pad(v, (0, 0, 0, features - v.shape[1]))}
    return state


class GtaClips(AnnotatedDataset):
    """The rows of the annotations, with the wave and pitch of features-gta (cut and softened as in training).
    Only the frame count of the mel is used, so the mel is zeros."""
    def __init__(self, manifest, config, gta):
        super().__init__(manifest, config, cache=False, voiced_vowels=True)
        self.gta = gta / Path(manifest).stem

    def __getitem__(self, index):
        row, c = self.rows[index], self.config
        d = torch.load(self.gta / Path(row["path"]).name, map_location="cpu", weights_only=True)
        wave = d["wave"].float()
        frames = len(d["prosody"])
        pad = c.n_fft // 2
        rms = F.pad(wave, (pad, pad)).unfold(0, c.n_fft, c.hop)[:frames].pow(2).mean(-1).sqrt()
        energy = (torch.log(rms.clamp(min=1e-5)) - c.energy_mean) / c.energy_scale
        durations = list(row["durations"])
        durations[0] -= self._lead_in_cut(row)
        assert sum(durations) == frames, row["id"]
        return {"tokens": torch.tensor(row["tokens"], dtype=torch.long), "stress": torch.tensor(row["stress"], dtype=torch.long),
                "durations": torch.tensor(durations, dtype=torch.long), "speaker": c.speakers.index(row["speaker"]),
                "wave": wave, "mel": torch.zeros(frames, c.n_mels),
                "prosody": torch.stack((d["prosody"][:, 0].float(), d["prosody"][:, 1].float(), energy), dim=-1),
                "pitch_trusted": torch.ones(frames, dtype=torch.bool)}


def clips(annotations, split, config, gta=None):
    if gta:
        return GtaClips(annotations / f"{split}.jsonl", config, gta)
    return AnnotatedDataset(annotations / f"{split}.jsonl", config, cache=False, voiced_vowels=True)


FOCUS_TABLE = torch.zeros(len(SYMBOL_TO_ID), dtype=torch.bool)
FOCUS_TABLE[[SYMBOL_TO_ID[x] for x in ("p", "t", "k", "b", "d", "ɡ", "tʃ", "dʒ")]] = True
NASAL_TABLE = torch.zeros(len(SYMBOL_TO_ID), dtype=torch.bool)
NASAL_TABLE[[SYMBOL_TO_ID[x] for x in ("m", "n", "ŋ")]] = True
BREAK_TABLE = torch.zeros(len(SYMBOL_TO_ID), dtype=torch.bool)
BREAK_TABLE[[SYMBOL_TO_ID[x] for x in ("<bos>", "<sp>", *PUNCTUATION)]] = True


def focus_frames(b):
    """[B, T] bool: the frames of the --focus-weight phonemes (stops, affricates, a nasal after a pause, pauses)."""
    tokens, durations = b["tokens"].cpu(), b["durations"].cpu().clamp(min=0)
    after_break = torch.zeros_like(tokens, dtype=torch.bool)
    after_break[:, 1:] = BREAK_TABLE[tokens[:, :-1]]
    focus = FOCUS_TABLE[tokens] | (NASAL_TABLE[tokens] & after_break) | BREAK_TABLE[tokens] | (tokens == SYMBOL_TO_ID["<eos>"])
    frames = b["prosody"].shape[1]
    out = torch.zeros(len(tokens), frames, dtype=torch.bool)
    for k in range(len(tokens)):
        f = torch.repeat_interleave(focus[k], durations[k])[:frames]
        out[k, :len(f)] = f
    return out.to(b["prosody"].device)


FRAME_PARTS = ("frame_position.", "frame_voices.", "prosody_stack.", "prosody_projection.", "acoustic_stack.")
ENCODER_PARTS = ("tokens.", "stress.", "encoder.", "token_prosody_projection.")
ALL_STUDENT_PARTS = FRAME_PARTS + ENCODER_PARTS


def student_features(m, b, oracle=False, frames=False):
    """[B, T, 192] acoustic features with the gradient into the acoustic stack only (frames: also into the frame
    level, and the prediction is returned too). oracle: the decoder gets the recorded pitch, voicing and energy of
    each frame instead of the predicted ones (an isolation test)."""
    with torch.set_grad_enabled(frames and torch.is_grad_enabled()):
        prosody_hidden, prediction, lengths, frame_mask = prosody_frames(m, b)
    if frames:
        return m.decode(prosody_hidden, m.hard_prosody(prediction.detach()), frame_mask), lengths, prediction, frame_mask
    if oracle:
        r = b["prosody"][:, :prediction.shape[1]].to(prediction.dtype)
        condition = torch.stack((r[..., 0].clamp(-2.0, 1.5), (r[..., 1] > 0.5).to(r.dtype), r[..., 2].clamp(-4.5, 3.0)), -1)
    else:
        condition = m.hard_prosody(prediction)
    return m.decode(prosody_hidden, condition, frame_mask), lengths


def crops(acoustic, b, lengths, frames, pred_voicing=None, pred_voicing_prob=0.0, pred_f0=None, pred_f0_prob=0.0):
    """Random windows of `frames` frames: features [B, 192, F], f0 and voicing [B, F], wave [B, F * HOP]."""
    short = frames - acoustic.shape[1]
    if short > 0:                                       # every clip of the batch is shorter than one window
        acoustic = F.pad(acoustic, (0, 0, 0, short))
        b = {**b, "prosody": F.pad(b["prosody"], (0, 0, 0, short)), "wave": F.pad(b["wave"], (0, short * HOP)),
             **({"focus": F.pad(b["focus"], (0, short))} if "focus" in b else {})}
        if pred_voicing is not None:
            pred_voicing = F.pad(pred_voicing, (0, short))
        if pred_f0 is not None:
            pred_f0 = F.pad(pred_f0, (0, short), value=200.0)
    x, f0, voiced, y, focus = [], [], [], [], []
    for k in range(len(lengths)):
        n = int(lengths[k])
        s = random.randint(0, max(0, n - frames))
        f, v = frame_source(b["prosody"][k, s:s + frames])
        if pred_voicing is not None and pred_voicing_prob > 0 and random.random() < pred_voicing_prob:
            v = pred_voicing[k, s:s + frames]
        if pred_f0 is not None and pred_f0_prob > 0 and random.random() < pred_f0_prob:
            f = pred_f0[k, s:s + frames]
        x.append(acoustic[k, s:s + frames]); f0.append(f); voiced.append(v)
        y.append(b["wave"][k, s * HOP:(s + frames) * HOP])
        if "focus" in b:
            focus.append(b["focus"][k, s:s + frames])
    out = torch.stack(x).transpose(1, 2), torch.stack(f0), torch.stack(voiced), torch.stack(y)
    return (*out, torch.stack(focus)) if focus else out


def save_student(base, m, path):
    state = torch.load(base, map_location="cpu", weights_only=True)
    state["model"] = {k: v.detach().cpu() for k, v in m.state_dict().items()}
    torch.save(state, path)


def render(a, dev):
    """The 60 evaluation clips (the order of hift.evaluate) through the trained student and vocoder."""
    c = torch.load(a.output / "last.pt", map_location=dev, weights_only=False)
    m = load_model(c["student"], dev)
    m.acoustic_stack.load_state_dict(c["acoustic"])
    if "frames_state" in c:
        m.load_state_dict(c["frames_state"], strict=False)
    noise = None
    if "noise" in c:
        noise = NoiseHead().to(dev).eval()
        noise.load_state_dict(c["noise"])
        torch.manual_seed(0)                            # the same noise for each render
    g = Generator(config(c["channels"], c["resblock"], 192 + (BANDS if noise else 0))).to(dev).eval()
    g.load_state_dict(c["g"])
    a.render.mkdir(parents=True, exist_ok=True)
    name = f"{a.output.name}-{c['step']}" + ("-oracle" if a.oracle_prosody else "")
    lmel, errors, i = LossMel().to(dev), [], 0
    with torch.no_grad():
        for split in ("validation", "test"):
            data = clips(Path(c["annotations"]), split, m.config, a.features_gta)
            index = {r["id"]: k for k, r in enumerate(data.rows)}
            for line in open(f"features-gta/{split}.jsonl"):
                item = data[index[json.loads(line)["id"]]]
                b = collate([item], dev)
                acoustic, lengths = student_features(m, b, a.oracle_prosody)
                n = int(lengths[0])
                f0, voiced = frame_source(b["prosody"][0, :n])
                x = acoustic[:, :n].transpose(1, 2)
                if noise is not None:
                    x = torch.cat([x, noise(x, voiced[None])], 1)
                y = synthesize(g, x, f0[None], voiced[None])[0]
                t = b["wave"][0, :n * HOP]
                k = min(len(y), len(t))
                errors.append(F.l1_loss(lmel(y[None, :k]), lmel(t[None, :k])).item())
                sf.write(a.render / f"{i}-{name}.wav", y.clamp(-1, 1).cpu().numpy(), SR)
                i += 1
    print(f"{name} mel error {np.mean(errors):.4f} ({i} clips)")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--student", type=Path, help="doosha checkpoint (inference.pt)")
    p.add_argument("--vocoder", type=Path, help="hift.train last.pt: generator and discriminators to start from")
    p.add_argument("--annotations", type=Path, default=Path("annotations-v2"))
    p.add_argument("--features-gta", type=Path, help="Read waves and pitch from this features-gta directory")
    p.add_argument("--oracle-prosody", action="store_true", help="--render with the recorded frame prosody (isolation test)")
    p.add_argument("--render", type=Path, help="Render the 60 evaluation clips from last.pt into this directory, then stop")
    p.add_argument("--batch", type=int, default=16, help="clips per step, one random window each")
    p.add_argument("--frames", type=int, default=96)
    p.add_argument("--learning-rate", type=float, default=2e-5, help="vocoder and discriminators")
    p.add_argument("--student-learning-rate", type=float, default=1e-5)
    p.add_argument("--lr-half-life", type=float, default=40000, help="steps")
    p.add_argument("--wavlm-weight", type=float, default=10.0)
    p.add_argument("--steps", type=int, default=200000)
    p.add_argument("--max-seconds", type=float, default=5 * 3600)
    p.add_argument("--save-every", type=int, default=2000)
    p.add_argument("--noise-head", action="store_true", help="Add a NoiseHead (a new run; a resumed run keeps its setting)")
    p.add_argument("--noise-learning-rate", type=float, default=1e-4)
    p.add_argument("--noise-weight", type=float, default=20.0, help="weight of the moment loss of the noise head")
    p.add_argument("--band-weight", type=float, default=0.0, help="weight of the high band level loss (0: off)")
    p.add_argument("--focus-weight", type=float, default=0.0, help="extra mel weight on the focus phonemes (0: off)")
    p.add_argument("--quiet-db", type=float, default=50.0, help="quiet frames: this far below the loudest frame")
    p.add_argument("--edge-weight", type=float, default=0.0, help="weight of the level loss on the quiet frames next to speech (0: off)")
    p.add_argument("--quiet-weight", type=float, default=0.0, help="weight of the quiet frame level loss (0: off)")
    p.add_argument("--train-frames", action="store_true", help="train the frame level of the student too")
    p.add_argument("--train-encoder", action="store_true", help="train the token encoder too (with anchor to keep durations/flow calibrated)")
    p.add_argument("--encoder-lr", type=float, default=5e-6, help="learning rate for token encoder when --train-encoder is set")
    p.add_argument("--anchor-weight", type=float, default=10.0, help="--train-frames: weight of the prosody anchor")
    p.add_argument("--multi-scale-mel", action="store_true", help="use 5-scale log-mel L1 loss (128..2048) instead of single 1024-fft mel")
    p.add_argument("--pred-voicing-prob", type=float, default=0.0, help="probability per clip of driving HiFT with predicted soft voicing")
    p.add_argument("--pred-f0-prob", type=float, default=0.0, help="probability per clip of driving HiFT with student-predicted F0")
    p.add_argument("--reset-step", action="store_true", help="reset step counter to 0 when starting from a checkpoint")
    a = p.parse_args()
    if a.train_encoder:
        a.train_frames = True
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.benchmark = True
    if a.render:
        return render(a, dev)
    a.output.mkdir(parents=True, exist_ok=True)
    last = a.output / "last.pt"
    c = torch.load(last if last.exists() else a.vocoder, map_location=dev, weights_only=False)
    # A new run: --student wins (the source checkpoint can name another student); a resumed run keeps its own.
    student = Path(c["student"]) if last.exists() or not a.student else a.student
    use_noise = "noise" in c if last.exists() else a.noise_head
    m = load_model(student, dev)
    for q in m.parameters():
        q.requires_grad_(False)
    frame_params = [q for k, q in m.named_parameters() if k.startswith(FRAME_PARTS if a.train_frames else ("acoustic_stack.",))]
    enc_params = [q for k, q in m.named_parameters() if k.startswith(ENCODER_PARTS)] if a.train_encoder else []
    for q in frame_params + enc_params:
        q.requires_grad_(True)
    m.eval()                                            # no dropout: the features stay as at synthesis
    anchor = None
    if a.train_frames:
        import copy
        anchor = copy.deepcopy(m).requires_grad_(False)     # the prosody before this run, for the anchor loss
    g = Generator(config(c["channels"], c["resblock"], 192 + (BANDS if use_noise else 0))).to(dev)
    noise = NoiseHead().to(dev) if use_noise else None
    on = torch.optim.AdamW(noise.parameters(), a.noise_learning_rate, betas=(0.8, 0.99)) if noise else None
    mpd, mrd = MultiPeriodDiscriminator().to(dev), MultiResSpecDiscriminator().to(dev)
    lmel = MultiScaleMelLoss().to(dev) if a.multi_scale_mel else LossMel().to(dev)
    wavlm = WavLMLoss().to(dev) if a.wavlm_weight else None
    og = torch.optim.AdamW(g.parameters(), a.learning_rate, betas=(0.8, 0.99))
    od = torch.optim.AdamW([*mpd.parameters(), *mrd.parameters()], a.learning_rate, betas=(0.8, 0.99))
    student_groups = [{"params": frame_params, "lr": a.student_learning_rate, "base_lr": a.student_learning_rate}]
    if enc_params:
        student_groups.append({"params": enc_params, "lr": a.encoder_lr, "base_lr": a.encoder_lr})
    os_ = torch.optim.AdamW(student_groups, betas=(0.8, 0.99))
    g.load_state_dict(widen_input(c["g"], 192 + (BANDS if use_noise else 0)))
    mpd.load_state_dict(c["mpd"]); mrd.load_state_dict(c["mrd"])
    if "acoustic" in c:
        m.acoustic_stack.load_state_dict(c["acoustic"])
    if "frames_state" in c:
        m.load_state_dict(c["frames_state"], strict=False)
    if anchor is not None:
        anchor.load_state_dict(m.state_dict())
        if "anchor" in c:                               # a resumed run keeps the prosody of its first step
            anchor.load_state_dict(c["anchor"], strict=False)
    step = 0
    if last.exists():
        if "og" in c:
            og.load_state_dict(c["og"])
        if "od" in c:
            od.load_state_dict(c["od"])
        if "os" in c and ("frames_state" in c) == a.train_frames and len(c["os"]["param_groups"]) == len(os_.param_groups):
            os_.load_state_dict(c["os"])
            for grp, base in zip(os_.param_groups, [a.student_learning_rate, a.encoder_lr]):
                grp["base_lr"] = base
        if noise and "noise" in c:
            noise.load_state_dict(c["noise"])
        if noise and "on" in c:
            on.load_state_dict(c["on"])
        step = 0 if a.reset_step else c.get("step", 0)
        print("resumed at step", step, flush=True)
    channels, resblock = c["channels"], c["resblock"]
    del c
    json.dump({k: str(v) for k, v in vars(a).items()}, open(a.output / "recipe.json", "w"), indent=1)

    data = clips(a.annotations, "train", m.config, a.features_gta)
    # Length-bucketed sampling cuts transformer padding waste ~2x on full-utterance student passes.
    order = sorted(range(len(data)), key=lambda i: data.lengths[i])
    bucket = min(len(order), a.batch * 8)
    def sample_indices():
        s = random.randint(0, max(0, len(order) - bucket))
        return random.sample(order[s:s + bucket], a.batch)
    from concurrent.futures import ThreadPoolExecutor
    pool = ThreadPoolExecutor(4)
    load = lambda: list(pool.map(data.__getitem__, sample_indices()))
    prefetch_pool = ThreadPoolExecutor(1)
    pending = prefetch_pool.submit(load)
    use_bf16 = dev.type == "cuda" and torch.cuda.is_bf16_supported()
    start, t0 = time.time(), time.time()
    while True:
        lr = 0.5 ** (step / a.lr_half_life)
        for o, base in ((og, a.learning_rate), (od, a.learning_rate), (on, a.noise_learning_rate)):
            for q in (o.param_groups if o else ()):
                q["lr"] = base * lr
        for q in os_.param_groups:
            q["lr"] = q["base_lr"] * lr
        items, pending = pending.result(), prefetch_pool.submit(load)
        b = collate(items, dev)
        pred_v, pred_f0 = None, None
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            if a.train_frames:
                acoustic, lengths, prediction, frame_mask = student_features(m, b, frames=True)
                if a.pred_voicing_prob > 0:
                    pred_v = torch.sigmoid(prediction[..., 1].detach().float()) * frame_mask
                if a.pred_f0_prob > 0:
                    pred_f0 = m.frequency(prediction[..., 0].detach().float())
                with torch.no_grad():
                    _, reference, _, _ = prosody_frames(anchor, b)
                la = ((prediction.float() - reference.float()).abs() * frame_mask[..., None]).sum() / (frame_mask.sum() * 3)
                if a.train_encoder:
                    enc_h, enc_m = m.encode(b["tokens"], b["stress"], b["token_lengths"], b["speakers"])
                    with torch.no_grad():
                        ref_h, _ = anchor.encode(b["tokens"], b["stress"], b["token_lengths"], b["speakers"])
                    la = la + 0.2 * ((enc_h.float() - ref_h.float()).abs() * enc_m[..., None]).sum() / (enc_m.sum() * enc_h.shape[-1])
            else:
                acoustic, lengths = student_features(m, b)
        acoustic = acoustic.float()
        if a.focus_weight:
            x, f0, voiced, y, focus = crops(acoustic, {**b, "focus": focus_frames(b)}, lengths, a.frames, pred_v, a.pred_voicing_prob, pred_f0, a.pred_f0_prob)
        else:
            x, f0, voiced, y = crops(acoustic, b, lengths, a.frames, pred_v, a.pred_voicing_prob, pred_f0, a.pred_f0_prob)
        if noise is not None:
            ap = noise(x, voiced)
            with torch.no_grad():
                target = aperiodicity_batch(y.float(), f0, voiced)
            x = torch.cat([x, ap], 1)
        yg = synthesize(g, x, f0, voiced)
        y1, yg1 = y[:, None], yg[:, None]

        od.zero_grad()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            r, f, _, _ = mpd(y1, yg1.detach())
            ld = discriminator_loss(r, f)[0] + discriminator_TPRLS_loss(r, f)
            r, f, _, _ = mrd(y1, yg1.detach())
            ld = ld + discriminator_loss(r, f)[0] + discriminator_TPRLS_loss(r, f)
        ld.backward()
        od.step()

        og.zero_grad(); os_.zero_grad()
        if a.multi_scale_mel:
            lm = lmel(yg, y)
            lg = 45 * lm
            if a.focus_weight:
                mg, mt = lmel.mels[3](yg), lmel.mels[3](y)
                mask = F.pad(focus, (0, max(0, mg.shape[2] - focus.shape[1])))[:, :mg.shape[2]]
                per_frame = (mg - mt).abs().mean(1)
                lf = per_frame[mask].mean() if mask.any() else per_frame.sum() * 0
                lg = lg + 45 * a.focus_weight * lf
        else:
            mg, mt = lmel(yg), lmel(y)
            lm = F.l1_loss(mg, mt)
            lg = 45 * lm
            if a.focus_weight:
                mask = F.pad(focus, (0, max(0, mg.shape[2] - focus.shape[1])))[:, :mg.shape[2]]   # the STFT has one more frame
                per_frame = (mg - mt).abs().mean(1)
                lf = per_frame[mask].mean() if mask.any() else per_frame.sum() * 0
                lg = lg + 45 * a.focus_weight * lf
        if a.train_frames:
            lg = lg + a.anchor_weight * la
        if noise is not None:
            on.zero_grad()
            ln = moments(ap, target, voiced)
            lg = lg + a.noise_weight * ln
        if a.quiet_weight:
            lq = quiet_loss(yg, y, a.quiet_db)
            lg = lg + a.quiet_weight * lq
        if a.edge_weight:
            le = edge_loss(yg, y)
            lg = lg + a.edge_weight * le
        if a.band_weight:
            lb = band_loss(yg, y)
            lg = lg + a.band_weight * lb
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            if wavlm is not None:
                lw = wavlm(yg, y)
                lg = lg + a.wavlm_weight * lw
            for d in (mpd, mrd):
                r, f, fr, fg = d(y1, yg1)
                lg = lg + feature_loss(fr, fg) + generator_loss(f)[0] + generator_TPRLS_loss(r, f)
        lg.backward()
        og.step(); os_.step()
        if on:
            on.step()
        step += 1

        if step % 100 == 0:
            print(f"step {step} mel {lm.item():.4f} gen {lg.item():.2f} disc {ld.item():.3f} "
                  + (f"wavlm {lw.item():.4f} " if wavlm is not None else "")
                  + (f"band {lb.item():.3f} " if a.band_weight else "")
                  + (f"quiet {lq.item():.3f} " if a.quiet_weight else "")
                  + (f"edge {le.item():.3f} " if a.edge_weight else "")
                  + (f"focus {lf.item():.3f} " if a.focus_weight else "")
                  + (f"anchor {la.item():.4f} " if a.train_frames else "")
                  + (f"noise {float(ln):.4f} ap {ap.mean().item():.3f}/{target.mean().item():.3f} " if noise is not None else "")
                  + f"lr {a.learning_rate * lr:.2e} {(time.time() - t0) / 100:.3f} s/step", flush=True)
            t0 = time.time()
        done = step >= a.steps or time.time() - start > a.max_seconds
        if step % a.save_every == 0 or done:
            save_parts = ALL_STUDENT_PARTS if a.train_encoder else FRAME_PARTS
            torch.save({"g": g.state_dict(), "mpd": mpd.state_dict(), "mrd": mrd.state_dict(), "og": og.state_dict(),
                        "od": od.state_dict(), "os": os_.state_dict(), "acoustic": m.acoustic_stack.state_dict(),
                        "step": step, "channels": channels, "resblock": resblock, "student": str(student),
                        "annotations": str(a.annotations),
                        **({"noise": noise.state_dict(), "on": on.state_dict()} if noise else {}),
                        **({"frames_state": {k: v for k, v in m.state_dict().items() if k.startswith(save_parts)},
                            "anchor": {k: v for k, v in anchor.state_dict().items() if k.startswith(save_parts)}}
                           if a.train_frames else {})}, a.output / "last.tmp")
            (a.output / "last.tmp").replace(last)
            torch.save({"g": g.state_dict(), "step": step, "channels": channels, "resblock": resblock, "input": "hidden",
                        **({"noise": noise.state_dict()} if noise else {})}, a.output / f"g-{step}.pt")
            save_student(student, m, a.output / f"student-{step}.pt")
            print(f"save {step}", flush=True)
        if done:
            print("DONE", step, flush=True)
            return


if __name__ == "__main__":
    main()
