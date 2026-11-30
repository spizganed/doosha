"""Training data: acoustic feature files joined with the annotation layer.

Tokens, stress and durations come ONLY from an annotation manifest written by
``doosha.annotate``. The ``tokens`` tensor inside a feature file is a stale
byte encoding from the old front end and is never read here.
"""

import hashlib
import math
import json
from pathlib import Path
import torch
import torch.nn.functional as F

from .model import forced_voicing
from .text import BOS, EOS, PHONE_IDS, PUNCTUATION, SYMBOL_TO_ID, VOICELESS, VOWELS, frontend_fingerprint

VOWEL_IDS = frozenset(SYMBOL_TO_ID[v] for v in VOWELS)
VOWEL_TABLE = torch.zeros(len(SYMBOL_TO_ID), dtype=torch.bool)
VOWEL_TABLE[sorted(VOWEL_IDS)] = True
VOICELESS_TABLE = torch.zeros(len(SYMBOL_TO_ID), dtype=torch.bool)
VOICELESS_TABLE[[SYMBOL_TO_ID[v] for v in VOICELESS]] = True


def continuous_pitch(pitch, voiced, default=0.0, window=5, tolerance=0.45, tail_gap=8, tail_frames=10, tail_slope=4, max_slope=0.03):
    """Clean a pitch track and make it continuous.

    ``pitch`` is log(F0/reference) on voiced frames. Values further than
    ``tolerance`` (about 0.65 octave) from the local median are tracker errors
    (octave jumps); they stay voiced but their value is not trusted. Untrusted
    and unvoiced frames are filled by linear interpolation so the oscillator and
    the pitch predictor see one smooth curve. In a gap longer than ``tail_gap``
    frames, the first ``tail_frames`` frames continue the slope of the last
    ``tail_slope`` trusted frames (at most ``max_slope`` per frame, about 0.5
    semitone); then a line joins the next trusted frame. Returns ``(curve, trusted)``.
    """
    voiced = voiced > 0.5
    trusted = voiced.clone()
    if int(voiced.sum()) >= 3:
        values = pitch[voiced]
        padded = torch.nn.functional.pad(values[None, None], (window // 2, window // 2), mode="replicate")[0, 0]
        median = padded.unfold(0, window, 1).median(dim=1).values
        trusted[voiced.nonzero().squeeze(1)[(values - median).abs() > tolerance]] = False
    index = trusted.nonzero().squeeze(1)
    if index.numel() == 0:
        return torch.full_like(pitch, default), trusted.float()
    position = torch.arange(pitch.numel())
    right = torch.searchsorted(index, position).clamp(max=index.numel() - 1)
    left = (torch.searchsorted(index, position, right=True) - 1).clamp(min=0)
    a, b = index[left], index[right]
    span = (b - a).clamp(min=1).float()
    weight = ((position - a).float() / span).clamp(0, 1)
    curve = pitch[a] * (1 - weight) + pitch[b] * weight
    # A long gap (a pause, or the creaky end of a word that the tracker lost) is not
    # one line to the next voiced frame: its first frames continue the slope of the
    # voiced frames before it, so a falling word end keeps falling. Was: a line to
    # the next phrase, and the model learned flat, buzzy word ends.
    gap = (b - a > tail_gap) & (position > a) & (position < b)
    if bool(gap.any()):
        before = index[(left - tail_slope).clamp(min=0)]
        slope = ((pitch[a] - pitch[before]) / (a - before).clamp(min=1).float()).clamp(-max_slope, max_slope)
        steps = (position - a).clamp(max=tail_frames).float()
        tail = pitch[a] + slope * steps
        end = pitch[a] + slope * (b - a).clamp(max=tail_frames).float()      # where the tail stops
        rest = ((position - a - tail_frames).float() / (b - a - tail_frames).clamp(min=1).float()).clamp(0, 1)
        joined = torch.where(position - a <= tail_frames, tail, end * (1 - rest) + pitch[b] * rest)
        curve = torch.where(gap, joined, curve)
    return curve, trusted.float()


PAUSE_IDS = frozenset({SYMBOL_TO_ID[BOS], SYMBOL_TO_ID[EOS]} | {SYMBOL_TO_ID[p] for p in PUNCTUATION})


def soften_pauses(stored, tokens, durations, depth, hop):
    """The frames of pause tokens (breaths at punctuation, the lead-in and the tail) turned
    down by ``depth`` dB, faded over about 3 frames: the wave sample by sample, the log-mel
    (natural log of power) and the log RMS energy frame by frame, so all three agree."""
    owner = torch.repeat_interleave(torch.arange(len(durations)), torch.tensor(durations))
    pause = torch.tensor([tokens[i] in PAUSE_IDS for i in owner.tolist()], dtype=torch.float32)
    kernel = torch.hann_window(9, periodic=False)[1:-1]
    pause = F.conv1d(F.pad(pause[None, None], (3, 3), mode="replicate"), (kernel / kernel.sum())[None, None])[0, 0]
    log_gain = -depth / 20 * math.log(10) * pause                      # natural log of the amplitude gain
    samples = F.interpolate(log_gain[None, None], size=len(stored["wave"]), mode="linear", align_corners=False)[0, 0]
    prosody = stored["prosody"].clone()
    prosody[:, 2] = prosody[:, 2] + log_gain
    mel = torch.maximum(stored["mel"] + 2 * log_gain[:, None], torch.tensor(math.log(1e-5)))
    return {"mel": mel, "prosody": prosody, "wave": stored["wave"] * torch.exp(samples)}


PAUSE_TABLE = torch.zeros(len(SYMBOL_TO_ID), dtype=torch.bool)
PAUSE_TABLE[sorted(PAUSE_IDS)] = True


class AnnotatedDataset:
    def __init__(self, manifest, config, acoustic_root=None, cache=True, voiced_vowels=False):
        self.manifest = Path(manifest)
        metadata_path = self.manifest.parent / "annotations.json"
        if not metadata_path.exists():
            raise ValueError("not an annotation manifest (legacy byte-token manifests are stale): run doosha.annotate")
        metadata = json.loads(metadata_path.read_text())
        if not metadata.get("complete"):
            raise ValueError("annotation run is incomplete; finish it with --resume before training")
        self.annotation = metadata["fingerprint"]
        self.root = Path(acoustic_root or metadata["acoustic_root"])
        self.fingerprint = hashlib.sha256(self.manifest.read_bytes()).hexdigest()
        # Physical LF-delimited records: Unicode separators inside text are data.
        self.rows = [json.loads(line) for line in self.manifest.read_text(encoding="utf-8").split("\n") if line.strip()]
        self.config = config
        if not self.rows:
            raise ValueError("empty dataset")
        frontend = frontend_fingerprint()
        for row in self.rows:
            if "durations" not in row or row.get("frontend") != frontend:
                raise ValueError("tokens were produced by a different front end; re-run annotation")
            if row.get("acoustic") != config.acoustic_fingerprint:
                raise ValueError("acoustic feature settings differ from this configuration")
            if row.get("annotation") != self.annotation:
                raise ValueError("manifest rows come from a different annotation run")
            if len(row["tokens"]) != len(row["durations"]) or len(row["tokens"]) != len(row["stress"]):
                raise ValueError(f"token/duration length mismatch: {row['id']}")
            if sum(row["durations"]) != row["frames"] or min(row["durations"]) < 0:
                raise ValueError(f"durations do not cover the frames exactly: {row['id']}")
            if any(d < 1 for t, d in zip(row["tokens"], row["durations"]) if t in PHONE_IDS):
                raise ValueError(f"phoneme without frames: {row['id']}")
            if not 0 < len(row["tokens"]) <= config.max_tokens or not 0 < row["frames"] <= config.max_frames:
                raise ValueError(f"utterance exceeds model limits: {row['id']}")
            if max(row["tokens"]) >= config.vocab_size or min(row["tokens"]) < 1 or row["speaker"] not in config.speakers:
                raise ValueError(f"invalid token or speaker: {row['id']}")
        ids = [r["id"] for r in self.rows]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate IDs in manifest")
        self.lengths = [r["frames"] - self._lead_in_cut(r) for r in self.rows]
        self._cache = {} if cache else None
        self.voiced_vowels = voiced_vowels

    def _lead_in_cut(self, row):
        """Frames to drop at the start: the lead-in beyond ``lead_in_frames``."""
        cap = self.config.lead_in_frames
        return max(0, row["durations"][0] - cap) if cap and row["tokens"][0] == SYMBOL_TO_ID[BOS] else 0

    def __len__(self):
        return len(self.rows)

    def preload(self, indices=None, workers=8):
        """Read feature files into memory up front (about 10 ms each otherwise
        lands on the first training steps). Needs ``cache=True``."""
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(workers) as pool:
            list(pool.map(self.__getitem__, range(len(self)) if indices is None else indices))

    def __getitem__(self, index):
        if self._cache is not None and index in self._cache:
            return self._cache[index]
        row, c = self.rows[index], self.config
        path = (self.root / row["path"]).resolve()
        if not path.is_relative_to(self.root.resolve()):
            raise ValueError("feature file escapes the acoustic root")
        stored = torch.load(path, map_location="cpu", weights_only=True)
        t = row["frames"]
        if stored["mel"].shape != (t, c.n_mels) or stored["prosody"].shape != (t, 3) or stored["wave"].shape != (t * c.hop,):
            raise ValueError(f"feature dimensions differ from the manifest: {path.name}")
        if any(not torch.isfinite(stored[k]).all() for k in ("mel", "prosody", "wave")):
            raise ValueError("non-finite features")
        durations = list(row["durations"])
        cut = self._lead_in_cut(row)
        if cut:
            stored = {"mel": stored["mel"][cut:], "prosody": stored["prosody"][cut:], "wave": stored["wave"][cut * c.hop:]}
            durations[0] -= cut
        if c.breath_db:
            stored = soften_pauses(stored, row["tokens"], durations, c.breath_db, c.hop)
        pitch, trusted = continuous_pitch(stored["prosody"][:, 0], stored["prosody"][:, 1])
        voiced = stored["prosody"][:, 1]
        tokens = torch.tensor(row["tokens"], dtype=torch.long)
        lengths = torch.tensor(durations, dtype=torch.long)
        if self.voiced_vowels:
            # The pitch tracker misses low, creaky vowels (12% of M2's vowel frames),
            # and a model trained on those labels drops whole vowels. A vowel is voiced
            # by definition: mark its frames voiced (not the breathy edges next to a
            # voiceless consonant, see Config.voicing_edge). Their pitch stays interpolated
            # and untrusted, so the pitch loss still ignores what the tracker did not measure.
            owner = torch.repeat_interleave(torch.arange(len(durations)), lengths)
            ends = lengths.cumsum(0)
            owned = lengths[owner]
            offset = torch.arange(len(owner)) - (ends[owner] - owned)
            vowel = forced_voicing(tokens[None], owner[None], offset[None], owned[None], VOWEL_TABLE, VOICELESS_TABLE, c.voicing_edge,
                                   PAUSE_TABLE, c.pause_edge)[0]
            voiced = torch.maximum(voiced, vowel.to(voiced.dtype))
        item = {
            "tokens": tokens, "stress": torch.tensor(row["stress"], dtype=torch.long),
            "durations": lengths, "speaker": c.speakers.index(row["speaker"]),
            "wave": stored["wave"], "mel": stored["mel"],
            # Continuous log pitch, voiced flag, normalized log energy.
            "prosody": torch.stack((pitch, voiced, (stored["prosody"][:, 2] - c.energy_mean) / c.energy_scale), dim=-1),
            "pitch_trusted": trusted,
        }
        if self._cache is not None:
            self._cache[index] = item
        return item


# Collate rounds the padded sizes up to these steps. On ROCm, each new tensor shape
# makes all later kernel launches slower (4.4 to 0.9 steps per second in 9000 steps).
# Few distinct shapes keep the training at full speed.
TOKEN_STEP, FRAME_STEP = 16, 64


def _pad(tensors, step):
    size = -(-max(len(x) for x in tensors) // step) * step
    return torch.stack([F.pad(x, (0, 0) * (x.ndim - 1) + (0, size - len(x))) for x in tensors])


def collate(items, device="cpu"):
    hop = items[0]["wave"].numel() // items[0]["mel"].shape[0]
    steps = {"tokens": TOKEN_STEP, "stress": TOKEN_STEP, "durations": TOKEN_STEP, "mel": FRAME_STEP,
             "prosody": FRAME_STEP, "pitch_trusted": FRAME_STEP, "wave": FRAME_STEP * hop}
    batch = {key: _pad([x[key] for x in items], step).to(device) for key, step in steps.items()}
    batch["token_lengths"] = torch.tensor([x["tokens"].numel() for x in items], device=device)
    batch["frame_lengths"] = torch.tensor([x["mel"].shape[0] for x in items], device=device)
    batch["speakers"] = torch.tensor([x["speaker"] for x in items], device=device)
    return batch


class BucketSampler:
    """Random batches of similar length under a padded-frame budget.

    Sampling is with replacement from pools; the generator state and the
    not-yet-used batches are checkpointed, so a resumed run sees the same data.
    """

    def __init__(self, lengths, frame_budget, max_batch, seed, pool=256):
        self.lengths, self.frame_budget, self.max_batch, self.pool = lengths, frame_budget, max_batch, pool
        self.generator = torch.Generator().manual_seed(seed)
        self.pending = []

    def next(self):
        if not self.pending:
            indices = sorted(torch.randint(len(self.lengths), (self.pool,), generator=self.generator).tolist(), key=lambda i: self.lengths[i])
            batches, current = [], []
            for index in indices:
                if current and (len(current) == self.max_batch or (len(current) + 1) * self.lengths[index] > self.frame_budget):
                    # Batch sizes are powers of two (few distinct shapes, see FRAME_STEP).
                    # The shorter items left over start the next batch.
                    keep = 1 << (len(current).bit_length() - 1)
                    batches.append(current[:keep])
                    current = current[keep:]
                current.append(index)
            while current:
                keep = 1 << (len(current).bit_length() - 1)
                batches.append(current[:keep])
                current = current[keep:]
            self.pending = [batches[i] for i in torch.randperm(len(batches), generator=self.generator).tolist()]
        return self.pending.pop()

    def state(self):
        return {"generator": self.generator.get_state(), "pending": [list(b) for b in self.pending]}

    def load_state(self, state):
        self.generator.set_state(state["generator"].cpu())
        self.pending = [list(b) for b in state["pending"]]
