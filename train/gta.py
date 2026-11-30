"""Dump the frame features of the student for vocoder training (teacher-forced durations).

Usage (in train/, in the container `rocm`):
  python gta.py --model runs/labels/inference.pt --annotations annotations-v2 --output features-gta

For each clip, the student runs with the recorded durations and the recorded token prosody,
so its frames align with the recording. The acoustic decoder gets the predicted prosody, as at
synthesis. Each output file keeps:
  hidden  [T, 192] float16: the output of the acoustic stack (the input of the waveform head),
  prosody [T, 2]: continuous log(f0 / 200) and the voiced flag of the recording,
  wave    [T * 256]: the recording, with the same lead-in cut and pause level as in training,
  vocos   [T * 256]: validation and test only. The Vocos head of the student on the same features
          and the recorded pitch. hift.train compares the new vocoder with it.
The vocoder learns to make the recording from the features that the student really makes.

--pre: write the input of the acoustic stack (before the stack averages the features) as "hidden", with the prosody and
no wave; the same clip paths as features-gta (train/cfm.py --pre reads the wave from there).

--voicing: write only the soft predicted voicing of each frame, sigmoid of the voicing logit after the
vowel rule, [T] float16, at OUTPUT/<split>/<clip> (the paths of features-gta). hift.train --voicing reads it.
"""
import argparse, json
from pathlib import Path
import torch
from doosha.data import AnnotatedDataset, collate
from doosha.infer import load_model
from doosha.model import forced_voicing


def owners(durations, size):
    """Token index, frame offset inside the token and token duration of each frame [B, T]."""
    ends = durations.cumsum(1)
    frame = torch.arange(size, device=durations.device)[None].expand(len(durations), -1).contiguous()
    owner = torch.searchsorted(ends, frame, right=True).clamp(max=durations.shape[1] - 1)
    owned = durations.gather(1, owner)
    return owner, frame - (ends.gather(1, owner) - owned), owned


def prosody_frames(m, b):
    """The student up to the acoustic stack: the prosody features of each frame and the predicted prosody,
    with the vowel voicing rule of Doosha.synthesize."""
    c = m.config
    hidden, mask = m.encode(b["tokens"], b["stress"], b["token_lengths"], b["speakers"])
    if c.flow_layers:
        hidden = m.condition_tokens(hidden, m.token_prosody(b["durations"], b["prosody"], mask), mask)
    frames, frame_mask, lengths = m.expand(hidden, b["durations"], mask, b["speakers"], b["mel"].shape[1])
    prosody_hidden, prediction = m.predict_prosody(frames, frame_mask)
    owner, offset, owned = owners(b["durations"], frames.shape[1])
    vowel = forced_voicing(b["tokens"], owner, offset, owned, m.vowel_tokens, m.voiceless_tokens,
                           c.voicing_edge, m.pause_tokens, c.pause_edge) & frame_mask
    prediction = torch.cat((prediction[..., :1], torch.where(vowel, prediction[..., 1].clamp_min(2.0), prediction[..., 1])[..., None],
                            prediction[..., 2:]), dim=-1)
    return prosody_hidden, prediction, lengths, frame_mask


@torch.inference_mode()
def features(m, b):
    prosody_hidden, prediction, lengths, frame_mask = prosody_frames(m, b)
    acoustic = m.decode(prosody_hidden, m.hard_prosody(prediction), frame_mask)
    return acoustic, lengths, frame_mask, torch.sigmoid(prediction[..., 1].float()) * frame_mask


@torch.inference_mode()
def pre_stack(m, b):
    """The input of the acoustic stack: the frame features before the stack averages them."""
    prosody_hidden, prediction, lengths, frame_mask = prosody_frames(m, b)
    x = (prosody_hidden + m.prosody_projection(m.hard_prosody(prediction))) * frame_mask[..., None]
    return x, lengths, frame_mask, None


@torch.inference_mode()
def vocos(m, b, acoustic, lengths, frame_mask):
    """The waveform head of the student, driven as in training: recorded pitch and voicing."""
    return m.vocoder(acoustic, m.frequency(b["prosody"][..., 0]), lengths, voiced=b["prosody"][..., 1] * frame_mask)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--annotations", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--pre", action="store_true", help="Write the input of the acoustic stack as hidden, without wave and vocos")
    p.add_argument("--voicing", action="store_true", help="Write only the soft predicted voicing to --output")
    a = p.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m = load_model(a.model, dev)
    a.output.mkdir(parents=True, exist_ok=True)
    for split in ("validation", "test", "train"):
        data = AnnotatedDataset(a.annotations / f"{split}.jsonl", m.config, cache=False, voiced_vowels=True)
        (a.output / split).mkdir(exist_ok=True)
        order = sorted(range(len(data)), key=lambda i: data.lengths[i])
        rows = []
        for s in range(0, len(order), a.batch):
            index = order[s:s + a.batch]
            items = [data[i] for i in index]
            b = collate(items, dev)
            hidden, lengths, frame_mask, voicing = (pre_stack if a.pre else features)(m, b)
            head = vocos(m, b, hidden, lengths, frame_mask) if split != "train" and not a.voicing and not a.pre else None
            for k, (i, item) in enumerate(zip(index, items)):
                n, row = int(lengths[k]), data.rows[i]
                path = f"{split}/{Path(row['path']).name}"
                if a.voicing:
                    torch.save(voicing[k, :n].half().cpu(), a.output / path)
                else:
                    out = {"hidden": hidden[k, :n].half().cpu(), "prosody": item["prosody"][:, :2].clone()}
                    if not a.pre:
                        out["wave"] = item["wave"].clone()
                    if head is not None:
                        out["vocos"] = head[k, :n * m.config.hop].float().cpu()
                    torch.save(out, a.output / path)
                rows.append({"id": row["id"], "text": row["text"], "path": path, "frames": n})
            if s // a.batch % 100 == 0:
                print(f"{split} {s + len(index)} of {len(order)}", flush=True)
        with open(a.output / f"{split}.jsonl", "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
