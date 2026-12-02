"""Widen a trained HiFTNet generator (Net2Net, arXiv 1511.05641): more channels, the same output at the start.

Usage (in train/): python -m hift.widen IN.pt OUT.pt --channels 384 [--student STUDENT.pt]
IN.pt is a checkpoint with "g" (and "mpd", "mrd" when it has them: they are kept). OUT.pt gets the wider generator
with the discriminators, in the format that hift.joint --vocoder and hift.train --init read.

Each channel stream of the generator (after conv_pre, after each upsampling) grows by copying random existing
channels. A layer that writes a stream copies the rows of the copied channels; a layer that reads a stream divides
the columns of a copied channel by the number of copies. The leaky ReLU works channel by channel, so the wider
network computes the same function. A small noise on the copies then lets them learn apart.
"""
import argparse, random
import torch
from torch.nn.utils import remove_weight_norm, weight_norm
from .models import Generator
from .train import config


def plain(g):
    """Remove the weight norm from every layer that has it; return the layers with their norm dim."""
    layers = []
    for m in g.modules():
        if hasattr(m, "weight_g"):
            layers.append(m)
            remove_weight_norm(m)
    return layers


def stream_map(old, new, rng):
    extra = rng.sample(range(old), new - old) if new - old <= old else [rng.randrange(old) for _ in range(new - old)]
    m = list(range(old)) + extra
    count = torch.bincount(torch.tensor(m), minlength=old).float()
    return torch.tensor(m), count


def main():
    p = argparse.ArgumentParser()
    p.add_argument("source")
    p.add_argument("output")
    p.add_argument("--channels", type=int, default=384)
    p.add_argument("--noise", type=float, default=0.01, help="noise on the copied rows, relative to the row's RMS")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    rng = random.Random(a.seed)
    torch.manual_seed(a.seed)
    c = torch.load(a.source, map_location="cpu", weights_only=False)
    in_ch = c["g"]["conv_pre.weight_v"].shape[1]
    old = Generator(config(c["channels"], c["resblock"], in_ch))
    old.load_state_dict(c["g"])
    new = Generator(config(a.channels, c["resblock"], in_ch))
    plain(old)
    plain(new)
    # Layers that keep their size (the source module, the STFT) take the old values as they are.
    ns = new.state_dict()
    new.load_state_dict({k: v for k, v in old.state_dict().items() if ns[k].shape == v.shape}, strict=False)
    stages = len(old.ups) + 1
    maps = [stream_map(c["channels"] // 2 ** i, a.channels // 2 ** i, rng) for i in range(stages)]

    def copy(dst, src, out_s=None, in_s=None, transpose=False):
        w = src.weight.detach().clone()
        b = src.bias.detach().clone() if src.bias is not None else None
        o, i = (1, 0) if transpose else (0, 1)          # ConvTranspose1d weights are (in, out, k)
        if in_s is not None:
            m, count = maps[in_s]
            w = w.index_select(i, m) / count[m].view([-1 if d == i else 1 for d in range(3)])
        if out_s is not None:
            m, count = maps[out_s]
            w = w.index_select(o, m)
            b = b[m] if b is not None else None
            copied = torch.zeros(len(m), dtype=torch.bool)
            copied[len(count):] = True
            rows = w.transpose(0, o) if o else w
            rms = rows[copied].pow(2).mean(dim=(1, 2), keepdim=True).sqrt()
            rows[copied] += a.noise * rms * torch.randn_like(rows[copied])
        assert dst.weight.shape == w.shape, (dst, dst.weight.shape, w.shape)
        dst.weight.data.copy_(w)
        if b is not None:
            dst.bias.data.copy_(b)

    def block(dst, src, s):
        for cd, cs in zip(dst.convs if hasattr(dst, "convs") else [*dst.convs1, *dst.convs2],
                          src.convs if hasattr(src, "convs") else [*src.convs1, *src.convs2]):
            copy(cd, cs, out_s=s, in_s=s)
        for name in ("alpha1", "alpha2"):                # Snake parameters of resblock 1, per channel
            for pd, ps in zip(getattr(dst, name, []), getattr(src, name, [])):
                pd.data.copy_(ps.data.index_select(1, maps[s][0]))

    copy(new.conv_pre, old.conv_pre, out_s=0)
    k = len(old.resblocks) // len(old.ups)
    for i in range(len(old.ups)):
        copy(new.ups[i], old.ups[i], out_s=i + 1, in_s=i, transpose=True)
        copy(new.noise_convs[i], old.noise_convs[i], out_s=i + 1)
        block(new.noise_res[i], old.noise_res[i], i + 1)
        for j in range(k):
            block(new.resblocks[i * k + j], old.resblocks[i * k + j], i + 1)
    copy(new.conv_post, old.conv_post, in_s=stages - 1)

    # Put the weight norm back (as built), then check the output against the narrow network.
    wide = Generator(config(a.channels, c["resblock"], in_ch))
    layers = [m for m in wide.modules() if hasattr(m, "weight_g")]
    plain(wide)
    wide.load_state_dict(new.state_dict())
    for m in layers:
        weight_norm(m)
    ref = Generator(config(c["channels"], c["resblock"], in_ch))
    ref.load_state_dict(c["g"])
    with torch.no_grad():
        x, f0 = torch.randn(1, in_ch, 40), torch.full((1, 40), 180.0)
        torch.manual_seed(1); ya = ref.eval()(x, f0)[0]
        torch.manual_seed(1); yb = wide.eval()(x, f0)[0]
    print(f"generator {sum(q.numel() for q in ref.parameters()) / 1e6:.2f} M -> {sum(q.numel() for q in wide.parameters()) / 1e6:.2f} M;"
          f" output change {((ya - yb).abs().mean() / ya.abs().mean()).item():.4f} (relative, from the noise on the copies)")
    out = {"g": wide.state_dict(), "channels": a.channels, "resblock": c["resblock"], "input": c.get("input", "hidden"), "step": 0}
    for key in ("mpd", "mrd", "noise", "acoustic", "frames_state", "anchor", "student", "annotations"):
        if key in c:
            out[key] = c[key]
    torch.save(out, a.output)


if __name__ == "__main__":
    main()
