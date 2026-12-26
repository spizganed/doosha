"""Train the 48 kHz decoder on data from data/encode_mimi.py.

  train_decoder48.py --data D [--data D2 ...] [--mix 0.8,0.2] --out RUN [--init CKPT | --resume CKPT] [--gan]
                     [--exclude-ids FILE] [--exclude-spk p1,p2] [--steps N] [--lr LR] [--batch B] [--hf-repo REPO]

--init loads weights only (pretrain -> fine-tune). --resume restores weights, optimizers, step.
--gan trains Vocos-style against MPD + MRD discriminators (training only, no inference cost):
  45 x mel + adversarial + 2 x feature matching, betas (0.8, 0.99). Without --gan: plain regression
  (MR-STFT + mel + phase), betas (0.9, 0.999).
--init-vocos PATH starts the trunk + head from a pretrained Vocos generator (e.g. LavaSR, Apache-2.0).
--warmup-steps N trains only the new latent input layers (ctx, up) on mel loss, without discriminators,
  before everything trains with the GAN.
--mix gives each --data dir a share of the batch (default: by duration). Crops are --seg latent frames;
clips shorter than that are skipped, so there is never zero padding.
--hier uses the 2x -> 2x -> 2x upsampler (with --init from a non-hier run, `up` is dropped and the new
  `ups`/`stages` start fresh; warm them up with --warm-train ctx,ups,stages).
--lowband SC,POW adds SC x 0-6 kHz spectral convergence + POW x compressed-magnitude L1 (decoder48.lowband_loss).
--mpd24 runs the MPD on a 24 kHz copy with periods 3, 5, 7, 11.
--val FILE scores every saved stepN.pt on held-out clips (eval_decoder48.py on CPU, in the background) into OUT/val.log.
Latent mean/std come from the first --data dir's stats.json (an --init/--resume checkpoint overrides them).
"""
import argparse, json, math, os, threading, time
import numpy as np
import torch
import subprocess, sys
from decoder48 import FRAME, Decoder48, Discriminators, Mel, amp_dtype, buzz_loss, d_loss, g_adv_loss, flutter_loss, harm_loss, hiss_cap_loss, lowband_loss, mrstft_loss, phase_loss, phase_step_loss, presence_loss, pump_loss


class Clips:
    def __init__(self, dirs, exclude, exclude_spk, seg, mix=None):
        self.seg, self.parts, self.items = seg, [], []
        for d in dirs:
            a = np.memmap(f"{d}/audio.i16", np.int16, "r")
            z = np.memmap(f"{d}/latents.f16", np.float16, "r").reshape(-1, 32)
            p = len(self.parts); self.parts.append((a, z))
            for line in open(f"{d}/index.jsonl"):
                r = json.loads(line)
                if r["id"] not in exclude and r["spk"] not in exclude_spk and r["frames"] >= seg:
                    self.items.append((p, r["a_off"], r["f_off"], r["frames"]))
        w = np.array([it[3] for it in self.items], float)  # by duration
        if mix:
            part = np.array([it[0] for it in self.items])
            for p, share in enumerate(mix):
                w[part == p] *= share / w[part == p].sum()
        self.p = w / w.sum()

    def batch(self, n, rng):
        zs, ys = [], []
        for i in rng.choice(len(self.items), n, p=self.p):
            p, ao, fo, fr = self.items[i]; a, z = self.parts[p]
            s = rng.integers(0, fr - self.seg + 1)
            zs.append(np.array(z[fo + s: fo + s + self.seg], np.float32))
            ys.append(a[ao + s * FRAME: ao + (s + self.seg) * FRAME] / 32767.0)
        return torch.from_numpy(np.stack(zs)), torch.from_numpy(np.stack(ys).astype(np.float32))


PUSHES = []


def push(repo, path, name):
    def run():
        try:
            from huggingface_hub import HfApi
            HfApi().upload_file(path_or_fileobj=path, path_in_repo=name, repo_id=repo)
        except Exception as e:
            print("hf push failed:", e, flush=True)
    t = threading.Thread(target=run); t.start(); PUSHES.append(t)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", action="append", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--init"); ap.add_argument("--resume")
    ap.add_argument("--gan", action="store_true")
    ap.add_argument("--init-vocos"); ap.add_argument("--warmup-steps", type=int, default=0)
    ap.add_argument("--ctx-layers", type=int, help="add/override the latent-rate transformer (new keys start fresh)")
    ap.add_argument("--hier", action="store_true"); ap.add_argument("--mpd24", action="store_true")
    ap.add_argument("--lowband", help="SC,POW weights of the 0-6 kHz loss, e.g. 4.5,30")
    ap.add_argument("--flutter", type=float, default=0, help="weight of the 4-25 Hz level loss (wobble)")
    ap.add_argument("--phase-step", type=float, default=0, help="weight of the 0-4 kHz phase advance loss (pitch)")
    ap.add_argument("--pump", type=float, default=0, help="weight of the 80 ms block level ripple loss")
    ap.add_argument("--buzz", type=float, default=0, help="weight of the 10 ms hop level ripple loss")
    ap.add_argument("--harm", type=float, default=0, help="weight of the 1-6 kHz harmonic clarity loss (metallic)")
    ap.add_argument("--presence", type=float, default=0, help="weight of the 2-5 kHz presence & band-level loss")
    ap.add_argument("--hiss-cap", type=float, default=0, help="weight of the >10 kHz one-sided spectral-envelope hiss cap")
    ap.add_argument("--val", help="held-out list (id<TAB>category) scored on every saved stepN.pt")
    ap.add_argument("--warm-train", default="ctx,up", help="modules trained during --warmup-steps")
    ap.add_argument("--mix", help="comma-separated batch share per --data dir")
    ap.add_argument("--exclude-ids"); ap.add_argument("--exclude-spk", default="")
    ap.add_argument("--steps", type=int, default=40000)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--ramp", type=int, default=1000, help="linear LR ramp, steps")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seg", type=int, default=20, help="latent frames per example (20 = 1.6 s)")
    ap.add_argument("--hf-repo"); ap.add_argument("--hf-prefix", default="decoder48")
    ap.add_argument("--ckpt-every", type=int, default=1000)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True; torch.backends.cudnn.benchmark = True
    os.makedirs(a.out, exist_ok=True)
    exclude = {l.split("\t")[0].strip() for l in open(a.exclude_ids)} if a.exclude_ids else set()
    data = Clips(a.data, exclude, set(filter(None, a.exclude_spk.split(","))), a.seg,
                 [float(x) for x in a.mix.split(",")] if a.mix else None)
    print(f"{len(data.items)} clips, {sum(it[3] for it in data.items) * 0.08 / 3600:.2f} h, excluded {len(exclude)}", flush=True)

    src = a.resume or a.init
    ck = torch.load(src, map_location="cpu") if src else None
    cfg = dict(ck.get("cfg", {}) if ck else {})
    if a.ctx_layers is not None:
        cfg["ctx_layers"] = a.ctx_layers
    if a.hier:
        cfg["hier"] = 1
    model, mel = Decoder48(**cfg), Mel().to(dev)
    if a.init_vocos:
        model.load_vocos(a.init_vocos)
    model.to(dev)
    st = json.load(open(f"{a.data[0]}/stats.json"))
    model.mean.copy_(torch.tensor(st["mean"])); model.std.copy_(torch.tensor(st["std"]))
    betas = (0.8, 0.99) if a.gan else (0.9, 0.999)
    opt = torch.optim.AdamW(model.parameters(), a.lr, betas=betas, weight_decay=0.01)
    disc = Discriminators(a.mpd24).to(dev) if a.gan else None
    dopt = torch.optim.AdamW(disc.parameters(), a.lr, betas=betas) if disc else None
    step = 0
    if ck:
        sd, own = ck["model"], model.state_dict()
        if a.init:  # architecture may change on --init (e.g. --hier): drop weights that no longer fit
            drop = sorted({k.split(".")[0] for k in sd if k not in own or own[k].shape != sd[k].shape})
            if drop: print("dropped from checkpoint:", drop, flush=True)
            sd = {k: v for k, v in sd.items() if k in own and own[k].shape == v.shape}
        missing, unexpected = model.load_state_dict(sd, strict=False)  # includes latent mean/std buffers
        assert not unexpected, unexpected
        if missing: print("new (not in checkpoint):", sorted({k.split(".")[0] for k in missing}), flush=True)
        if disc and "disc" in ck:  # keep trained discriminators (in last.pt) across pretrain -> fine-tune
            shapes = lambda sd: {k: v.shape for k, v in sd.items()}  # compare first: a failed load_state_dict still copies what fits
            if shapes(ck["disc"]) == shapes(disc.state_dict()):
                disc.load_state_dict(ck["disc"]); print("discriminators loaded from", src, flush=True)
            else:
                ck.pop("dopt", None); print("discriminators: fresh (layout changed)", flush=True)
        if a.resume:
            step = ck["step"]
            if "opt" in ck: opt.load_state_dict(ck["opt"])
            if disc and "dopt" in ck: dopt.load_state_dict(ck["dopt"])
    print(f"params {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M, start step {step}, gan {bool(disc)}", flush=True)

    scaler = torch.amp.GradScaler("cuda", enabled=bool(disc) and dev == "cuda" and amp_dtype() == torch.float16)
    rng = np.random.default_rng(step)
    warm, t0, logs = a.ramp, time.time(), {}
    while step < a.steps:
        warm_in = step < a.warmup_steps
        ramp = step + 1 - (0 if warm_in else a.warmup_steps)  # ramp again when the trunk unfreezes and the GAN starts
        lr = a.lr * min(1, ramp / warm) * 0.5 * (1 + math.cos(math.pi * min(step, a.steps) / a.steps))
        for g in opt.param_groups: g["lr"] = lr
        z, t = (x.to(dev) for x in data.batch(a.batch, rng))
        for n_, p_ in model.named_parameters():
            p_.requires_grad_(not warm_in or n_.split(".")[0] in a.warm_train.split(","))
        y, ph = model(z)
        ml = torch.nn.functional.l1_loss(mel(y), mel(t))
        if warm_in:
            loss, parts = 45 * ml, {"mel": ml}  # same scale as in the GAN phase (Adam state)
        elif disc:  # Vocos-style: no direct phase or per-bin spectral targets; the discriminators judge texture
            for g in dopt.param_groups: g["lr"] = lr
            dl = d_loss(disc, y, t)
            dopt.zero_grad(set_to_none=True); scaler.scale(dl).backward(); scaler.step(dopt)
            adv, fm = g_adv_loss(disc, y, t)
            terms = {"mel": 45 * ml, "adv": adv, "fm": 2 * fm}
            parts = {"mel": ml, "d": dl, "adv": adv, "fm": fm}
            if a.lowband:
                ws, wp = (float(x) for x in a.lowband.split(","))
                lsc, lpw = lowband_loss(y, t)
                terms.update(lb_sc=ws * lsc, lb_pow=wp * lpw); parts.update(lb_sc=lsc, lb_pow=lpw)
            for k, w, f in (("flut", a.flutter, flutter_loss), ("pstep", a.phase_step, phase_step_loss),
                            ("pump", a.pump, pump_loss), ("harm", a.harm, harm_loss), ("buzz", a.buzz, buzz_loss),
                            ("pres", a.presence, presence_loss), ("hcap", a.hiss_cap, hiss_cap_loss)):
                if w:
                    v = f(y, t); terms[k] = w * v; parts[k] = v
            loss = sum(terms.values())
            if (step + 1) % 100 == 0:  # which loss term drives the generator: gradient norm at the waveform
                print("dL/dy " + " ".join(f"{k} {torch.autograd.grad(v, y, retain_graph=True)[0].norm():.3g}" for k, v in terms.items()), flush=True)
        else:
            sc, lm = mrstft_loss(y, t)
            pl = phase_loss(ph, t)
            loss = sc + lm + ml + 0.3 * pl
            parts = {"sc": sc, "logmag": lm, "mel": ml, "phase": pl}
        opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.unscale_(opt)
        parts["gnorm"] = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); scaler.step(opt); scaler.update()
        step += 1
        for k, v in parts.items(): logs[k] = logs.get(k, 0) + float(v.detach())
        if step % 100 == 0:
            print(f"step {step} lr {lr:.2e} " + " ".join(f"{k} {v / 100:.4f}" for k, v in logs.items()) + f" {(time.time() - t0) / 100:.2f}s/it", flush=True)
            logs, t0 = {}, time.time()
        if step % a.ckpt_every == 0 or step == a.steps:
            ck = {"model": model.state_dict(), "cfg": model.cfg, "opt": opt.state_dict(), "step": step, "args": vars(a)}
            if disc: ck.update(disc=disc.state_dict(), dopt=dopt.state_dict())
            path = f"{a.out}/last.pt"; torch.save(ck, path + ".tmp"); os.replace(path + ".tmp", path)
            keep = f"{a.out}/step{step}.pt"; torch.save({"model": model.state_dict(), "cfg": model.cfg, "step": step}, keep)
            if a.hf_repo:
                push(a.hf_repo, path, f"{a.hf_prefix}/{os.path.basename(a.out)}/last.pt")
                push(a.hf_repo, keep, f"{a.hf_prefix}/{os.path.basename(a.out)}/step{step}.pt")
            if a.val:  # CPU, background: F0 / PESQ / buzz on held-out speakers while training goes on
                subprocess.Popen(f"{sys.executable} {os.path.dirname(os.path.abspath(__file__))}/eval_decoder48.py {a.data[0]} {a.val} {keep} >> {a.out}/val.log 2>&1",
                                 shell=True, env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "2"})


if __name__ == "__main__":
    main()
    for t in PUSHES:  # the last checkpoint push must finish before the process exits
        t.join()
