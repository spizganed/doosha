"""Colab VM job: fine-tune decoder v6 on cleaned p307 with 30% VCTK replay. Queue it behind decoder48_v6.py (same VM).
Start = the best v6 checkpoint from step 22k on (F0 and flutter relative to Mimi, buzz above +1.5 dB costs, PESQ within
0.03 of the best) with the discriminators of last.pt (stepN.pt has none). Holdout clips and VCTK val speakers stay out.
Every 250 steps: checkpoint to HF (decoder48/ft_v6) and scores on the 25 p307 holdout clips into /content/runs/ft_v6/val.log.
Resumes from HF decoder48/ft_v6/last.pt when it exists. Needs p307_enc/ in the HF repo.
"""
import os, re, subprocess, time

REPO = "spizganed/doosha-data"
RUN, V6 = "/content/runs/ft_v6", "/content/runs/pre_v6"


def pick(log, first=22000):
    """val.log -> (step, reason)"""
    rows = {}
    for l in open(log):
        m = re.match(r"step(\d+)\.pt +ALL .*buzz100 ([+-][\d.]+)dB .*f0 ([\d.]+)c .*pesq ([\d.]+) flutter ([\d.]+)dB", l)
        if m and int(m[1]) >= first:
            rows[int(m[1])] = [float(x) for x in m.groups()[1:]]
    best = max(r[2] for r in rows.values())
    cost = {k: f0 / 8.3 + fl / 0.53 + max(0, bz - 1.5) for k, (bz, f0, pq, fl) in rows.items() if pq >= best - 0.03}
    k = min(cost, key=cost.get)
    return k, "  ".join(f"{s}:{c:.2f}" for s, c in sorted(cost.items()))


def wait_row(log, name, minutes):
    """Scoring runs in the background: wait until `name` has its ALL row."""
    for _ in range(minutes * 4):
        if os.path.exists(log) and re.search(rf"^{re.escape(name)} +ALL", open(log).read(), re.M):
            return
        time.sleep(15)


if __name__ == "__main__":
    LOG = open("/content/job.log", "a", buffering=1)
    os.makedirs(RUN, exist_ok=True)
    env = {**os.environ, "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
    try:
        import torch
        from huggingface_hub import HfApi, file_exists, hf_hub_download, snapshot_download
        P307 = snapshot_download(REPO, allow_patterns=["p307_enc/*"]) + "/p307_enc"
        LAST = "decoder48/ft_v6/last.pt"
        if file_exists(REPO, LAST):
            src = "--resume " + hf_hub_download(REPO, LAST)
        else:
            wait_row(f"{V6}/val.log", "step30000.pt", 15)
            step, why = pick(f"{V6}/val.log")
            ck = torch.load(f"{V6}/last.pt", map_location="cpu")
            ck["model"] = torch.load(f"{V6}/step{step}.pt", map_location="cpu")["model"]
            torch.save({k: ck[k] for k in ("model", "cfg", "disc", "step")}, "/content/runs/ft_init.pt")
            LOG.write(f"\nFT start checkpoint: step {step}  (cost, lower is better: {why})\n")
            src = "--init /content/runs/ft_init.pt"
            v4 = hf_hub_download(REPO, "decoder48/ft_v4/step3000.pt")  # baselines on the same clips
            subprocess.Popen(f"cp {v4} /content/runs/v4ft.pt; python model/eval_decoder48.py {P307} data/p307_holdout.txt "
                             f"/content/runs/ft_init.pt /content/runs/v4ft.pt mimi >> {RUN}/val.log 2>&1",
                             shell=True, cwd="/content/doosha", env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "2"})
        cmd = (f"python model/train_decoder48.py --data {P307} --data /content/enc_vctk --mix 0.7,0.3 --exclude-ids data/p307_holdout.txt "
               f"--exclude-spk p299,p303,p341 --gan --hier --mpd24 --lowband 4.5,30 {src} --out {RUN} --steps 3000 --lr 5e-5 --ramp 200 "
               f"--batch 16 --seg 16 --ckpt-every 250 --val data/p307_holdout.txt --hf-repo {REPO}")
        LOG.write(f"\n$ {cmd}\n")
        rc = subprocess.run(cmd, shell=True, cwd="/content/doosha", stdout=LOG, stderr=subprocess.STDOUT, env=env).returncode
        if rc:
            raise RuntimeError(f"train exit {rc}")
        wait_row(f"{RUN}/val.log", "step3000.pt", 20)
        for f, n in ((f"{RUN}/val.log", "val.log"), (f"{V6}/val.log", "v6_val.log"), ("/content/job.log", "job.log")):
            if os.path.exists(f):
                HfApi().upload_file(path_or_fileobj=f, path_in_repo=f"decoder48/ft_v6/{n}", repo_id=REPO)
        LOG.write("FT DONE\n")
    except Exception as e:
        LOG.write(f"\nFAILED fine-tune: {e!r}\n")
