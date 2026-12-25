"""Colab VM job: does a direct wobble loss (and a pitch-phase loss) help? Repeats the p307 fine-tune of decoder48_v6ft.py
(= the control arm: same start checkpoint, data order, LR and steps) with one change per arm. Queue it behind that job.
Weights 0.7 / 5: about 20% / 9% of the mel gradient on the generator weights at v6 step 21000 (4 p307 clips).
Then scores each clip for the last 4 checkpoints and their mean (avg.pt), the control included: <run>/*.clips.json.
Needs /content/arms.tar (code) and /content/runs/ft_init.pt. Logs and checkpoints: HF decoder48/<arm>/.
"""
import json, os, subprocess

REPO = "spizganed/doosha-data"
ARMS = json.loads(os.environ.get("ARMS", "null")) or {"ft_v6_flut": "--flutter 0.7", "ft_v6_both": "--flutter 0.7 --phase-step 5"}
TAR = os.environ.get("ARMS_TAR", "arms")  # /content/<TAR>.tar, unpacked to /content/<TAR>/: a later batch can bring newer code
LOG = open("/content/job.log", "a", buffering=1)
env = {**os.environ, "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
try:
    from huggingface_hub import HfApi, file_exists, hf_hub_download, snapshot_download
    os.makedirs(f"/content/{TAR}", exist_ok=True)
    subprocess.run(f"tar xf /content/{TAR}.tar -C /content/{TAR}", shell=True, check=True)  # own copy: the control ran on the old code
    P307 = snapshot_download(REPO, allow_patterns=["p307_enc/*"]) + "/p307_enc"
    if not file_exists(REPO, "decoder48/ft_v6/step3000.pt"):
        raise RuntimeError("no finished control run (ft_v6)")
    INIT = "/content/runs/ft_init.pt"
    if os.path.exists(INIT):
        HfApi().upload_file(path_or_fileobj=INIT, path_in_repo="decoder48/ft_v6/ft_init.pt", repo_id=REPO)
    else:  # new VM
        INIT = hf_hub_download(REPO, "decoder48/ft_v6/ft_init.pt")
    def upload():  # scores so far, so a later crash loses nothing
        for d in ("ft_v6", *ARMS):
            if os.path.isdir(f"/content/runs/{d}"):
                HfApi().upload_folder(folder_path=f"/content/runs/{d}", path_in_repo=f"decoder48/{d}", repo_id=REPO,
                                      allow_patterns=["val.log", "arms_val.log", "*.clips.json", "avg.pt"])
    for arm, flags in ARMS.items():
        run, last = f"/content/runs/{arm}", f"decoder48/{arm}/last.pt"
        os.makedirs(run, exist_ok=True)
        src = "--resume " + hf_hub_download(REPO, last) if file_exists(REPO, last) else "--init " + INIT
        cmd = (f"python model/train_decoder48.py --data {P307} --data /content/enc_vctk --mix 0.7,0.3 --exclude-ids data/p307_holdout.txt "
               f"--exclude-spk p299,p303,p341 --gan --hier --mpd24 --lowband 4.5,30 {src} --out {run} --steps 3000 --lr 5e-5 --ramp 200 "
               f"--batch 16 --seg 16 --ckpt-every 250 --val data/p307_holdout.txt --hf-repo {REPO} {flags}")
        LOG.write(f"\nARM {arm}\n$ {cmd}\n")
        rc = subprocess.run(cmd, shell=True, cwd=f"/content/{TAR}/doosha", stdout=LOG, stderr=subprocess.STDOUT, env=env).returncode
        if rc:
            raise RuntimeError(f"{arm} exit {rc}")
        upload()
    import torch
    jobs = []
    for d in ("ft_v6", *ARMS):  # per-clip scores for the control too, and for the mean of the last 4 checkpoints
        run = f"/content/runs/{d}"
        os.makedirs(run, exist_ok=True)
        ck = [f"{run}/step{n}.pt" for n in (2250, 2500, 2750, 3000)]
        for c in ck:
            if not os.path.exists(c): hf_hub_download(REPO, f"decoder48/{d}/{os.path.basename(c)}", local_dir="/content/hf"); os.replace(f"/content/hf/decoder48/{d}/{os.path.basename(c)}", c)
        sd = [torch.load(c, map_location="cpu") for c in ck]
        avg = {k: sum(x["model"][k] for x in sd) / 4 if v.is_floating_point() else v for k, v in sd[-1]["model"].items()}
        torch.save({**sd[-1], "model": avg}, f"{run}/avg.pt")
        jobs.append(subprocess.Popen(f"python model/eval_decoder48.py {P307} data/p307_holdout.txt {' '.join(ck)} {run}/avg.pt > {run}/arms_val.log 2>&1",
                                     shell=True, cwd=f"/content/{TAR}/doosha", env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "2"}))
    rcs = [j.wait() for j in jobs]
    upload()
    if any(rcs):
        raise RuntimeError(f"scoring exit {rcs}")
    LOG.write("ARMS DONE\n")
except Exception as e:
    LOG.write(f"\nFAILED arms: {e!r}\n")
