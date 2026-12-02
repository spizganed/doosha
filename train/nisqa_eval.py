"""Fast standalone NISQA v2 evaluation on a folder of rendered eval clips (works on GPU or CPU).

Usage: python nisqa_eval.py EVAL_DIR [NISQA_REPO_DIR]
"""
import contextlib, io, sys, tempfile
from pathlib import Path
import numpy as np
import soundfile as sf


def score_dir(eval_dir: Path, nisqa_repo: Path, system: str | None = None):
    sys.path.insert(0, str(nisqa_repo))
    from nisqa.NISQA_model import nisqaModel

    w = str(nisqa_repo / "weights" / "nisqa.tar")
    if system is None:
        wavs = sorted(eval_dir.glob("*-*.wav"), key=lambda p: int(p.name.split("-")[0]))
    else:
        ext = "flac" if system == "teacher" else "wav"
        wavs = sorted(eval_dir.glob(f"*-{system}.{ext}"), key=lambda p: int(p.name.split("-")[0]))
    if not wavs:
        raise SystemExit(f"No clips found in {eval_dir} for {system}")

    with tempfile.TemporaryDirectory() as td:
        for i, p in enumerate(wavs):
            x, sr = sf.read(p, dtype="float32")
            sf.write(f"{td}/{i}.wav", x if x.ndim == 1 else x.mean(1), sr)
        args = dict(mode="predict_dir", pretrained_model=w, data_dir=td, output_dir=None, csv_file=None,
                    csv_deg=None, num_workers=0, bs=1, ms_channel=None, tr_bs_val=1, tr_num_workers=0)
        with contextlib.redirect_stdout(io.StringIO()):
            df = nisqaModel(args).predict()
    label = system or eval_dir.name
    print(f"NISQA ({label}, n={len(df)}): "
          f"MOS={df.mos_pred.mean():.3f}  NOI={df.noi_pred.mean():.3f}  "
          f"COL={df.col_pred.mean():.3f}  DIS={df.dis_pred.mean():.3f}  LOUD={df.loud_pred.mean():.3f}")


if __name__ == "__main__":
    ev = Path(sys.argv[1])
    repo = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).resolve().parent.parent / "local" / "quality-models" / "nisqa-repo"
    sys_name = sys.argv[3] if len(sys.argv) > 3 else None
    score_dir(ev, repo, sys_name)
