"""Copy-synthesis of the 60 validation and test clips with BigVGAN-base: the vocoder rebuilds the teacher recording
from its own mel. A swap test: if the rebuild sounds like the teacher, the gap of our voice is in the student
features, not in the vocoder class.

Usage (in train/): python copysyn.py OUT_DIR [BIGVGAN_REPO]
BIGVGAN_REPO is a clone of github.com/NVIDIA/BigVGAN (default ../ext/BigVGAN). Writes OUT_DIR/<i>-bigvgan.wav
in the clip order of hift.evaluate.
"""
import json, sys
from pathlib import Path
import soundfile as sf
import torch

SR = 24000


def main():
    out = Path(sys.argv[1])
    sys.path.insert(0, str(Path(sys.argv[2] if len(sys.argv) > 2 else "../ext/BigVGAN").resolve()))
    import bigvgan
    from meldataset import get_mel_spectrogram
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = bigvgan.BigVGAN.from_pretrained("nvidia/bigvgan_base_24khz_100band", use_cuda_kernel=False)
    model.remove_weight_norm()
    model = model.eval().to(dev)
    assert model.h.sampling_rate == SR
    clips = [json.loads(l)["path"] for s in ("validation", "test") for l in open(f"features-gta/{s}.jsonl")]
    with torch.no_grad():
        for i, path in enumerate(clips):
            wave = torch.load(Path("features-gta") / path, map_location="cpu", weights_only=True)["wave"].float()
            mel = get_mel_spectrogram(wave[None], model.h).to(dev)
            y = model(mel)[0, 0].clamp(-1, 1).cpu().numpy()
            sf.write(out / f"{i}-bigvgan.wav", y, SR)
    print("DONE", len(clips))


if __name__ == "__main__":
    main()
