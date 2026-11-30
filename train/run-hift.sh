#!/bin/bash
# HiFTNet vocoder, in the container `rocm`. Usage: bash train/run-hift.sh NAME.
# A second call resumes from runs/hift-NAME/last.pt.
#   big:   teacher mel (features-v2/) -> teacher wave. 512 channels, resblock 1, starts from the
#          LibriTTS HiFTNet weights. It shows what the design can do (1.2x real time on the phone).
#   mid:   student features (features-gta/, from gta.py) -> teacher wave. 256 channels, resblock 1,
#          from zero (5x real time on the phone, 4 threads).
#   small: the same as mid with resblock 2 (16x real time on the phone, 4 threads).
#   melmid: the same as mid on the teacher mel (features-v2/). A swap test: with the same design, does the
#          buzz come from the student features or from the vocoder?
#   smallv: small with the WavLM loss, fine-tuned from runs/hift-smallw/last.pt (with its discriminators); the sine
#          source follows the soft predicted voicing of the student (voicing-pred/, gta.py --voicing), not the
#          recorded voiced flag, so the vocoder learns on the voicing errors of the student.
#   pair:  make features-gta/ if it is not complete, then train mid and small at the same time.
#          The two small models use only a part of the MI300X. Logs: runs/hift-mid.log, runs/hift-small.log.
# Each run saves a generator and the 4 Test-tab sentences every 2000 steps in runs/hift-NAME/.
set -e
name=$1
cd "$(dirname "$0")/.."
. .venv/bin/activate
export MIOPEN_FIND_MODE=FAST DIZIONE_DATA=$PWD/weights/phonemizer DOOSHA_FRONTEND=own
cd train
if [ "$name" = pair ]; then
  [ -f features-gta/train.jsonl ] || python gta.py --model runs/labels/inference.pt --annotations annotations-v2 --output features-gta
  bash run-hift.sh mid > runs/hift-mid.log 2>&1 &
  bash run-hift.sh small > runs/hift-small.log 2>&1 &
  wait
  tail -n 1 runs/hift-mid.log runs/hift-small.log
  exit 0
fi
init=weights/hiftnet-libritts/cp_hifigan/g_00650000
case $name in
  big) data=(--features features-v2 --input mel); model=(--channels 512 --resblock 1 --init $init --learning-rate 1e-4) ;;
  mid) data=(--features features-gta --input hidden); model=(--channels 256 --resblock 1) ;;
  small) data=(--features features-gta --input hidden); model=(--channels 256 --resblock 2) ;;
  smallv) data=(--features features-gta --input hidden --voicing voicing-pred)
          model=(--channels 256 --resblock 2 --init runs/hift-smallw/last.pt --learning-rate 2e-5 --wavlm-weight 10)
          [ -f voicing-pred/train.jsonl ] || python gta.py --model runs/labels/inference.pt --annotations annotations-v2 --output voicing-pred --voicing ;;
  melmid) data=(--features features-v2 --input mel); model=(--channels 256 --resblock 1) ;;
  *) echo "unknown run $name"; exit 1 ;;
esac
if [ $name = big ] && [ ! -f $init ]; then
  python -c "
from huggingface_hub import hf_hub_download
import zipfile
zipfile.ZipFile(hf_hub_download('yl4579/HiFTNet', 'LibriTTS/cp_hifigan.zip')).extractall('weights/hiftnet-libritts')"
fi
python -m hift.train "${data[@]}" --output runs/hift-$name "${model[@]}" \
  --batch 16 --steps 200000 --max-seconds 18000 --save-every 2000 --samples ../compare/copysyn-texts.json
echo EXIT 0
