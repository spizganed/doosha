#!/bin/sh
# Assemble the web site into site-build/ (git-ignored): site/ plus the model, the text front end and its data.
# Usage: sh scripts/build_site.sh MODEL_FOLDER   (a folder with onnx/model.onnx, for example bench/models/doosha-avg13500-eq)
# The model file (34.6 MB) is not in the main branch; the site is published from the gh-pages branch (scripts/deploy_site.sh).
set -e
cd "$(dirname "$0")/.."
M=$1
B=site-build
rm -rf $B && mkdir -p $B/assets/phonemizer
cp -r site/* $B/
cp $M/onnx/model.onnx $B/assets/model.onnx
for f in lexicon.tsv align.json g2p.json g2p.npz homographs.json LICENSE.cmudict LICENSE.homograph-data sources.json; do cp bench/phonemizer/$f $B/assets/phonemizer/; done
P=$(bench-venv/bin/python -c "import dizione,os;print(os.path.dirname(dizione.__file__))" 2>/dev/null | tail -n 1)
( cd "$(dirname "$P")" && zip -q -r "$OLDPWD/$B/assets/dizione.zip" dizione -x '*/__pycache__/*' )
touch $B/.nojekyll
du -sh $B | tail -n 1
