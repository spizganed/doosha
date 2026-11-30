#!/bin/sh
# Publish the web site: build it (scripts/build_site.sh) and push it to the gh-pages branch of origin.
# Usage: sh scripts/deploy_site.sh MODEL_FOLDER
# The gh-pages branch holds the site and the model file; the main branch holds only the source in site/.
set -e
cd "$(dirname "$0")/.."
sh scripts/build_site.sh "$1"
W=$(mktemp -d)
if git fetch -q origin gh-pages 2>/dev/null; then
  git worktree add -q -B gh-pages "$W" origin/gh-pages
else
  git worktree add -q --detach "$W"
  ( cd "$W" && git checkout -q --orphan gh-pages && git rm -rq --cached . && find . -mindepth 1 -maxdepth 1 ! -name .git -exec rm -rf {} + )
fi
cp -r site-build/. "$W"/
( cd "$W" && git add -A && git commit -q -m "Site $(date +%F)" && git push -q origin gh-pages )
git worktree remove --force "$W"
echo "published: https://spizganed.github.io/doosha/"
