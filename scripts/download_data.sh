#!/usr/bin/env bash
# Download MovieLens 25M into data/raw and verify its checksum.
set -euo pipefail
cd "$(dirname "$0")/../"
mkdir -p data/raw && cd data/raw
curl -sS -o ml-25m.zip https://files.grouplens.org/datasets/movielens/ml-25m.zip
curl -sS -o ml-25m.zip.md5 https://files.grouplens.org/datasets/movielens/ml-25m.zip.md5
[ "$(md5 -q ml-25m.zip)" = "$(cut -d' ' -f1 ml-25m.zip.md5)" ] || { echo "checksum mismatch"; exit 1; }
unzip -q -o ml-25m.zip
wc -l ml-25m/ratings.csv
