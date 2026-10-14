#!/bin/bash
#SBATCH --job-name=proteobench-scoring-data
#SBATCH --partition=p.hpcl94c
#SBATCH --cpus-per-task=4
#SBATCH --mem=4G
#SBATCH --time=04:00:00

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
python3 - <<'PY' | xargs -0 -n 3 -P 4 bash -c '
set -euo pipefail
url=$1
destination=$2
expected=$3
mkdir -p "$(dirname "$destination")"
if [[ ! -f "$destination" ]]; then
    curl --fail --location --retry 6 --retry-delay 10 --connect-timeout 30 \
        --speed-time 300 --speed-limit 1024 --continue-at - \
        --output "$destination.part" "$url"
    actual=$(stat -c %s "$destination.part")
    [[ "$actual" == "$expected" ]] || { echo "Size mismatch: $destination" >&2; exit 1; }
    mv "$destination.part" "$destination"
fi
[[ $(stat -c %s "$destination") == "$expected" ]]
sha256sum "$destination" > "${destination}.sha256"
echo "Verified $destination"
' download
import json
import sys
from pathlib import Path

records = json.loads(Path("experiments/proteobench/scoring_downloads.json").read_text())
assert 0 < len(records) <= 100
for record in records:
    for value in (record["url"], record["path"], str(record["bytes"])):
        sys.stdout.buffer.write(value.encode() + b"\0")
PY
