#!/usr/bin/env bash
# Rebuild requirements-lock/: exact versions with hashes, for Python 3.13 and 3.15.
# The uv version is fixed so everyone gets the same file.
# Versions already in the files are kept unless an input forces a change; pass --upgrade to refresh.
#   cpu.txt    CI, local work and the CPU container
#   cu132.txt  the GPU container (CUDA 13.2, the only GPU build of torch 2.15 for Python 3.15)
set -euo pipefail
cd "$(dirname "$0")/../.."

for backend in cpu cu132; do
  uvx uv@0.14.0 pip compile --quiet --universal --python-version 3.13 --torch-backend "$backend" \
    --generate-hashes --no-annotate --emit-index-url \
    --custom-compile-command "scripts/infra/update_locks.sh" "$@" \
    requirements.txt requirements-production.txt requirements-ci/torch-cpu.txt \
    --output-file "requirements-lock/${backend}.txt"
  # uv leaves its PyTorch index out of the file, and pip needs it to find the +cpu/+cu132 builds.
  sed -i.bak "s|^--index-url .*|&\n--extra-index-url https://download.pytorch.org/whl/${backend}|" \
    "requirements-lock/${backend}.txt"
  rm "requirements-lock/${backend}.txt.bak"
done
