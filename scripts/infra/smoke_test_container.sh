#!/usr/bin/env bash
# Check a built image with no network: training entry point, model package, /ping, /invocations.
# Usage: scripts/infra/smoke_test_container.sh IMAGE
set -euo pipefail
image="${1:?usage: smoke_test_container.sh IMAGE}"
repo="$(cd "$(dirname "$0")/../.." && pwd)"
package="$(mktemp -d)"
server=""
cleanup() {
  if [[ -n "$server" ]]; then
    docker logs --tail 50 "$server" || true
    docker rm --force "$server" >/dev/null
  fi
}
trap cleanup EXIT

echo "== training entry point starts"
docker run --rm --network none "$image" python -m ml.training.sagemaker_entry --help >/dev/null

echo "== package an untrained model"
docker run --rm --network none -v "$package:/out" -v "$repo/scripts/infra:/scripts:ro" "$image" \
  python /scripts/make_smoke_model.py /out

echo "== serve it"
server="$(docker run --detach --network none -v "$package:/opt/ml/model:ro" "$image" serve)"
docker exec -i "$server" python - < "$repo/scripts/infra/smoke_test_server.py"
echo "container smoke test passed"
