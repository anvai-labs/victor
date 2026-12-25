#!/usr/bin/env bash
# Install a victor-ai wheel with no extras and check that it works and stays small.
#
# The release and every pull request to main run this same script, so a dependency
# that outgrows the limit fails the pull request instead of the pushed tag.
#
# Usage: scripts/ci/bare_install_smoke.sh WHEEL [METRICS_JSON]
set -euo pipefail

wheel=${1:?usage: bare_install_smoke.sh WHEEL [METRICS_JSON]}
metrics=${2:-dist-metrics-release.json}
scripts_dir=$(cd "$(dirname "$0")" && pwd)
venv=$(mktemp -d)/venv

python -m venv "$venv"
"$venv/bin/pip" install --quiet "$wheel"

# Captured first: `grep -q` can close the pipe early, and pipefail would then hide a match.
installed=$("$venv/bin/pip" list)
if grep -qi '^numpy ' <<<"$installed"; then
  echo "::error::numpy leaked into a bare install"
  exit 1
fi

"$venv/bin/victor" --version
"$venv/bin/victor" --help >/dev/null

# -I keeps the checkout's ./victor off sys.path, so the installed wheel is what runs.
"$venv/bin/python" -I - <<'PY'
from importlib.resources import files

from victor.processing.native import batch_cosine_similarity

scores = batch_cosine_similarity([1.0, 0.0, 1.0], [[1.0, 0.0, 1.0], [0.0, 1.0, 0.0]])
assert len(scores) == 2 and abs(scores[0] - 1.0) < 1e-6, scores

from victor.ml.model import EdgeClassifierModel

artifact = files("victor") / "models" / "edge_classifier_v1.npz"
model = EdgeClassifierModel.load(str(artifact))
label, conf = model.predict("stage_detection", "run the parser tests")
assert conf >= 0.0
print("BARE_INSTALL_OK")
PY

# --version and --help never build an agent; 0.27.0 shipped with every `victor chat`
# failing "No module named 'numpy'" because agent creation needed it.
"$venv/bin/python" -I - <<'PY'
import asyncio

from victor.framework import Agent


async def main() -> None:
    # Construction must need neither numpy nor a reachable provider.
    agent = await Agent.create(provider="ollama", model="bare-smoke")
    assert agent is not None
    close = getattr(agent, "close", None)
    if close is not None:
        await close()
    print("BARE_AGENT_OK")


asyncio.run(main())
PY

# Time limits allow for shared runners, about twice as slow as a developer machine; they
# still catch regressions of several seconds. The size limit is mostly dependencies: Victor
# is about 67 MB of it, the anthropic and openai SDKs about 38 MB. It was 200 MB until
# newer releases of those SDKs and sandhi-gateway passed it in December 2026.
python "$scripts_dir/dist_metrics.py" \
  --mode env \
  --python "$venv/bin/python" \
  --iterations 5 \
  --json "$metrics" \
  --expect-no-numpy \
  --max-help-ms 3000 \
  --max-version-ms 3000 \
  --max-install-mb 215
