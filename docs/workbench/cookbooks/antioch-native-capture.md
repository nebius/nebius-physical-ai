# Native Antioch warehouse MP4 capture

The December 15, 2026 trial ran the repository's Spot warehouse scenario through
Antioch CLI `0.5.748`, using a private schema-6 project and matching engine image.
Tracking and overview captures each produced 200 native RTX camera frames:
8 seconds at 1280 × 720 and 25 FPS. Both runs passed all seven scenario checks,
including upright posture, advancing camera frames and observed travel of
6.24 metres. Both MP4s decoded completely; their playback copies were lossless
fast-start remuxes. The owned session was released after collecting the results.

This is a pretrained locomotion policy following a scripted velocity command.
It does not establish autonomous navigation, shelf picking, new policy training
or real-robot performance. The separate [shelf proxy](antioch-shelf-trial.md)
remains numeric calibration evidence with a rejected candidate.

## Choose the correct runtime

The Workbench adapter still pins CLI `0.4.289`. The provider rejected that pin
with a requirement for `antioch-sim>=0.5.0` during the December 14 preflight.
This procedure uses the current native CLI directly; it does not migrate the
adapter, its S3 collection contract or the separately pinned XR1 runtime.
Neither a terms attestation nor a different engine tag upgrades those clients.

Use an installed NPA development environment, Git, `uv`, FFmpeg and FFprobe.
Review the [Antioch terms](https://antioch.com/terms) for this exact CLI/service
use under your controlling agreement before installing or running the vendor
software. Configure your own authorized account through the supported credential
store or native login before this procedure, and use owned hosted simulation capacity.
No Nebius training allocation or S3 bucket is required for this direct recording.

## Prepare outside the checkout

Run these commands in a dedicated Bash session from the repository root.
The private root contains separate
tool, project and evidence directories; only the project is sent for building.

```bash
set -euo pipefail
umask 077
mkdir -p "${XDG_STATE_HOME:-$HOME/.local/state}"
CAPTURE_ROOT="$(mktemp -d "${XDG_STATE_HOME:-$HOME/.local/state}/npa-antioch-capture.XXXXXXXX")"
export CAPTURE_ROOT
export CAPTURE_PROJECT="$CAPTURE_ROOT/project"
mkdir "$CAPTURE_PROJECT"
git archive HEAD:npa/examples/antioch-warehouse-spot | tar -x -C "$CAPTURE_PROJECT"
uv venv --python 3.12 "$CAPTURE_ROOT/tools"
uv pip install --python "$CAPTURE_ROOT/tools/bin/python" 'antioch-sim==0.5.748'
export PATH="$CAPTURE_ROOT/tools/bin:$PATH"
```

Apply only the two runtime adaptations used for the measured capture. Keep the
generated project identity private and reuse this same directory for recovery.

```bash
npa/.venv/bin/python - <<'PY'
import os
from pathlib import Path
import uuid
import yaml

project = Path(os.environ["CAPTURE_PROJECT"])
manifest = project / "antioch.yaml"
settings = yaml.safe_load(manifest.read_text())
settings.update(schema_version=6, id="npa-capture-" + uuid.uuid4().hex)
manifest.write_text(yaml.safe_dump(settings, sort_keys=False))
dockerfile = project / "Dockerfile"
old = "FROM antioch-engine/isaac-sim-6.0.1:0.4.289"
new = "FROM antioch-engine/isaac-sim-6.0.1:0.5.748"
source = dockerfile.read_text()
assert old in source, "Source pin changed; review compatibility before proceeding"
dockerfile.write_text(source.replace(old, new, 1))
identity = Path(os.environ["CAPTURE_ROOT"]) / "invocation-id"
identity.write_text(uuid.uuid4().hex)
PY
```

The Python scenario source is unchanged. The checked-in adapter and image pins
are unchanged too; these adaptations belong only to the private project copy.

## Authenticate, submit and collect

Select the intended supported Antioch deployment profile explicitly. The trial
used `prod`; use another profile only with its own authorization and qualification.
The wrapper resolves `ANTIOCH_TOKEN` from secret injection or the supported NPA
credential store, then passes it only to the local CLI child. With neither, an
existing native browser login is used. It does not start interactive login.

```bash
export ANTIOCH_ENV=prod
capture() {
  npa/.venv/bin/python -m npa.workflows.xr1_antioch.operator antioch \
    --antioch-project "$CAPTURE_PROJECT" -- "$@"
}
test "$(capture --version)" = 'antioch 0.5.748'
capture auth whoami --json > "$CAPTURE_ROOT/auth.json"
capture scenario collect warehouse_spot_patrol \
  --set seconds=8.0 --set speed=0.8 --set width=1280 --json \
  > "$CAPTURE_ROOT/selection.json"
capture scenario run warehouse_spot_patrol \
  --set seconds=8.0 --set speed=0.8 --set width=1280 \
  --invocation-id "$(cat "$CAPTURE_ROOT/invocation-id")" --detach --json \
  > "$CAPTURE_ROOT/submission.json"
CAPTURE_RUN_ID="$(npa/.venv/bin/python -c \
  'import json, sys; print(json.load(open(sys.argv[1]))[0]["scenario_run_id"])' \
  "$CAPTURE_ROOT/submission.json")"
export CAPTURE_RUN_ID
```

Keep the submission receipt and repeat
`capture scenario show "$CAPTURE_RUN_ID" --json > "$CAPTURE_ROOT/status.json"`
to observe that exact run. If submission was interrupted, reconcile the
saved invocation through `scenario list --invocation-id` before retrying; never
create a new invocation merely because a response was lost.
For recovery, restore the original private root, project and tool paths and the
`capture` function; do not repeat preparation or generate a replacement project ID.

Wait for `phase=completed`, `outcome=passed` and all seven named checks passing.
Validate the saved status and retain its session identity for ownership checks
and eventual release before collecting the native recording and measurements:

```bash
CAPTURE_SESSION_ID="$(npa/.venv/bin/python - "$CAPTURE_ROOT/status.json" <<'PY'
import json
import sys

status = json.load(open(sys.argv[1]))
assert status["phase"] == "completed" and status["outcome"] == "passed"
checks = status["results"]["checks"]
assert len(checks) == 7 and all(check["passed"] is True for check in checks)
assert status["session_id"]
print(status["session_id"])
PY
)"
: "${CAPTURE_SESSION_ID:?Completed capture and passing checks are required}"
export CAPTURE_SESSION_ID
capture scenario download "$CAPTURE_RUN_ID" \
  --artifact warehouse_spot --artifact measurements \
  --output "$CAPTURE_ROOT/artifacts" --json > "$CAPTURE_ROOT/download.json"
ffmpeg -v error -i "$CAPTURE_ROOT/artifacts/warehouse_spot.mp4" \
  -map 0:v:0 -c copy -movflags +faststart "$CAPTURE_ROOT/playback.mp4"
ffmpeg -v error -err_detect explode -i "$CAPTURE_ROOT/playback.mp4" -f null -
ffprobe -v error -count_frames -show_streams -of json "$CAPTURE_ROOT/playback.mp4" \
  > "$CAPTURE_ROOT/video.json"
```

Verify 200 decoded frames, 1280 × 720, 25 FPS and eight seconds. Inspect the actual
video and `measurements.json`: require advancing camera timestamps, nonblank
frames, finite upright motion and measured displacement. An upload alone is not
simulation proof. Keep both the original and playback hashes; remuxing changes
the container hash while preserving the encoded frames.

For the second camera angle, use a new saved invocation and `--set view=overview`
after the first run completes. Pass its exact owned `session_id` through
`--session` to reuse the allocation. Keep separate receipts and artifact directories.
Do not reuse an invocation for different parameters.

Before releasing the session, verify its current project identity still matches
the private manifest and every run on that session is terminal. If ownership
changed, stop rather than releasing another owner's session. Use
`capture session release "$CAPTURE_SESSION_ID" --json` without `--force`, then
verify `session status` reports it stopped. Retain completed run records and media.

## Keep credentials out of deliverables

Use [NPA's supported Antioch credential handling](../../../skills/workflows/antioch-workbench/SKILL.md#authentication).
Never paste a token into chat, command arguments, shell history, Dockerfiles,
`antioch.yaml`, `--set`, `session --env`, workflow YAML or recordings. Keep browser
auth stores host-local. Keep `auth.json`, tool environments, receipts, raw logs,
signed URLs and credentials outside the project/build context and outside Git.
Do not enable shell tracing or publish identity/environment dumps.

Share only inspected MP4s and sanitized measurements. Signed URLs are bearer
credentials; use an authenticated artifact destination without publishing its
upload URL. Scan the full proposed diff, history and publication text with the
repository confidentiality guard and Gitleaks before publication. Keep exact
resource coordinates and raw operational evidence in private external storage.
