# Antioch shelf-picking trial: results and the native NPA path

The recorded shelf-picking prototype completed data generation, small-model
training, checkpoint recovery and candidate review. Its candidate was rejected:
the GPU run achieved 100.0% target-success proxy on the test set and 73.3% on the
stress set, below the fixed 90% stress threshold. These are synthetic numeric
geometry measurements, not robot pick rates or physical simulation results.

The [machine-readable results](../evidence/antioch-shelf-proxy.json) retain the
run dates, split sizes, gate failures, recovery scope and artifact hashes without
live infrastructure coordinates. They are a historical evidence summary, not
an executable workflow or an independently attested benchmark.

## Results

![Recorded synthetic endpoint success and rejected gates](../evidence/antioch-shelf-proxy.svg)

| Measurement | B200 trial, December 5 | Portable CPU rehearsal, December 12 |
| --- | ---: | ---: |
| Test cases | 2,000 | 2,000 |
| Baseline test success proxy | 84.45% | 84.45% |
| Learned test success proxy | 100.0% | 100.0% |
| Stress cases | 1,000 | 1,000 |
| Baseline stress success proxy | 27.5% | 27.5% |
| Learned stress success proxy | 73.3% | 73.4% |
| Control and resumed training state match | Exact, including CPU/CUDA RNG | Exact, including CPU RNG |
| Checkpoint Object Storage upload/download | Verified by SHA-256 | Not exercised; local copy only |
| Promotion | Rejected | Rejected |

The dataset contained 7,200 training, 800 validation, 2,000 test and 1,000 stress
rows. Site, SKU-family and source-episode groups were disjoint across splits.
Training ran 80 epochs and 1,200 optimizer steps with seed 17. A separate
process resumed an epoch-8 checkpoint and matched the uninterrupted control's
model, optimizer, RNG, selected weights, selected epoch and update count.

The proxy counts a successful endpoint when TCP XYZ error is at most 20 mm,
jaw error is at most 10 mm, and the endpoint satisfies geometric clearance.
The gate also requires at least 80% success per covered packaging/lighting
slice, at least 20 cases per slice, no more than 1% clearance violations,
at most two percentage points of regression against the baseline, and verified
Object Storage recovery. The GPU candidate failed stress success and its worst
stress slice. The CPU rehearsal also lacked Object Storage recovery evidence.

## Choose the native NPA workflow

For the current native warehouse MP4 capture, follow the
[tested direct-CLI procedure](antioch-native-capture.md). It uses Antioch
`0.5.748` with a private schema-6 project copy. The Workbench adapter below
still pins `0.4.289`; Antioch rejected that pin during the December 14 preflight.
The direct capture does not upgrade the adapter or implement shelf picking.

Any NPA user with the required Antioch permissions can use their own account
from their own client. There is no dependency on a particular development host.
GPU training additionally requires an owned allocation, writable storage and
the configured control-plane service. Antioch access alone does not grant those
resources. Keep credentials in each user's supported private configuration.

The historical fixture used a standalone Workflows SDK and a small numeric
calibration model. Its source bundle is separate from NPA, and its command line
and SDK pin are not the native adapter contract. This guide does not add a new
`npa` command, import that SDK into NPA, or claim the fixture is a shipped native
shelf-picking workflow.

For the next trial, use the maintained [Antioch partner catalog](../../../workflows/partners/antioch/README.md):

1. **Validate access.** Follow the [adapter setup](../antioch.md), including
   explicit scoped terms acceptance, Antioch health and S3 preflight. Use your
   own Antioch project, credentials and unique output prefix.
2. **Choose data collection and training.** The
   [ACT workflow](../../../workflows/partners/antioch/antioch-offline-policy-train.yaml)
   collects through the deployed adapter, waits for the immutable dataset and
   completion marker, then trains a LeRobot policy. Its default cartpole suite
   and one optimizer step test the data/checkpoint handoff; replace them with
   your qualified robot project, suite and training configuration for a task trial.
3. **Inspect before execution.** From the repository root:

   ```bash
   npa workbench workflow validate-spec workflows/partners/antioch/antioch-offline-policy-train.yaml --json
   npa workbench workflow plan-spec workflows/partners/antioch/antioch-offline-policy-train.yaml --run-id preview --json
   ```

   Validation and planning do not launch jobs or demonstrate learned performance.
   Before actual submission, configure your private project archive, bucket,
   adapter endpoint, owned compute and trainer image as described in the catalog.
4. **Evaluate the trained robot policy.** For a fuller collection, fine-tuning
   and paired held-out evaluation recipe, follow the
   [XR1 runbook](xr1-antioch.md). Its training YAML covers training and checkpoint
   publication; collection, transfer and evaluation remain explicit operator steps.
5. **Inspect actual simulation output.** Use the
   [warehouse capture example](../../../npa/examples/antioch-warehouse-spot/README.md)
   for native video and physical-state evidence, or the XR1 runbook for policy
   camera recordings. The warehouse example uses an existing locomotion policy;
   it is not shelf-picking or a training benchmark.

## What the recorded visualization proves

The fixture visualization reconstructs shelf planes, boxes and endpoint markers
from saved numeric rows and the saved B200-trained weights. Re-evaluation on CPU
reproduced the recorded test and stress success rates. It shows passing cases,
position misses, clearance failures and all 1,000 stress errors. Its X-Z scene
views omit Y and jaw dimensions, which remain part of the success calculation.

There were no camera frames, robot trajectories, contact dynamics, Isaac runs,
rendered scene generation, robot policy training, visual grading or deployment in that
fixture. Single-GPU checkpoint equivalence does not qualify distributed recovery
or intermittent interconnect faults. The portable rehearsal was executed on one
client; a second user's sign-in was not tested. Those boundaries remain visible
even though hosted data generation and review themselves succeeded.

A failed stress slice requests fresh development episodes, a new dataset
revision and an independent promotion holdout. Do not train on the failed
promotion rows or lower the gate to promote the current candidate.
