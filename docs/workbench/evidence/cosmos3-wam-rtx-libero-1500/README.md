# Cosmos 3 Nano passed 465 of 500 LIBERO-10 trials on RTX

At update 1,500 the policy scored **93.0%**, up 7.2 percentage points from
[429/500 at update 1,000](../cosmos3-wam-rtx-libero-full500/README.md).
All 35 unsuccessful trials reached the 520-step limit. The eight workers
reported zero simulator or inference errors. A score of 450 reaches 90% and
451 exceeds it.

## Which tasks improved?

Each checkpoint ran once on the same 50 initial states per task, with eight
workers and one environment per worker in both runs. On 53 states
the earlier policy timed out and the later policy succeeded. On 17 the reverse
happened, for a net gain of 36. The mug-and-pudding task accounted for 13 of
those 36. The drawer task still had the most timeouts, with nine.

| Task | At 1,000 | At 1,500 | Change | Timeout to success | Success to timeout |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0. Alphabet soup and tomato sauce into basket | 48 | 50 | +2 | 2 | 0 |
| 1. Cream cheese and butter into basket | 40 | 44 | +4 | 6 | 2 |
| 2. Turn on stove and place moka pot on it | 46 | 48 | +2 | 4 | 2 |
| 3. Put bowl in bottom drawer and close it | 39 | 41 | +2 | 8 | 6 |
| 4. Place both mugs on their plates | 49 | 50 | +1 | 1 | 0 |
| 5. Book into back compartment of caddy | 46 | 45 | -1 | 0 | 1 |
| 6. Mug on plate, chocolate pudding to its right | 35 | 48 | +13 | 13 | 0 |
| 7. Alphabet soup and cream cheese into basket | 46 | 50 | +4 | 4 | 0 |
| 8. Both moka pots on stove | 42 | 46 | +4 | 7 | 3 |
| 9. Put mug in microwave and close it | 38 | 43 | +5 | 8 | 3 |
| **All 500 states** | **429** | **465** | **+36** | **53** | **17** |

The pooled 95% Wilson interval is 90.4% to 94.9%. It describes these 500
episodes. Tasks share a training run, and the policy saw all ten tasks during
training. We did not repeat either full evaluation, so the observed change
includes any run-to-run variation. A single seed cannot measure variation across training runs or
predict performance on a physical robot. Even a fixed initial state can give
different outcomes on [repeat evaluations](../cosmos3-wam-rtx-libero-paired/README.md).

## What ran on the eight GPUs?

The [1x control](../cosmos3-wam-rtx-libero-phase-sampler/README.md) had a
three-task evaluation at update 1,100. The last full evaluation before this one
was at 1,000. We restored the full 1,100 checkpoint and ran 400 more optimizer
updates on eight RTX PRO 6000 Blackwell Server Edition GPUs. All eight ranks
recorded 400 consecutive finite losses. The data loader restarted at the
seeded epoch boundary because the checkpoint omits its position in the stream.

Training used seed 42, BF16, 64 samples per GPU, four accumulation steps,
global batch 2,048, learning rate 0.00005, 500 warmup steps and a 16,000-step
cycle. The scheduler resumed at 1,100 and finished at 1,500. The warmup
did not restart. We reloaded the saved policy, verified all 36 checkpoint files and
copied the nine model files to a separate directory on the same host.

Each worker ran one simulator environment with seed 42, front and wrist
views at 256 pixels, 16 actions per query, 30 denoising steps, guidance 1.0
and 20 Hz. The evaluator used frame-relative 10D actions, 6D rotation,
`quantile_rot` normalization and the `zero_one` gripper mapping.
[Source revisions, checkpoint hashes and timings](results.json) ·
[Runtime and storage budget](../../cookbooks/cosmos3-wam-rtx-first-rollout.md#budget-for-the-continuation-and-evaluation)

## Recount the 500 trials on CPU

From the repository root, use Python 3.10 or later. No GPU or model download
is required.

```bash
python3 npa/workflows/workbench/cosmos3-wam-slurm/recount.py \
  --csv docs/workbench/evidence/cosmos3-wam-rtx-libero-1500/trials.csv
```

Expect 500 valid trials, 465 successes, 35 timeouts and
`threshold_exceeded` set to `true`. The [CSV](trials.csv) records one
outcome and step count for every task and state. The native worker summaries
supplied the error checks. For your own run, [check those summaries against
the aggregate](../../../../npa/workflows/workbench/cosmos3-wam-slurm/README.md#recount-a-score-on-cpu).
