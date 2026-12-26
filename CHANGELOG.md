# Changelog

Releases are git tags `vX.Y.Z` matching `npa/pyproject.toml`; artifacts are
built and attached by `.github/workflows/release.yml`. See `docs/releasing.md`
for the release process. Entries accumulate under "Unreleased" and move under
a versioned heading when a release is cut.

## Unreleased

### Detection training reads images per batch

- The detection-training loader reads images and annotations from the LanceDB
  view one batch at a time instead of loading the whole view into memory before
  the first step. Samples, labels and shuffling are unchanged.
- The view's storage must stay readable, with valid credentials, for the whole
  run. A refresh during training does not change the rows that the run reads.

### Provider-reported VLM observable support

- Require every real hosted or self-hosted scalar VLM verdict to return a
  nonempty `provider_observable_support` array of nonblank strings. Retain its
  exact decoded text and order in direct, paired, loop, benchmark, and
  promotion evidence; stub and score-override paths never fabricate it.
- Treat the field as provider-authored text, not verified pixel grounding.
  Superseded three-field parser evidence now requires reevaluation and receives
  the stable `provider_parser_obsolete` promotion diagnostic.
- The additional required judge output changes every real judge prompt and its
  hash. Rubric thresholds, benchmark choices, and terminal-evidence acceptance
  calibrated with the earlier three-field prompt are stale and must be
  recalibrated before they are reused.
### Sim2Real verdict and promotion proofs require JSON booleans

- Legacy BYO evaluation and VLM payloads must encode `success` as a literal JSON
  boolean; strings, numbers, null, and containers fail before normalized reports,
  training, or promotion artifacts are created.
- Real-checkpoint promotion now applies the same literal contract to
  `loaded_for_inference`, `stock_or_scripted_policy`, and `exact_digest_match`.
  BYO producers that emitted `0`/`1` or `"true"`/`"false"` must migrate to JSON
  `true`/`false`.
### Paired VLM judge shared-failure boundary

- Reject the exact MiniCPM-V-4_5 plus gemma-3-27b-it `compare-judges` pair
  before input or credential work. A retained six-attack calibration found
  shared false-pass modes in three of six retained adversarial families; the
  sanitized evidence index is
  `docs/workbench/evidence/vlm-paired-shared-failure-calibration-20261101/`.
  The default MiniMax plus MiniCPM,
  scheduled MiniMax plus Gemma, and unrelated compatible pairs remain valid.
- Treat the rule as a precaution for one measured pair. The 36 profile calls
  used a legacy probe schema within a 132-attempt investigation, not the
  current strict paired-response contract, so they do not qualify an accepted
  model pair or establish protection from unseen in-image instructions.

### cuRobo image dependency closure

- Lock the full system setuptools seed independently to the runtime's 84.0.0
  wheel, preserving its Unicode-normalized manifest exclusions. Replace it in
  the original apt layer, without changing the shared installer's limited donor
  files or treating the source correction as rebuilt-image qualification.
- A source-identified pip derivative repairs its separately vendored libraries;
  an isolated builder and same-layer seed-wheel replacement retain real service
  bootstrap without exporting the old installer bytes. Two hash-pinned OpenSSL
  security binaries and their corresponding sources supplement the unchanged
  distro snapshot. Rebuilt-image security and source-closure gates remain open
  until verified against the actual artifact.
- The image pins urllib3's streamed-response and HTTPS-proxy fixes and refreshes
  the lock against current NPA dependencies. The final build checks dependency
  compatibility after installing NPA; planner and numerical-library pins remain
  unchanged. These source repairs do not qualify a rebuilt image for release.

### cuRobo single-mode benchmark validation

- The independent audit accepts complete kinematic-only or dynamics-only
  benchmark populations. Requested modes are explicit, missing or extra cells
  still fail, and all frozen per-mode acceptance thresholds remain unchanged.

### Distinct known-count frame sampling

- Keep `sequence` as uniform full-span sampling and make `keyframes` allocate
  half its budget to the final 10% or a wider unique terminal window. This is
  deterministic temporal stratification, not pixel-aware event detection.
  Short sources return every frame; unknown-count video fallback is unchanged.
- Preserve the original six-call hosted negative result: neither strategy
  improved the declared labels, and one rationale hallucinated absent objects.
  This result remains a failed model-improvement gate, separately from the
  sampler's deterministic source/provenance contract.

### VLM sampling evidence validation

- Validate declared sampling metadata even when a retained request manifest
  carries the legacy v1 schema label. Historical v1 evidence without a sampling
  member remains compatible.

### VLM sample frame-count disclosure

- State that the packaged benchmark's four color-swatch rollouts are
  single-frame 2x2 inputs, while its omitted-terminal control is a separate
  three-frame 4x2 sequence. These fixtures and their caller labels remain
  wiring-only evidence and do not validate the named physical tasks.

### Breaking: authoritative Kubernetes GPU product aliases

- Existing-capacity preflight now treats `nvidia.com/gpu.product` as
  authoritative for explicit accelerator aliases, including H100 and B200.
  A conflicting provider nickname no longer admits an unqualified product.
  H100 PCIe/NVL and HGX-B200 product spellings are not implicitly aliases;
  previously schedulable submissions can now fail preflight. See the
  [accepted spellings and qualification procedure](docs/orchestration/skypilot-setup.md#authoritative-gpu-product-aliases)
  before migrating cluster labels or requesting an additional SKU.

### SeedVR2 clean runtime and full bootstrap seed

- Pin the full system setuptools seed to 84.0.0, separately from pip's limited
  `pkg_resources` donor. Verify the wheel before replacing Ubuntu's seed in the
  same image layer, and reject old or modified seed path files. This fixes the
  seed's Unicode-normalization exclusion mismatch without changing the model
  environment or treating historical images as repaired.
- Export the repaired runtime producer into one clean-root layer and explicitly
  retain its NVIDIA/NPA environment, non-root launch, cache volume and health
  contract. Add source-bound clean-root qualification alongside the unchanged
  complete-layer payload scan; source checks do not qualify new image bytes.

### VLM benchmarks distinguish outcome from agency

- A packaged `isaac-agency` calibration pairs one true elevated-object claim
  with one false grasp-and-lift claim on the same six exact stylized frames.
  Its optional structural preflight validates frame hashes, complete
  claim-specific color masks, signed motion, and actor separation before any
  evaluator activity, then reuses the exact selected frames and metadata-derived
  task for real-backend scoring without changing stub or fixture-score behavior.
- **Breaking dataset contract:** all benchmark manifests, including calls to
  `load_benchmark_dataset`, now require both expected-label classes and unique
  resolved item IDs before frame selection. Single-class manifests are rejected;
  add independently justified positive and negative cases rather than inventing
  labels to satisfy the validator. Direct dataset loading still rejects an empty
  path; only benchmark/CLI default selection uses the packaged illustrative sample.
  Reports add specificity and balanced accuracy,
  and rank configurations by balanced accuracy before existing tie-breakers.

### Audit-only rich visual review

- Add `vlm-eval review-visual` and its SDK surface. Private records separate
  visible task evidence, fidelity, reviewability, subjective impressiveness,
  and unverified usefulness. Counterbalanced comparisons retain disagreement;
  exact requests and responses survive parser failures. These records never
  change the completion score or gate. Historical hosted failures are retained.

### Self-hosted VLM scores reject invalid literal verdicts

- Self-hosted verdicts require boolean success, finite numeric scores in [0, 1],
  and nonempty string rationale. Invalid values fail before scoring; completion
  rejection remains enforced. Valid scores are rounded without legacy repair.
- Retained self-hosted parser-v1 reports no longer pass the current promotion
  contract, even with valid literal fields. Preserve them as history and obtain
  newly evaluated evidence; do not relabel an old parser tag as new execution.

### VLM evaluation discloses served-model identity enforcement

- Single results, loop rows, and benchmark cases report requested and returned
  model identities and whether the shared hosted profile enforced exact equality.
  All current hosted profiles enforce equality; self-hosted and synthetic
  evaluations do not claim that check.

### VLM gates reject incomplete self-hosted completions

- Both real VLM-eval backends require exact `finish_reason="stop"` before
  parsing a verdict. Truncated, filtered, aborted, tool-call, or metadata-missing
  responses fail closed even when they contain valid-looking JSON.

### Paired VLM output contract

- Paired judge requests explicitly require bare JSON, with the same instruction
  and evidence binding for both models. Fenced responses remain retained errors;
  this paired-only output instruction does not alter scalar prompts, parsers,
  rubrics, or score thresholds.

### Open3D recordings verify persisted geometry inputs

- Visualization rejects changed meshes, fused clouds, pose graphs, manifests,
  and registration results before rendering. Verified input hashes accompany
  each recording. Regenerate older reconstruction reports with `reconstruct`
  if they lack the upstream registration-result hash.
- Distance filtering remains a sampling-based operation: it can remove correct
  but sparsely observed surfaces. Disabling it does not disable density trimming.
  Native failures retain their private working files and diagnostic log.

### BYOF images no longer retain generated SSH host keys

- The generic BYOF builder removes host keys generated by `openssh-server`
  during the same image layer that installs the package. Later filesystem
  deletion no longer leaves private keys recoverable from an ancestor layer;
  clean containers continue to generate independent host keys when SSH starts.

### VLM image preferences are blinded and order-balanced

- New `vlm-eval compare-preference` API-only audit mode normalizes one matched
  image pair, hides source roles behind neutral A/B labels, and submits both
  orders without retries. Its private `vlm_preference_comparison.json` retains
  exact requests, provider provenance, strict structured verdicts, and typed
  errors. Errors, unresolved or low-confidence output, and order disagreement
  require escalation; even consistent preference does not establish geometry
  accuracy, physical validity, robot safety, or content blinding. The lexical
  screen case-folds and checks only the substrings `baseline` and `candidate`;
  synonyms and content-linked disclosures can pass. Requests leave the
  provider response length uncapped rather than imposing a hidden token budget.

### VLM benchmarks expose calibration failures

- `vlm-eval benchmark` reports an explicit 2x2 confusion matrix, false-positive
  and false-negative rates, and ordered IDs for every false-positive and
  false-negative example under each model/rubric/threshold configuration.
  Reports carry schema `npa_vlm_eval_benchmark_report_v2`; historical
  unversioned reports remain interpretable as v1 and can be recomputed from
  their complete per-item results. Duplicate benchmark item IDs are rejected so
  each failure ID resolves unambiguously.
- F1 now uses exact counts before rounding, avoiding intermediate rounding
  errors and returning zero for defined all-error cases. It remains null when
  there are neither labeled nor predicted positives.

### Paired VLM reviews preserve disagreement

- New `vlm-eval compare-judges` API-only audit mode sends one immutable prompt
  and normalized frame set to two explicitly distinct hosted models. Its
  `vlm_judge_disagreement.json` artifact retains both complete outcomes or typed
  errors, never averages scores, and requires escalation on disagreement or
  judge error. Markdown-fenced output is retained as a typed error rather than
  repaired. The report is explicitly audit-only and does not qualify either
  model, defend against in-image instructions, prove a critical defect absent,
  or establish physical correctness or safety.

### VLM result artifacts use a backend-neutral filename

- New `vlm-eval run` directory and object-prefix outputs are named
  `vlm_eval.json`; the payload's `backend` and provider evidence distinguish
  hosted/self-hosted inference from fixture scoring. Shipped workflow
  declarations use the same canonical name. Data-factory and artifact-summary
  readers still accept historical `vlm_eval_stub.json` bundles as a read-only
  fallback.
- External consumers must prefer the canonical file and fall back only when it
  is absent; malformed canonical results never select a legacy score. Explicit
  `.json` output paths remain unchanged. See the
  [migration instructions](docs/workbench/cookbooks/vlm-eval-loop-runbook.md#outputs).
- VLM promotion validates schema-v2 sampling against retained frame metadata.
  Invalid evidence keeps its existing public reason and adds `evidence_reason`
  diagnostics; frame hash format checks do not claim to verify image bytes.
- Promotion now requires a completed, non-refused, strictly typed VLM verdict
  for either backend. Truncated, filtered, duplicate-key, and coerced self-hosted
  results remain readable through the legacy parser but cannot promote.

### Kimi-K3 direct-output requests preserve a visible answer

- Token Factory and hosted VLM evaluation now share one model request profile.
  Kimi-K3 defaults to its documented low reasoning effort and omits the ordinary
  temperature field. Hosted VLM evaluation retains constrained JSON, requires
  exact returned-model identity, and imposes no output-token cap. Existing
  Lightning and MiniMax request settings and self-hosted behavior remain unchanged.
  Unregistered hosted model IDs now also require an exact returned identity;
  aliases that resolve to a different model fail before producing a verdict.

### Default VLM rubric requires visible terminal evidence

- Instruct judges to assign zero when the requested terminal state is missing
  or ambiguous, with no partial-progress credit. Verdicts remain score-derived;
  the rubric is not an independent visual validator.
- Add a wiring-only missing-terminal benchmark case and a separate live lane
  for frozen real complete, truncated, ambiguous, and blank controls. The live
  lane rejects changed pixels, false passes, and any nonzero negative-control
  score while retaining successful responses privately for rationale review.
- Interleave ordinal frame anchors in real requests and ask for factual,
  image-grounded rationales without invented times or hidden outcomes. Preserve
  original source-frame labels, rubric, model profiles and score-gate semantics.
- Migration: pre-ordinal retained results no longer satisfy the current prompt
  contract. Promotion rejects them with `evidence_reason: digest_mismatch`;
  evaluate again before promotion rather than rewriting historical hashes.

### LeRobot feedback control mode requires a JSON boolean

- `POST /feedback/train-step` accepts `control: true` or `control: false`;
  omitting `control` still defaults to false. Strings (including `"true"`),
  numbers, and null now return HTTP 400 before any policy update or output
  directory creation. External clients must send a JSON boolean. Update-result
  decoding enforces the same contract instead of coercing truthy values.

### LeRobot feedback scores require JSON numbers

- `POST /feedback/train-step`, `lerobot policy_container feedback-step`, and
  in-process Sim2Real feedback now share the same literal score contract.
  Scores must be finite JSON numbers from 0 through 1; booleans, numeric strings,
  null, containers, and out-of-range values fail before policy-update artifacts
  are created. External clients that sent values such as `"0.7"` must send `0.7`.

### Token Factory captions expose thinking control

- `token-factory caption` accepts `--thinking/--no-thinking` and the SDK accepts
  `thinking=True|False`. Omitting the option preserves existing model defaults;
  explicit overrides use verified Lightning/MiniMax template fields and a
  generic `thinking` field for other selected models. Known `reasoning_effort`
  profiles, including Kimi-K3, reject a boolean thinking override before inference;
  their omitted-option defaults remain unchanged. Reasoning-only responses
  still fail closed and now point default callers to `--no-thinking`.

### Token Factory captions expose unavailable images

- Caption requests now ask the hosted vision model for the exact
  `NO IMAGE RECEIVED.` sentinel when pixels are unavailable. An exact
  whole-answer match is retained as `image_unavailable`, makes the aggregate
  artifact fail, and exits nonzero after writing it. Later images are still
  attempted once; dry runs emit the failed result without writing.
- Closed whole-answer matching now tolerates an omitted final period and nested
  matching pairs of Markdown emphasis, ASCII quotes, or smart quotes. It still
  rejects longer answers, mismatched or code wrappers, punctuation outside the
  wrappers, other punctuation, and paraphrases. The composed hosted panel also
  observed MiniMax's periodless sentinel for a valid blank PNG; wrapped, nested
  and emphasis variants remain deterministic local controls.

### Studio videos accept S3 output paths

- `preview` and `final` accept `--output-path` for an exact S3 MP4 destination,
  with optional `--storage-project` selecting external NPA credentials. Local
  caches and renders are retained; a full readback verifies the uploaded bytes.
  Generic Python video tools share `npa.video_output.write_video_output`.

### Studio film reviews expose illustrative cues

- Film-review reports now list accepted `illustrative_cues` in assessment order,
  alongside problem and pending cues. The field is audit metadata only:
  illustrative judgments remain reviewed and non-failing under `--strict`.

### Workflow image preflight verifies the actual pull authority

- Kubernetes image checks now require a probe in the selected context and
  namespace, using the workflow's ServiceAccount, pull Secrets and placement.
  Host registry access alone no longer proves that a workload can pull.
- `preflight-images` rejects an unresolved execution target. Select `--infra`
  or declare the workflow resource cloud so it can verify the correct authority.
- `--image-pull-secret` applies to bootstrap capability probes, as described in
  its help. To configure workflow pulls, declare `imagePullSecrets` in the task's
  Kubernetes Pod configuration or on its selected ServiceAccount.

### GPU routing selects on workload, not just on the GPU

- SONIC image resolution now intersects the GPU target with the workload. Each
  variant in `sonic_image_manifest.json` declares the pipeline stages it serves,
  so a fine-tune or train request on a datacenter-Blackwell target fails with the
  capability gap named instead of silently resolving `npa-sonic-mujoco`, whose
  published variant serves MuJoCo evaluation only.
- ONNX container evaluation selects the `isaac-render` workload, including
  explicit manifest variants. The separate MuJoCo checkpoint evaluator remains
  available. Datacenter Blackwell labels no longer select workstation images or
  accelerators, and custom workflow images can bypass unavailable default images.
- Offline extension architecture measurement rejects truncated and malformed
  fatbinary containers before their headers can satisfy `--require`.
- Isaac Lab's RT-core requirement now applies to rendering rather than to every
  submit. Headless state-based training may target H100/H200/B200; a task id that
  declares camera or rendered observations is still restricted to L40S and
  RTX PRO 6000, as is `isaac-lab deploy`. GPU classification moved to the
  tool-neutral `npa.workbench.gpu_classes`, with per-tool policy in
  `npa.workbench.sonic.routing` and the new `npa.workbench.isaac_lab.routing`.

- Agent artifact loading now requires a discovered `run_id`/`run_ref` inventory
  context with every S3 URI. URI-only requests return structured error
  `npa.agent.api_error/v1` (`run_id_required_for_s3_uri`) instead of reading an
  arbitrary object.

### BYOF images no longer retain generated SSH host keys

- The generic BYOF builder removes host keys generated by `openssh-server`
  during the same image layer that installs the package. Later filesystem
  deletion no longer leaves private keys recoverable from an ancestor layer;
  clean containers continue to generate independent host keys when SSH starts.

### PAIDF evaluator images match the workflow CLI contract

- The Cosmos Evaluator image advances additively to an r2 tag containing the
  deterministic `--attribute-sample-policy` option already rendered by PAIDF's
  ranking and holdout evaluator stages. This prevents a real workflow from
  reaching evaluation and failing at CLI argument parsing.

### PAIDF supports reproducible appearance sampling

- Cosmos3 PAIDF runs can use an appearance seed independent of the run ID for
  controlled comparisons. The coherent sampler now also includes a low-key,
  neutral-gray matte profile suited to wrist-mounted manipulation footage. Reused
  attributes are de-duplicated before evaluator question generation so a
  multiple-choice check cannot contain indistinguishable answer letters. Gray
  backgrounds use one illumination-independent label instead of ambiguous
  light-gray versus dark-gray alternatives.

### PAIDF can condition augmentation on segmentation, not just edges

Cosmos Transfer 2.5 accepts four control modalities and NPA only ever used two.
`_spec_for_input_video` rewrote any request outside `edge`/`vis` to `edge` silently,
on the stated grounds that `depth`/`seg` need a precomputed control file — untrue of
the pinned revision, where `SegConfig.control_path` and `DepthConfig.control_path`
are optional and upstream computes the control from the input clip
(GroundingDINO-base + SAM2 for `seg`, VideoDepthAnything for `depth`). So an
operator asking for segmentation conditioning got an edge render and no signal.

- **`--var augment_control=seg|depth|vis|edge`** now selects the real modality, and
  an unsupported one fails before the GPU is held instead of becoming `edge`.
  `edge` preserves every texture edge, which fights a prompt that restyles a
  surface; `seg` preserves class boundaries only, so a region keeps its shape and
  motion while the prompt changes what it is made of.
- **Region masks**: `augment_mask_prompt` has SAM2 segment a region from text, or
  `augment_mask_asset_uri` supplies a precomputed binary spatiotemporal mask video,
  and the control then applies only inside it (mutually exclusive, as upstream).
  `augment_control_prompt` names what `seg` should segment;
  `augment_control_asset_uri` substitutes a precomputed control video, failing when
  the named asset is absent rather than reverting to on-the-fly. An out-of-range
  `augment_control_weight` also fails at submit: upstream bounds it `0.0`–`1.0` and
  would otherwise raise the pydantic error after the accelerator is held.
- **The conditioning is now reviewable**, not discarded with the container: the
  control map and mask publish to `config.augment_control_uri`
  (`cosmos_control/<clip>/control_<modality>.mp4`, `mask_<modality>.mp4`, plus
  extracted frames), Rerun logs them as `control/<clip>/*` beside
  `augmented/<clip>`, and the augment manifest records `control`,
  `control_weight`, `control_prompt`, `mask_prompt`, and `control_uris`. That prefix
  is a **sibling** of `cosmos_augmented/`, never a child: `cosmos_evaluator` counts
  every child directory of the augment prefix as a variant and falls back to the
  alphabetically first PNG inside one, so a nested `control/` would hand the
  attribute-verify VLM a segmentation map instead of the frame it must grade.
- **Fixes an output-selection bug the mask support exposed**: the generated video
  was picked as the largest mp4 whose name lacked `control`, so upstream's
  `<name>_mask_<key>.mp4` was a candidate — and a full-frame binary mask can
  outweigh a short render.
- An `edge` run publishes exactly the artifact set it did before.

### PAIDF augment scales across nodes, not just GPUs

The Physical AI Data Factory multiplied scenario variants across the GPUs of **one**
augment pod, so the fan-out was capped by a single node. The variants are independent
diffusions, so they now shard across a gang-scheduled block as well.

- **`--var augment_nodes=N`** gang-schedules N augment pods
  (`resources.gpu.num_nodes: "{{config.augment_nodes}}"`, default `1`). Concurrent
  renders = `augment_nodes` × GPUs per node.
- **`num_nodes` accepts a `{{config.*}}` token** on any resource profile, resolved
  against the `--var`-merged config, so a shipped blueprint's block size is a submit
  decision instead of a file edit. Bounds and error text are unchanged.
- **`deployIfAbsent` sizes the cluster to the gang**: a profile asking for more nodes
  than the cluster has does not fail, it sits `PENDING`, so the provisioner now takes
  `num_nodes` as the GPU-node floor.
- **The augment stage shards and rejoins.** SkyPilot runs the same command in every
  pod, so node `k` of `N` renders variants `k, k+N, …` on node-local GPUs, publishes
  its clip dirs under global variant indices, and writes
  `cosmos_augmented/manifest-rank-<k>.json`; rank 0 waits for every shard and merges
  them into the usual `manifest.json` (ordered by variant index, plus `node_count`
  and per-rank `shards`). A rank that never reports fails the stage by name rather
  than publishing an understated fan-out. The join carries no default deadline — a
  sibling's remaining work is however long its diffusions take, and SkyPilot already
  fails the task when a node's process dies; `NPA_COSMOS_SHARD_JOIN_TIMEOUT_S` opts
  into one. Shard manifests are objects at the augment
  prefix root, because every consumer counts a *subdirectory* there as a variant.
  With one node nothing is written that was not written before.

### Retiring the raw SkyPilot task catalog (36 → 0 templates (of the 36; two arrived mid-sweep from #234/#235))

`npa.workflow/v0.0.1` specs are becoming the only workflow authoring surface.
SkyPilot remains the execution engine, and `npa workbench workflow submit` still
accepts a customer's own SkyPilot YAML — what is going away is the shipped catalog
under `npa/src/npa/workflows/skypilot/`.

- **Retired 23 templates**, each only after its spec reached a terminal `SUCCEEDED` on
  real infrastructure (run ids in `EVIDENCE.md` §R2–R6, §R10, §R22): `cosmos3-reason.yaml`,
  `isaac-lab-rl-sweep.yaml`, `sonic-export.yaml`, `sonic-eval.yaml`,
  `sonic-export-eval.yaml`, `token-factory-caption.yaml`,
  `token-factory-generate.yaml`, `token-factory-cosmos-reason.yaml`,
  `vlm-eval-token-factory.yaml`, `mjlab-eval.yaml`, `retargeting.yaml`,
  `vlm-eval.yaml`, `vlm-eval-benchmark.yaml`, `sim-to-real-loop.yaml`,
  `scenario-gen-adversarial.yaml`, `sim2real-envgen-split.yaml`, `cosmos3-ea-fetch.yaml`,
  `tokenfactory-train-triage.yaml`, `tokenfactory-rollout-judge.yaml`,
  `tokenfactory-scene-to-rollout-judge.yaml`, `sim2real-actions.yaml`,
  `isaac-franka-capture-reason.yaml`, `cosmos2-transfer.yaml`,
  `sim-to-real-pipeline.yaml`, `sim-to-real-trigger.yaml`, `dataset-ingest-curate.yaml`,
  `cosmos3-text-to-image-inference.yaml`, `bdd100k-pipeline.yaml`.
  `test_skypilot_catalog_retirement.py` pins the remaining set, so the tally is
  machine-checked and a new raw template needs a deliberate edit.
- **Multi-node stages.** A resource profile can declare `num_nodes`, so a spec can ask
  for a real gang-scheduled block; previously that was only reachable through
  `npa burst submit --nodes`, outside the workflow surface. Additive: a 1-node profile
  renders exactly as before. Reference spec `workflows/testing/multi-node-probe.yaml`
  verifies one report per rank from distinct hosts.
- **`isaac-lab-cosmos-sdg-burst-smoke.yaml` relocated** to `npa/src/npa/burst/examples/`:
  it is a single-task input to `npa burst submit-yaml`, not a workflow (no plan, no stage
  graph, nothing for a `toolRef` to describe), and the template said so itself. A guardrail
  pins one-task-per-file and the survival of its `${VAR}` placeholders, and proves burst
  accepts it offline.
- **BYOF resource profiles relocated** from `npa/src/npa/workflows/skypilot/` to
  `npa/src/npa/workflows/byof/profiles/` (they are pod shapes reached through
  `byof.yaml`, not workflow templates), and the three BYOF runner scripts gained
  `--secret-env`, defaulting to the S3 credentials their profiles need for uploads —
  without which a run provisioned, trained, and then died on `NoCredentialsError`.
- **Live-matrix coverage:** the two insights specs (`insights-smoke`,
  `insights-aggregate`) gained entries and now run live — the harness seeds the two
  artifact shapes `workbench.insights.ingest_run` recognises, which is what was
  missing; and the two dataset-of-record specs, for which
  `npa.workflows.dataset_fixture` generates raw sensor records satisfying both specs'
  quality gates. Uncovered specs: 17 -> 12; matrix cases: 24 -> 31.
  `scenario-gen-smoke` needed no fixture at all — its adversary backend is
  deterministic and GPU-free. `dataset-ingest-curate` is `plan_only` for a stated
  infrastructure reason (its `register` stage needs the LanceDB workbench service,
  which is not deployed); its other four stages did pass live.
- **New test fixture:** `npa.workflows.motion_fixture` +
  `scripts/stage-sonic-motion-fixture.sh` synthesize a valid SOMA-CSV G1 motion clip
  using only the standard library, so the retargeting-backed specs are live-testable
  without NVIDIA's dual-licensed motion dataset. `retargeting.yaml`'s live case was
  previously **failing** for lack of input data.
- **New spec:** `workflows/testing/vlm-eval-token-factory.yaml` — zero-GPU VLM scoring
  through the hosted `api` backend. This is the VLM eval path that needs no vLLM
  server, and it is registered in the live matrix as a `cpu` case.
- **`outputs:` declarations corrected in eight specs (eleven stages).** A stage can
  succeed while writing its result somewhere other than the URI the spec declares —
  `vlm-eval` writes `vlm_eval_stub.json`, `mjlab eval` writes `mjlab_eval.json`, the
  Cosmos reasoner writes `scene_reasoning.json`, and several specs declared
  `report.json` / `plan.json`. `test_spec_declared_outputs.py` now compares every
  stage's declared artifact against the tool's own `*_result_uri_for()` helper.
- `npa workbench {mjlab,retargeting,token-factory,vlm-eval} workflow|status` print
  npa.workflow spec paths instead of raw SkyPilot template paths, and
  `vlm-eval workflow|status` gain a `token_factory_workflow` key. A guardrail asserts
  every advertised path is a real file.
- **User-facing behaviour changes:**
  - `npa workbench sonic export` and `npa workbench sonic eval` now accept `s3://`
    URIs for `--checkpoint`, `--onnx`, `--obs-spec`, `--action-spec`, `--config` and
    `--output`, downloading and uploading as needed (including an ONNX's
    `<name>.onnx.data` external weights). Local paths behave exactly as before.
    `sonic eval` adds an `onnx_uri` field to its result when the input was an object
    URI.
  - `npa workbench isaac-lab train` is now invoked correctly by
    `workbench.rl.policy_train`: the toolRef passed `--learning-rate`, `--batch-size`
    and `--input-path`, none of which exist on that command. Trainer hyper-parameters
    go through Isaac Lab's repeatable Hydra `--override KEY=VALUE`, `batch_size`
    becomes the real `--num-envs`, and `--input-path` becomes `--data-path`. The three
    specs that use it rename their `batch_size` config key to `num_envs`.
  - `workbench.rl.evaluate_policy` passed `--episodes`; the CLI option is
    `--num-episodes`.
  - `workbench.sonic.eval` passed `--output json`, conflating the **result path** with
    the output format, so the eval result was written to a relative `json/` directory
    inside the pod and the artifact the spec declared never appeared. It now passes
    `--output <eval_uri> --output-format json`; `sonic-eval.yaml` and
    `sonic-export-eval.yaml` gain an `eval_uri` config key.
  - `solutions.toml`'s `sonic-locomotion-finetuning` solution now submits the
    npa.workflow spec instead of the raw template.
- **`npa workbench vlm-eval loop`** — score every rollout under a prefix and write the
  aggregate `task_success_report.json` the sim-to-real loop gates on. `vlm-eval run`
  scores *one* rollout (it discovers frames recursively), so this capability existed only
  as ~80 lines of bash inside `sim-to-real-loop.yaml` and, separately, as Python inside a
  gated GPU test. The report is field-compatible with the template's, including the
  distinction that `task_success` gates on the **mean** score rather than the pass rate.
  New spec `workflows/testing/vlm-eval-loop.yaml`.
- **A self-hosted VLM stage now serves the model it calls.** `vlm_backend: self-hosted`
  makes the tool POST to localhost, and nothing in a spec started a server — the stage
  failed with `Connection refused`. The renderer gained a per-`toolRef` **run preamble**
  (the sibling of its setup hook; a background service cannot start in `setup:`, which
  SkyPilot runs in a different shell) that starts vLLM, health-checks `/health`, fails
  fast with the server log if it dies, and traps `EXIT` so no GPU-resident server leaks.
  It requires nothing of the task image: `ninja` and a CUDA compiler both come from pip,
  and the JIT-dependent sampler falls back to its pure-PyTorch equivalent.
  `config.vlm_serve_ready_seconds` (default 900 s) tunes the readiness window.
- **`detection-training train` gained `--wait` and `--label-map`** — the poll-until-done
  loop and the category map that `bdd100k-pipeline.yaml`'s template did in bash and that
  no spec could reach. `--wait` is opt-in; the BDD100K and AV night-scene specs use it, so
  their eval stages no longer race a checkpoint that does not exist yet.
- **`vlm-eval-benchmark.yaml`'s twin matched its template in name only:** it passed a
  **repo path** as `--dataset` (unresolvable in a pod) and ran the `stub` backend, so it
  never touched a VLM. Both fixed, and the repo-path class of bug is now machine-checked
  by `test_spec_paths_are_not_repo_relative.py`, which immediately found five `byof-*`
  specs doing the same thing. `resolve_byof_profile_path()` accepts a packaged profile
  **name**, so an installed wheel resolves what a checkout does.
- **`detection-training eval` gained `--discover-checkpoint` and
  `--write-canonical-metrics`**, and now fails on a non-numeric `mAP`. All three were bash
  and `jq` inside `bdd100k-pipeline.yaml`, so no spec could reach them: without discovery the
  eval stage scored the training *directory* instead of the checkpoint training wrote, and
  without the canonical write the BDD100K spec declared a `metrics.json` nothing produced.
- **`run_bdd100k_pipeline.py` renders the spec** (`--spec`, with `--yaml` kept as an alias)
  instead of injecting env vars into raw SkyPilot documents, and its `--mock-endpoints`
  validation now executes **each plan step's resolved argv** against stand-in services and
  checks the call *order* — every `POST /train` followed by `GET /status`, every `POST /eval`
  preceded by `GET /runs`. That drive immediately found two real defects: the
  `create_failure_views` toolRef passed `--table` to a command whose option is
  `--source-table` (so `curate-views` could never have run), and the eval prefixes lacked a
  trailing slash, so the declared artifact URI was
  `…/eval/bdd100k_rider_train` + `metrics.json` concatenated.
- **`workbench.sim2real_envgen.raw_shard` could never have run.** It omitted `--run-id`,
  which the module's parser requires, so every stage using it died on a usage error; three
  shipped specs referenced it. It was also handed the raw-env prefix where the module expects
  the **run root** (from which it derives `envs/raw`, `envs/train`, `envs/heldout`,
  `envs/manifest`), and the four specs using it declared a `manifest.json` that subcommand
  never writes. All fixed, plus a new `workbench.sim2real_envgen.split` toolRef.
- **New spec `sim2real-envgen-shards.yaml`** declares the shard fan-out the retired template
  drove from a Kubernetes Job completion index: a `parallel:` group whose members differ only
  through `params.shard_index`, with the split as a barrier. Live proof records
  `max_concurrent_observed: 2` and a split manifest that saw all 64 envs, 32 from each shard.
- **A `toolRef` can declare third-party CLIs it shells out to**
  (`TOOL_REF_PIP_REQUIREMENTS`), installed only when `command -v` cannot find them.
  `cosmos fetch` runs `huggingface-cli`, which the retired template pip-installed in its
  setup — the one load-bearing line of a ~35-line preamble. New spec `cosmos-fetch.yaml` plus
  `workbench.cosmos.{check,fetch}` toolRefs; the template's hand-rolled `test -n` token checks
  are dropped because `cosmos check` reports which access is missing and continues.
- **Every `toolRef` now invokes `python3`, not `python`.** Five did the latter, which some
  images do not provide: a stage died with `bash: python: command not found` inside the LeRobot
  vendor image, having passed on SkyPilot's default image (miniconda supplies `python` there).
  A guardrail pins it.
- **`lerobot policy_container train --artifacts-s3-uri`** publishes a run's whole output tree,
  not just the checkpoint `--checkpoint-s3-uri` uploads, so a downstream stage can read the run.
- **New `npa.workflows.token_factory_triage`** makes the triage stage executable: it digests a
  run's textual artifacts and has a hosted text model write the report, replacing ~45 lines of
  inline bash that ended in `token-factory generate --system-prompt "$(cat …)"`. It fails loudly
  rather than triaging nothing when a run has no readable text.
- **A `toolRef` can declare its vendor image's interpreter** (`TOOL_REF_VENDOR_INTERPRETERS`).
  Setup installs npa into it — with `--no-deps`, so a vendor's pinned stack is never perturbed —
  and records it as the stage interpreter, so a tool and the vendor library it imports share one
  environment. Without this, a stage on a vendor image runs the system python and fails with
  `No module named 'lerobot'`; the probe checks `import npa.workbench` rather than `import npa`,
  because these images bake a partial npa on `PYTHONPATH` that would otherwise mask the problem.
- **`npa-lerobot` is SkyPilot-hostable** (plus a `Dockerfile.k8s-prereqs` for repairing a
  published tag). Note that `0.5.1` fails LeRobot training at step 0 with a torch/torchcodec ABI
  mismatch; use `0.6.0` or later.
- **`lerobot eval` gained `--rollouts-s3-uri`** (publish the rendered episodes) and resolves a
  remote `--checkpoint-path`: a local path, an `s3://` prefix or a Hugging Face model id, because
  a stage's pod starts empty. Note LeRobot >= 0.6 requires the processor format, so a
  pre-0.6 public policy such as `lerobot/diffusion_pusht` needs migrating first.
- **`npa workbench cosmos3 text-to-image`** turns the retired-in-spirit
  `cosmos3-text-to-image-inference.yaml` bash block into a real command: fetch, uv sync, run the
  framework's inference as an argv, verify the image, publish it with a manifest. Its template is
  NOT yet retired — see EVIDENCE.md §R39 for the one remaining blocker.
- **Hugging Face and uv are resolved as modules, not PATH lookups**, so "installed it, still
  cannot find it" stops being a failure mode.
- **PATH ordering (`/usr/bin` first) is an Isaac requirement, not a universal one.** Forcing it
  on an image whose own python carries npa breaks setup.
- **`npa` is shimmed to the recorded interpreter**, like `python3` already was, so a vendor
  image's baked console script cannot run a stale CLI against a fresh library.
- **The staged npa source goes ahead of a baked one on `PYTHONPATH`.** A source tree on
  PYTHONPATH shadows every install; three vendor images ship one.
- **`npa workbench cosmos2 transfer` publishes its manifest to S3** beside the augmented clip
  instead of only echoing it, so the provenance of a synthetic clip survives the pod.
- **`npa workbench detection-training deploy` defaults to the ambient kubeconfig.** It used to
  default `--cluster-name` to a specific profile, so deploys silently landed on another cluster.
  It also learned the RTX PRO 6000 node label and mints its pull secret instead of copying a
  docker login that expires.
- **`detection-training eval` takes `--label-map`,** like `train` already did. Without it a
  dataset with string categories fails on `int('train')`.
- **`npa workbench lancedb deploy --runtime kubernetes`** puts the LanceDB service in the
  cluster, where a workflow stage can reach it. Previously the only runtimes were a local docker
  daemon, a blocked VM path, and LanceDB Cloud.
- **The LanceDB wrapper serves `/index` and `/query`**, the paths the dataset-of-record has
  always posted, and `dataset ingest` can populate the index it later queries.
- **`sonic train --accept-nvidia-eula`** carries the operator's licence acceptance from the
  spec (`sonic_accept_nvidia_eula`, empty by default) to the vendor entrypoint, which refuses
  until it is given. Acceptance is the operator's to make, so nothing asserts it for them.
- **`npa workbench sonic train --runtime in-job`** trains in the pod the stage is already
  running in, instead of provisioning a Nebius Job from inside it.
- **The legacy `sim_to_real` stack is retired.** The watcher survives and submits
  the then-current `sim2real-vlm-rl.yaml`; `scripts/run_sim_to_real_pipeline.py` and
  `run_sim_to_real_quickstart.py` are gone with it.
- **Isaac Lab frame capture is a package module** (`npa.workflows.isaac_capture`) instead of a
  repo script, so it runs in a pod with no checkout; `npa/scripts/capture_isaac_lab_scene_frames.py`
  remains as a shim. It also owns its camera framing (`--camera-eye`/`--camera-target`) and
  renders at 512x512 for VLM consumption.
- **Isaac images give Kit writable data/cache/log directories.** Without them Isaac boots and
  then stalls indefinitely without rendering; the k8s-prereqs guardrail now separates "can be
  scheduled" from "can render".
- **The vendor npa install falls back to installing dependencies** when `--no-deps` leaves npa
  unimportable, which is the case in Isaac's kit python.
- **`vlm-eval run --task-from <artifact>`** scores a rollout against the plan an earlier
  reasoning stage wrote, reading its `analysis` field. The retired scene-to-rollout-judge
  template did this with `--task "$(python3 … )"`; without it a three-stage combo's judge would
  score against a literal string.
- **`npa.workflow.submit` gained `image=`**, mirroring the CLI's `--image` (including `"none"` to
  clear workbench pins). A spec that pins images could not previously be submitted from Python
  against anything else.
- **The `npa` console script is found when PEP 668 pushes it to `--user`**, which previously made
  a stage fail with `bash: npa: command not found`.
- **A LeRobot training failure carries its log** (last 60 lines) instead of naming a path inside
  a pod that no longer exists.
- **New guardrails** (none weakened): a catalog-wide check that every `toolRef` argv
  names real CLI options and passes values its options can mean — including the `npa …`
  commands **inside** a `bash -c` toolRef, a blind spot where a real defect had shipped;
  a check that a `python -m` toolRef argv parses against its module's own argparse parser,
  where a second one hid (a missing required `--run-id`); a
  check that no spec hands a stage a path inside the repo checkout; a check that the
  reference-workflows skill's template list matches the directory; the three-tier
  contract's third tier moved from SkyPilot `envs` onto the spec + toolRef argv, with
  each contract pinning and *classifying* the parameters a spec cannot set yet; a
  live-matrix check that each case declares the secrets its plan hints at; and a
  `solutions.toml` check that every advertised `workflow submit <path>` exists.
- **Engine:** a `toolRef` can declare an npa extra (`TOOL_REF_PIP_EXTRAS`), installed
  from the same source tree npa came from, so a SONIC stage runs on SkyPilot's default
  image without a vendor image.
- **Images:** the SONIC Dockerfile gains the four SkyPilot-on-Kubernetes prerequisites
  the Isaac Lab image needed, plus a `Dockerfile.k8s-prereqs` for repairing a
  published tag in-cluster. The image guardrail now covers `sonic`.
- **Test fixtures:** `npa.workflows.sonic_fixture` + `scripts/stage-sonic-export-fixture.sh`
  build a real, tiny SONIC policy checkpoint **in-cluster**, so the SONIC twins are
  live-testable without NVIDIA's gated `GEAR-SONIC` weights.
### NVIDIA Cosmos Evaluator + Cosmos Curator in the Physical AI Data Factory

- The blueprint's evaluate/validate gate now grades with the real
  [Cosmos Evaluator](https://github.com/nvidia-cosmos/cosmos-evaluator)
  (Apache-2.0) instead of the generic `vlm_eval` scorer. New
  `npa workbench cosmos-evaluator` runs two of upstream's checks per augmented
  variant: attribute verification (upstream's LLM question generation + VLM
  answering protocol, pointed at Nebius Token Factory) and the hallucination check
  (dynamic-mask motion comparison against the source clip, CPU only). The
  hallucination check delegates to upstream's own `HallucinationProcessor` when a
  checkout is importable and otherwise runs an in-repo port of the same algorithm;
  each result records which engine produced it, and the two agree to ~1e-3.
- Curation now runs the real
  [Cosmos Curator](https://github.com/nvidia-cosmos/cosmos-curate) (Apache-2.0)
  before FiftyOne review. New `npa workbench cosmos-curate` drives upstream's own
  stage classes in-process — no Ray scheduler, no GPU — and produces upstream's
  canonical `clips/` + `metas/v0/` + `processed_videos/` tree with real per-clip
  motion scores. `plan-pipeline` prints upstream's documented `video-pipeline
  split` command for operators running the full curator container.
- Both tools are containerized as mode-based workbench images, and **neither bakes
  model weights**: upstream's source is Apache-2.0 and redistributable, its weights
  are not. Each Dockerfile ends with a check that fails if a weight file is present,
  both upstream checkouts are fetched with `GIT_LFS_SKIP_SMUDGE=1`, and a guardrail
  test fails if a Dockerfile grows a build-time model download.
  - `npa-cosmos-evaluator` (456 MB, CPU) needs no weights at all — its golden eval,
    a real hallucination run against upstream's own processor, passes with
    `--network none`. Upstream's objects check would need EULA-gated Git-LFS
    weights, so it stays unwired.
  - `npa-cosmos-curate` (CPU) bakes a pinned upstream checkout, the dependency
    subset its GPU-free stages import, and a conda-forge ffmpeg carrying
    `libopenh264` (upstream's transcoding stage accepts only `libopenh264` or
    `h264_nvenc`). Its GPU stages' weights are downloaded at run time into a
    `/config/models` volume by the new `fetch-models` mode using the operator's
    `HF_TOKEN`; the model ids and pinned revisions come from upstream's own
    registry, so a pin moves only when the checkout does. Where the curator cannot
    run, the stage records `engine: unavailable` plus the reason rather than
    emitting a report that implies curation happened.
- New `npa workbench cosmos-curate fetch-models` / `models`: download the curator's
  weights with your own Hugging Face token, and report each capability's model set,
  what is already on disk, and which of `HF_TOKEN` / `NGC_API_KEY` is visible.
- **Workbench images now satisfy SkyPilot's Kubernetes provisioner.** Its per-pod
  setup runs `sudo apt install openssh-server rsync` and `service ssh restart` inside
  the image; images lacking those exited and SkyPilot reported the misleading
  `container not found ("ray-node")`, which is why operators disabled image pins
  wholesale with `NPA_E2E_CLEAR_WORKBENCH_IMAGES=1`. All three Cosmos images install
  them with passwordless sudo, and their entrypoints exec the arguments Kubernetes
  passes rather than swallowing them.
- **`npa-cosmos2-transfer`'s inference venv is usable by the non-root user it runs
  as.** `uv` had installed the interpreter under `/root` (0700), so every inference
  call failed with `Permission denied`. The image now keeps the interpreter in
  `UV_PYTHON_INSTALL_DIR`, rewrites `pyvenv.cfg` by directory prefix (uv records it
  through a version symlink, so matching the resolved path left `sys._home` in
  `/root`), and repoints the absolute symlink `cp -a` copies verbatim. The build
  asserts each of those and exercises `distutils.sysconfig`, which is the import path
  that actually broke.
- Historical workflow submission refreshed a provider-specific pull secret before
  launching. That behavior was later removed when NPA-owned images moved to the
  anonymous public GHCR release channel; generic operator-managed BYOF credentials
  remain explicit inputs only.
- `grade_gate` reads `cosmos_evaluator.json` and still accepts the older `vlm_eval`
  report, so runs in flight keep grading. The FiftyOne review report gains a
  `cosmos_curator` block with the curator's run-level summary.
- Attribution: `skills/NOTICE-NVIDIA-COSMOS-OSS` records which upstream modules
  run, which are reimplemented, and where NPA substitutes its own endpoint.

### Insights + agent: make "which runs used N gpus" answerable from real runs

Found by operating the stack against live infra (8 real runs, 3 of them on 1/2/4
RTX PRO 6000 GPUs) rather than by reading it.

- **Submitted runs are resource-honest.** The insights `gpus` metric had no
  producer: no cluster submit wrote an `npa.workflow.run.v1` manifest, and the
  manifest the local `run-spec --persist-state` path did write carried no
  `resources_profile`, so every run looked CPU-only no matter how many
  accelerators it requested. Step records now carry `resources` +
  `resources_profile` (local, executor-dispatched, and failure paths),
  `persist_submitted_manifest()` writes the manifest after an accepted submit,
  and the `--runtime` tier shares the ledger store so it lands `manifest.json`
  next to `runtime.json`. Ingest refuses to emit `gpus` for a manifest with
  status `planned` — a run that never executed must not report accelerators.
- **The append-only store is safe for concurrent writers.** Appending used to
  read-modify-write one object, so two overlapping ingests both reported success
  while the later write silently dropped the earlier one's rows. Each append now
  writes an immutable shard under `records.d/` / `edges.d/` and readers
  concatenate the base object (legacy stores keep working) plus all shards.
  Note: a reader older than sharding sees only the base object and silently
  reports a truncated store — re-bootstrap deployed agents after upgrading.
- **`failed_check_count` counts as a regression**, not an improvement
  (`LOWER_IS_BETTER_HINTS` matched `failure`/`fail_`, never `failed_check_count`).
- **The agent action loop survives reasoning-model output.** The cheap planner
  tier emits `<think>` blocks containing JSON-looking snippets, and the greedy
  `{.*}` fallback spanned trace + answer, aborting the turn with `no_plan` and
  discarding observations already gathered. Traces are now stripped, candidates
  come from a balanced-brace scan, one bounded corrective re-ask is allowed, and
  a planner failure still answers from what the read-only tools returned — an
  empty result set reports "no runs found" instead of a planner error.
- **Oversized tool observations keep their structure.** A large query result used
  to collapse into a string preview, leaving the planner with no readable run ids
  (it invented a placeholder id, which the tool then rejected). Record-bearing
  observations are downsampled field-wise instead.
- **Final answers must name the observation field they quote.** Measured honestly:
  this did *not* fix scalar selection (4/5 → 0/5 unfaithful on the phrasing
  tested), but replies now cite their source field, which turns a silent wrong
  answer into an auditable one. A verifier pass over the final answer is the
  tracked follow-up.

### Foxglove embedded viewer

- Embedded the official [Foxglove TypeScript SDK](https://docs.foxglove.dev/docs/embed/typescript-sdk)
  (`@foxglove/embed`, MIT) in the NPA agent: a new **Foxglove** viewer tab mounts the
  real SDK from same-origin assets and drives it with the configured embed source,
  organization slug, layout key and data source. The SDK is fetched from npm at
  build/bootstrap time and verified against its pinned sha512 integrity digest;
  nothing is vendored. When the assets or an embed source are missing,
  `GET /api/foxglove/config` reports `available:false` with a reason and the pane
  says so instead of rendering an empty viewer.
- The pane picks a **viewer backend** at runtime, so it renders instead of showing a
  config screen: the official Foxglove app when `NPA_FOXGLOVE_EMBED_SRC` is configured,
  otherwise the self-hosted, Foxglove-compatible OSS viewer the agent already runs
  (Lichtblick) — which plays the recording with no account at all — otherwise an
  explained unavailable state. `NPA_FOXGLOVE_VIEWER_BACKEND` forces either backend.
- `.mcap`, `.bag`, `.db3`, `.ulg` and `.ulog` artifacts classify as `mcap` and are
  published twice from one load: same-origin for the in-page OSS viewer, and on an
  unauthenticated, CORS-enabled, byte-range `/foxglove/data/` path (random file names,
  pruned) for the cross-origin Foxglove app, which cannot send basic-auth credentials.
- New agent endpoints: `GET /api/foxglove/config|status`,
  `POST /api/foxglove/load-artifact|convert-run|live`, a grounded `foxglove_viewer`
  chat intent, and deploy flags `--foxglove-embed-src`, `--foxglove-org-slug`,
  `--foxglove-live-url`. **Describe this** on this pane sends viewer *state* only —
  a cross-origin embed cannot be captured — and says so.
- New workbench tool `npa workbench foxglove` (`convert-run`, `inspect`,
  `install-sdk`, `config`) plus `npa.sdk.workbench.foxglove` and the
  `workbench.foxglove.convert` toolRef: packs a run's real frames, metrics and logs
  into MCAP using Foxglove well-known schemas (a JSON array of records becomes a
  plottable time series). Frame clocks are recorded as `timestamps=synthetic-fps`
  because run artifacts carry no capture time, and frames are encoded by the same
  encoder the Lichtblick writer uses. Needs the new optional extra `npa[foxglove]`.
- New container `npa-foxglove-embed` (caddy, `:8099`, non-root): serves the SDK, the
  shared glue module, a standalone host page, and mounted recordings with CORS +
  byte ranges. Registered in the packaging contract, image registry, supported-tool
  versions, and the golden-eval manifest with a capability smoke that checks the
  SDK, glue, range reads and the CORS preflight. `/data/` has no directory listing
  and is not world-writable.
- Fixed: a relative Lichtblick `ds.url` was never loaded by the viewer (its
  `remote-file` source silently ignores relative URLs), so the recording URL is now
  always pinned onto the browsed origin.
### npa.workflow: real parallel execution and a runtime orchestrator

- **Parallel fan-out.** `npa.workflow/v0.0.1` specs can declare a `parallel:`
  group with an optional `maxConcurrency`. The group renders as a SkyPilot
  **JobGroup** (`execution: parallel`), so its members launch as genuinely
  concurrent jobs, and the group's `next` state is a barrier that starts only
  after every member reaches a terminal state. Groups larger than
  `maxConcurrency` are submitted in batches. Serial remains the default: the
  serial renderer and its guard are untouched, and `--plan-only` still renders
  the flattened serial plan for every spec.
- **`params:` per-state config overlay** so N members of a sweep can share one
  `toolRef` and still differ (learning rate, output prefix, ...).
- **Runtime orchestrator** (`npa workbench workflow submit --runtime`): submits
  each wave, polls it to a terminal state, reads the *real* decision artifact
  from S3 through the existing `decisions.py` contract, and replans — bounded
  loops with true early-exit, data-dependent `goto` branching, wave retry,
  timeout cancellation, and `--resume` on a durable ledger
  (`npa.workflow.runtime.v1` at `<prefix>/npa-workflow/runtime.json`). The
  plan-time `--assume-decision` path is unchanged and remains the offline mode.
- **`trigger:`** on a state makes the runtime driver wait for objects at an S3
  prefix before that state runs (watermark recorded in the ledger).
- **New CLI:** `submit --runtime/--resume/--poll-seconds/--max-wait-seconds/
  --retries/--max-concurrency/--cancel-on-timeout`, `plan-spec --waves`.
- **New specs:** `token-factory-parallel-fanout.yaml` (zero-GPU JobGroup + join
  barrier), `token-factory-gate-loop.yaml` (zero-GPU runtime gate loop with real
  early-exit and branch), `isaac-lab-rl-sweep.yaml` (port of the one
  `execution: parallel` SkyPilot template). All three are registered in
  `SUBMIT_LIVE_MATRIX` and covered by a live runtime e2e tier
  (`scripts/npa-workflow-runtime-live-e2e.sh`).
- Design: repo-root `DESIGN.md`; live evidence: repo-root `EVIDENCE.md`.

### Default Managed Kubernetes cluster is now a small FTUE / PAIDF shape

- **`deploy/cluster` defaults shrank from a 2×8-GPU farm to 1 GPU + 1 CPU node,
  and Shared Filesystem is now off by default.** `npa provision-if-absent` /
  `npa cluster up` (which inherit the Terraform `variables.tf` defaults) now
  create `gpu_nodes_count = 1` on `gpu-rtx6000` with the `1gpu-24vcpu-218gb`
  preset plus one `cpu-d3` / `8vcpu-32gb` node, and `enable_filestore =
  false`. npa.workflow stages (including the Physical AI Data Factory) hand off
  artifacts over S3 URIs, so the default cluster needs no cross-node `/mnt/data`
  and **no Shared Filesystem SSD quota** — the default provision succeeds with
  zero SFS quota.
- The CLI Shared-Filesystem quota preflight and the post-apply default-
  StorageClass validation now key off `enable_filestore`: the quota check is
  skipped and the platform block-storage StorageClass is accepted when the
  shared filesystem is not opted into (it still enforces the filesystem CSI
  StorageClass when `enable_filestore = true`).
- **Larger GPU presets / multi-node InfiniBand and Shared Filesystem remain
  explicit opt-ins** via `deploy/cluster` tfvars/`TF_VAR_*`/`-var`
  (`gpu_nodes_count`, a multi-GPU `gpu_nodes_preset`, `enable_gpu_cluster`,
  `enable_filestore`, `existing_filestore`) — documented in
  `deploy/cluster/README.md` and `terraform.tfvars.example`.

### First-run walkthrough fixes (README → agent → Physical AI Data Factory)

- **Agent deploy SSH-timeout now fails with one clear line, not a dumped bash
  script.** When the new VM is `RUNNING` with a public IP but its `tcp/22` is
  unreachable from the deploy host (corporate VPN / split-tunnel / firewall),
  `null_resource.wait_for_cloud_init` used to die opaquely under `set -e`, so
  Terraform printed the entire local-exec provisioner body. The SSH-wait now
  emits an explicit reachability error, and `npa agent deploy` adds a concise
  post-rollback diagnosis (`_agent_deploy_failure_hint`) distinguishing an
  unreachable SSH port from a failed cloud-init bootstrap.
- **`npa workbench workflow submit` preflight verifies the `--infra k8s/<context>`
  context exists** in your kubeconfig before `sky jobs launch`. A missing context
  (e.g. after purging a stale controller with no cluster provisioned) previously
  failed late with a long SkyPilot stack (`Context <name> not found ... Available
  contexts: []`); it is now one prerequisite line with the available contexts and
  the fix.
- **Stale-controller remedy and docs no longer suggest `sky status --all`**,
  which SkyPilot 0.12 rejects (`Did you mean --all-users?`). They now use
  `sky status -r` / plain `sky status`.
- **`npa configure` object storage now defaults to yes and warns when skipped.**
  After project discovery the prompt defaults to `[Y/n]`, and declining prints
  that `npa agent setup` and the Physical AI Data Factory both need an S3 bucket
  + access key — so a first run does not silently finish without the storage the
  next steps require.
- **Docs align on `npa agent setup`.** The Physical AI Data Factory deploy guide
  now leads with `npa agent setup` (matching the README), keeps `fresh-setup` as
  the scripted path, and both call out the VPN/firewall SSH-reachability caveat.
  The README adds a note to bind a federation profile's `tenant-id`/`parent-id`
  before `npa configure`.
- **`npa configure` project discovery no longer pins a project-local registry.**
  When picking a project from discovery, configure saved whatever container
  registry the project happened to have; a project whose only registry is in
  another region (e.g. `us-central1`) got a project-local registry that does not
  hold the `npa-*` workbench images, breaking later workbench deploys with
  image-not-found. Discovery now shares the manual-entry path's logic
  (`_preferred_container_registry`): it only adopts a discovered registry when it
  is in eu-north1 (where the workbench images live), otherwise it falls back to
  the eu-north1 first-party default. The project's own region is still preserved
  (placement follows the project).
- **`npa agent setup` no longer leaks Typer defaults into Terraform.** `setup`
  calls `fresh-setup`, which calls `deploy`, as plain Python functions, so every
  omitted option arrived as a `typer.models.OptionInfo` sentinel:
  `server_port`/`ssh_user`/`extra_ingress_ports` were rendered as literal
  `"<typer.models.OptionInfo object at 0x...>"` Terraform vars, and
  `no_public_https` (an OptionInfo, therefore truthy) **silently disabled HTTPS**.
  New `npa.cli._typer_defaults.resolve_typer_defaults` resolves declared defaults
  on direct calls; a guardrail test fails when a Typer command is called as a
  function without it.
- **`npa configure` recovers the discovery tenant.** Profiles with only
  `parent-id` (federation profiles, single-project profiles) silently skipped
  project discovery. It now derives the tenant from the profile's project, then
  from the listable tenants, and explains why when it still cannot. New
  `nebius.get_project_tenant_id()` / `get_project_name()` / `set_profile_project()`.
- **`npa configure` on a pipe no longer trips `GetPassWarning`**, offers to point
  the Nebius CLI profile at the selected project, and derives the local alias
  from the Nebius **project name** instead of the region.
- **`credentials.yaml` accepts `token_factory: {api_key}` / `huggingface: {token}`**
  — the shapes the Physical AI Data Factory guide documented and the loader
  silently ignored. `tokens:` remains canonical and wins.
- **`npa skypilot bootstrap` persists `skypilot.sky_bin`** to `~/.npa/config.yaml`
  (`--save`, default on), so a new shell no longer fails with "SkyPilot CLI
  executable is not configured".
- **Stale SkyPilot jobs controllers explain themselves.** A controller cached
  against a missing kubeconfig now reports the path plus `sky status -r`,
  `sky down sky-jobs-controller-<id>`, `npa provision-if-absent` and
  `--infra k8s/<context>` instead of a raw traceback.
- **New `npa workbench workflow stage-src`** (and `submit --stage-src`) publishes
  the local `npa` package to `s3://<bucket>/npa-src/npa/` for image-less steps —
  previously `NPA_SRC_S3_URI` was required with no command to produce it.
- **`submit` reports every missing prerequisite at once** (SkyPilot CLI, npa
  source, placeholder bucket) with the fix for each; `--skip-preflight` bypasses.
- **`plan-spec` and `run-spec` accept `--var KEY=VALUE`**; all three commands warn
  when planning against the spec's `example-bucket` placeholder.
- **Docs: one ordered green path** from README to a real submit, a complete
  Physical AI Data Factory quickstart (`provision-if-absent` → `skypilot
  bootstrap` → `stage-src` → submit) with a failure-recovery table, and a single
  documented venv path (`.venv` for users, `npa/.venv` for repo validation),
  guarded by tests.

### Setup re-architecture: project discovery + simple agent deploy

- **`npa configure` discovers projects instead of asking you to type ids.** It
  now enumerates the Nebius projects your CLI profile can reach (via
  `nebius iam tenant list` + `iam project list`) and lets you pick one or more
  from a list, auto-deriving tenant id, project id, and region. New client
  helpers: `npa.clients.nebius.list_tenants()`, `list_projects_in_tenant()`,
  `list_accessible_projects()`.
- **npa is multi-project.** `configure` can select several projects and writes
  each as its own stanza under `projects:` with a chosen `default_project`;
  switch with `-p <alias>`. Falls back to the manual tenant/project/region
  prompts when discovery is unavailable (no CLI / not authenticated / no
  results).
- **Object storage is opt-in in the discovery path.** `configure` sets up the
  Nebius connection and optional model/inference tokens; it only provisions an S3
  bucket + access key when you ask, so first-run is lighter.
- **New `npa agent setup`: a simple interactive deploy.** After `configure`, it
  picks one of your configured projects (prompting when there is more than one)
  and deploys the agent VM — no `--project-id`/`--tenant-id`/`--region` to type.
  `npa agent fresh-setup` remains for scripted deploys.
- **Documented the agent-VM AI Cloud credential model.** The VM authenticates to
  Nebius AI Cloud via an **attached `npa-agent` service account** (granted the
  tenant `editors` role); code on the VM mints short-lived IAM tokens from the
  Nebius metadata endpoint on demand — key-less and auto-rotating. No static AI
  Cloud key is stored on the VM.
- **Agent VM uses its attached service account for IAM, not a copied operator
  token.** Deploy no longer stages the operator's short-lived IAM token onto the
  long-lived agent VM (removed `NEBIUS_IAM_TOKEN` / `NPA_NEBIUS_IAM_TOKEN` /
  `TF_VAR_iam_token` / `NPA_REUSE_IAM_TOKEN` from `/opt/npa-agent/nebius.env`, the
  `/root/.npa/nebius-token` write, and the `agent-bootstrap` profile). The VM
  self-mints fresh IAM tokens from the attached SA's metadata/token-file sources
  via `get_iam_token()`, so it no longer goes stale and needs re-bootstrap. When
  the SA can't be attached (compute PermissionDenied retry), deploy now emits a
  loud warning that the VM can't self-mint tokens. **Unchanged on purpose:** the
  SA's S3 access keys (Nebius object storage is HMAC-based — a bearer IAM token
  cannot replace them) and the independent service API keys (Token Factory / HF /
  NGC). The shared `get_iam_token()` chain is untouched, so no-agent workbench/CI
  flows still resolve IAM via their CLI profile or injected token.
- **`npa configure` no longer prompts for a project alias.** The alias is derived
  automatically (existing default alias on re-run, otherwise the region);
  multi-project users rename in `~/.npa/config.yaml`. Discovered projects already
  used the Nebius project name as the alias.
- **Surface (don't swallow) a denied `editors`-group grant during bootstrap.**
  `bootstrap_environment`/`bootstrap_agent_environment` create/reuse the service
  account and, when adding it to the tenant `editors` group is denied, now emit a
  clear WARNING (with the SA id) instead of continuing silently. Without that
  role the SA — including the one attached to an agent VM — can authenticate but
  cannot manage Nebius AI Cloud resources; a tenant admin must grant it. Found
  via live dev-VM testing of the agent SA-creation path (SA + access-key creation
  confirmed working; only the tenant-level group grant needs admin rights).

### First-time-user cold-start fixes

- **`npa --version` (and `-V`) is now ~6x faster** (~0.72s → ~0.11s). The console
  script now points at a lightweight entry (`npa.cli.entry:main`) that answers a
  bare version request before importing `npa.cli.main`, which eagerly pulls in
  the whole command tree (boto3 / paramiko / rerun / numpy …). In addition,
  `npa/__init__.py` now imports its SDK convenience submodules lazily (PEP 562
  `__getattr__`) instead of eagerly, so any bare `import npa` — which every CLI
  invocation triggers — no longer pays for the full SDK surface. `import npa` and
  `from npa import convert` still work unchanged; the historical
  `NPA_SKIP_EAGER_IMPORTS` flag is now a no-op (imports are always lazy).
- `npa configure --interactive` no longer exits 0 having written nothing. When it
  cannot proceed (no authenticated Nebius CLI profile for provisioning) or is
  cancelled mid-flow (EOF/Ctrl-C), it now exits **non-zero** with actionable
  guidance. **Behavior change:** wrappers/CI that treated a cancelled or aborted
  `npa configure` as success will now see a failure. Setup guidance and the
  interactive prompts also link where to obtain the Hugging Face and NGC keys.
- Removed the dead **Nebius AI Cloud key (`NEBIUS_AI_CLOUD_KEY`)** credential. It
  had no consumer — no code ever used it as an auth header; Nebius AI Cloud
  compute/storage authenticates through the Nebius CLI profile (short-lived IAM
  access token) and the S3 access keys, and hosted inference uses the Token
  Factory key. `npa configure` no longer prompts for it, the `--show` template no
  longer lists it, and it is no longer staged into agent-VM credentials. A stale
  `NEBIUS_AI_CLOUD_KEY` already in `~/.npa/credentials.yaml` is harmless and left
  untouched (nothing reads it), and the `CredentialsConfig.ai_cloud_api_key` /
  `nebius_api_key` aliases and `resolve_ai_cloud_key` helper are removed.
- Added `npa workbench health preflight`: a PASS/WARN/FAIL/SKIP check over
  Hugging Face, NVIDIA NGC, Nebius object storage (S3), and Token Factory
  credentials (`--checks`, `--offline`, `--warn-only`, `--json`). Replaces the
  deprecated hidden `npa workbench health sim2real` in the README preflight
  guidance.
- Added `npa agent preflight` and moved the terraform-binary and SSH-key-pair
  checks (plus the Token Factory 503 warning) ahead of any cloud IAM side effects
  in `npa agent deploy`, so Route C prerequisites fail fast instead of mid-run.

### Agent deploy & README-path fixes

- **`npa configure` project discovery is now scoped to the active profile's
  tenant.** Enumerating every accessible tenant was O(tenants) serial CLI calls
  (hundreds of tenants → minutes and thousands of projects dumped). Discovery now
  lists projects in the profile's current tenant, offers a name/id filter with a
  display cap for large tenants, and defaults to the current project (never
  `all`). Other tenants are reachable by switching the Nebius profile.
- **The CPU agent VM no longer installs a workbench in cloud-init.** Deploy used
  `workbench_type=lerobot` on a `cpu-d3` host, whose cloud-init built LeRobot +
  EGL and failed on a driverless CPU image. A new minimal `workbench_type="agent"`
  branch does no workbench install (the agent stack is bootstrapped over SSH), and
  the VM boots on `ubuntu24.04-driverless` (region-portable; the CUDA default is
  absent in several regions).
- **Terraform now fails when cloud-init ends in `error`** instead of reporting a
  green deploy over a broken bootstrap (the `wait_for_cloud_init` poller exits
  non-zero on `error`, so the instance rolls back).
- **`npa agent preflight` checks the public-IPv4 quota** gate that deploy
  enforces, and **`npa agent destroy` can reclaim orphan agents** (no local
  record/state) by instance name + S3 remote state as long as the project is
  configured. `--token-factory-key` now continues the rest of `configure` instead
  of storing only the key and returning.
- **Chat memory is scoped per agent.** *Migration note:* the S3 chat-session
  prefix moved from `.../tenants/<tenant>/chat-sessions/` to
  `.../tenants/<tenant>/agents/<project>/<name>/chat-sessions/` to stop cross-VM
  context bleed. Chat history saved under the old (tenant-global) prefix is not
  deleted but **will not be listed** by an upgraded agent.
- Smaller deploy fixes: robust JSON-string `extra_ingress_ports` Terraform var
  (`jsondecode`, no intermittent "Invalid expression"); expanded `~` in the
  Terraform SSH key path/outputs; deploy resolves the project's real region
  (placement follows the project); `--all` pagination for compute-instance and
  bucket listings; and `npa agent verify-live` runs its local test gate with the
  current interpreter from the repo root, so it works from any cwd in the source
  checkout.

### SkyPilot submit robustness

- **Pin the isolated SkyPilot venv to a supported Python.** `npa skypilot
  bootstrap` created the venv with the current/`python3` interpreter with no
  version guard; on a fresh image where that is Python 3.14, `skypilot[kubernetes]
  ==0.12.2` installs a kubernetes client whose typing/imports fail, so submits
  broke. Bootstrap now validates the interpreter against SkyPilot's supported
  range (3.9–3.12): an explicit `--python`/`NPA_SKYPILOT_PYTHON` that is too new
  is rejected with guidance, and an unsupported default auto-selects a supported
  `python3.x` on PATH (or errors clearly when none exists). A version it can't
  determine is passed through unchanged.
- **A STOPPED (autostopped) managed-jobs controller no longer blocks submit.**
  The pre-launch health check treated anything but `UP` as unhealthy, so a
  stale/autostopped controller — which `sky jobs launch` simply restarts — burned
  the whole preflight timeout and failed the submit. STOPPED is now treated as
  ready (only transient states like `INIT` block), and the timeout error points
  at `sky down <controller>` to clear a genuinely stuck controller.

### Repo hardening

- The base `pip install -e npa` is now fully capable: the previous
  `data`/`lancedb`/`viz`/`server` extras (dataframe/reporting, LanceDB, Rerun
  viewer, FastAPI eval/agent server) are folded into the default install, so
  there is no longer an `npa` vs `npa[full]` split. Only GPU/simulation wheels
  (`npa[genesis]`, `npa[groot]`, `npa[sonic]`) and the optional agent adapters
  (`npa[agent-eval]`, `npa[agent-trace]`) remain opt-in. The `full`, `data`,
  `lancedb`, `viz`, and `server` extras are retained as empty no-op aliases so
  existing `npa[full]`/`npa[server]` commands keep working. Supersedes the
  earlier "base install is lightweight" split below.
- Shipped SkyPilot examples and cookbooks now use the `<your-registry-id>`
  placeholder instead of the first-party registry ID; a guardrail test keeps
  concrete registry IDs out of shipped examples.
- The base `pip install npa` is now lightweight (offline paths only); heavy
  dependencies moved to `npa[data]`, `npa[lancedb]`, `npa[viz]`, with
  `npa[full]` covering the previous monolithic install. Over-narrow version
  pins were relaxed and the previously undeclared `pydantic` dependency is
  declared.
- Added `npa.__version__`, a tag-driven Release workflow that builds and
  attaches sdist/wheel artifacts, and `docs/releasing.md`.

### Cosmos e2e

- Validated Cosmos end-to-end on Nebius via serverless `train --smoke`.
  Run ID: `w13-cosmos-e2e-20260521T233523Z`. Output artifact:
  `s3://${NPA_S3_BUCKET}/w13-cosmos-e2e/w13-cosmos-e2e-20260521T233523Z/checkpoint.json`.
- Closes the 7/8 -> 8/8 Workbench tool verification matrix gap for the
  artifact-bearing Cosmos CLI workflow.
- Known constraints remain documented in `docs/testing/e2e-serverless.md`:
  NIM/Triton backends and fine-tuning/optimization placeholders were public at
  the time and were removed later; deferred visual-generation/rendering paths
  still depend on the container EGL/DRI gap.

- Validated Isaac Lab bring-your-own-fork path: image override (Run ID:
  `w10-byof-image-only-20260520T232650Z`) and image+command override (Run ID:
  `w10-byof-image-and-cmd-20260520T233113Z`). Worked example at
  `docs/workbench/cookbooks/byof-isaac-lab/`. Checkpoint + sentinel:
  `s3://${NPA_S3_BUCKET}/checkpoints/isaac-lab-byof/w10-byof-image-and-cmd-20260520T233113Z/`.
- Fixed Isaac Lab train command construction to call the RSL-RL training script with `--num_envs` and `--max_iterations`; added SkyPilot single-job and parallel sweep YAMLs plus the Isaac Lab RL runner.
- Added BYOVM post-deploy SSH endpoint strategy persistence and transient SSH tunnel routing for live workbench commands; fixed GR00T S3 env injection/auditing, shortened BYOVM auto public health fallback, printed normal-deploy Hugging Face access status, suppressed successful FiftyOne readiness curl noise, and made template tests cwd-independent.
- Implemented demo pre-staging CLI fixes for shared credential injection, shell-safe and Docker-safe env files, BYOVM project storage inheritance, Hugging Face gated-model validation, BYOVM SSH health fallback, live status/readiness reporting, Cosmos progress output, GR00T gated-model fail-fast handling, FiftyOne video ingestion, deploy dry-runs, credential env audits, and cross-tool smoke-test scaffolding.
- Preserved Genesis BYOVM staging fixes with tests: EGL fallback for multi-GPU demo generation, Docker group/device access for Genesis containers, and BYOVM storage credential reuse.
- Added structured implementation prompts for the 14 NPA CLI demo pre-staging fixes.

## W9-W10 - Workbench maturity sequence

- fix(sonic): default serverless training to H100, not L40S (W12 condensed commit)
- feat(skypilot): `npa skypilot bootstrap/status/verify` with isolated venv
  pattern (W11 condensed commit)
- Isaac Lab SkyPilot orchestration validated end-to-end via BYOF runs
  (W10 condensed commit; see `docs/workbench/cookbooks/byof-isaac-lab/`)
- BYOF mechanism validated: image override and command override surfaces;
  worked example with verified S3 artifacts (run IDs in cookbook)
- Removed SONIC routing entry from `CONTRIBUTING.md` Known Deviations
