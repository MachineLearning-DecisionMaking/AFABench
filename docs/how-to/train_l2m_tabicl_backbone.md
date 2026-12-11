# Train and validate the experimental L2M/TabICLv2 hybrid

For a [method developer](../explanation/user_types.md). Read the
[architecture and departures](../explanation/l2m_tabicl_backbone.md) before
interpreting results. This experiment is separate from TFM-Synth.

## Prepare the inputs

Use train, validation and test bundles from the same dataset realization.
The classifier bundle is required by the AFABench contract and recorded in
provenance, although this method uses TabICL for its built-in predictions.
Supply an actual pretrained TabICLv2 classification checkpoint.

For released data, identify the release and bundle paths from its manifest;
follow [download published results](download_published_results.md) and
[compare your method](compare_your_method_with_published_results.md).
Do not train on released test data. CUBE, MiniBooNE-subset and METABRIC
can use individual feature acquisition; CUBE-NM uses a different Unmasker
and is outside this implementation's initial scope.

## Run the offline checks

From the checkout root:

```shell
uv run pytest test/src/afa_discriminative/test_l2m_tabicl_backbone.py -n 0
uv run pytest test/scripts/test_l2m_tabicl_backbone_contract.py -m pipeline -n 0
just qa
```

The pipeline check uses generated data and a tiny random TabICL solely to
check the script, bundle and shared evaluation contracts.

## Run a small local check with pretrained TabICLv2

Replace the `/inputs` paths with your prepared MiniBooNE-subset inputs.
Select a new output directory for each run; existing directories are
rejected.

```shell
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run python \
  scripts/dev/validate_l2m_tabicl_backbone.py \
  /inputs/train.bundle \
  /inputs/val.bundle \
  /inputs/classifier.bundle \
  /inputs/tabicl.ckpt \
  output/development/l2m_tabicl_backbone/local-check
```

The command runs one official predictor-pretraining update with the full
requested L2M architecture, a controlled acquisition-gradient/update check,
then one hybrid update. The checkpoint is a smoke artifact, not a
substantially pretrained L2M model. `validation.json` contains gradients,
parameter invariance checks, losses, timing and roundtrip results.
The controlled connectivity example uses temperature 1.0 to reduce
Gumbel saturation; the actual hybrid update uses temperature 0.1.
`pretrained.bundle` and `method.bundle` contain reloadable models. The
execution check uses validation queries disjoint from its eight context
instances; it never opens a test bundle.

## Pretrain the L2M backbone

To check whether a small amount of training improves acquisition locally,
run this separate development experiment first. Its first argument is a
folder holding `datasets/0/train.bundle`, `datasets/0/val.bundle`,
`classifier.bundle` and `tabicl.ckpt` for MiniBooNE-subset:

```shell
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run python \
  scripts/dev/run_l2m_tabicl_backbone_learning_check.py \
  /inputs/miniboone_subset \
  output/development/l2m_tabicl_backbone/learning-check
```

It runs 200 official predictor-pretraining updates, followed by 200 hybrid
policy updates, with seed 17 and the full requested architecture. The
small development settings use 512 training-feature instances, one task
per update, 64-instance pretraining tasks, 51-instance policy tasks, eight
synthetic validation tasks and checkpoints every 25 updates. Pretraining
warmup is reduced to 20 updates. These are execution and learning-diagnostic
settings, not the full original pretraining schedule. The policy learning
rates and temperature retain their method defaults.

The initial and selected policies are compared on the same 128 real
validation queries, disjoint from their shared 96-instance labeled context.
Five random acquisition seeds use the identical frozen TabICL classifier
and context. Separate synthetic function/task draws provide an additional
held-out comparison; their real-feature pool is shared with training, as
in upstream task-prior validation. The test split is not opened. The best
checkpoint is selected only by synthetic validation loss, before inspecting
the real validation results.

Inspect `learning-check.png`, `metrics.csv`, `heldout_synthetic.csv`, and
`summary.json`. Random bands describe variation across acquisition seeds;
they do not capture policy-training uncertainty. The paired bootstrap in
the summary resamples the fixed real validation queries and is conditional
on this one trained policy and context. The configuration is saved in
`config.json`, and all individual predictions and selected feature indices
are saved in NPZ files. Existing output directories are rejected.
`method.bundle` is the selected policy; `initial_l2m/` stores its initial
backbone/policy state. A training-loss decrease alone does not establish
better acquisition. Compare fixed synthetic validation, held-out synthetic
tasks, and real validation acquisition curves before drawing conclusions.

Use the existing official stage. Replace paths with your released inputs:

```shell
uv run python scripts/pretrain_model/l2m_official.py \
  train_dataset_bundle_path=/inputs/train.bundle \
  val_dataset_bundle_path=/inputs/val.bundle \
  classifier_bundle_path=/inputs/classifier.bundle \
  save_path=/runs/l2m-pretrained.bundle \
  initializer=cold unmasker=direct dataset_key=miniboone_subset \
  device=cuda seed=17 smoke_test=false use_wandb=false \
  hydra/launcher=basic
```

This retains the repository's official sampler, predictor objective,
architecture and defaults. Its backbone and prediction head are trained
on real training features with synthetic BNN labels. The source appendix
and checked-in defaults differ on some training schedules; inspect the
resolved config before a substantial allocation. The hybrid loads this
bundle and resets the policy head to the authors' normal initialization.

## Fit the hybrid

```shell
uv run python scripts/train_method/l2m_tabicl_backbone.py \
  train_dataset_bundle_path=/inputs/train.bundle \
  val_dataset_bundle_path=/inputs/val.bundle \
  classifier_bundle_path=/inputs/classifier.bundle \
  pretrained_model_bundle_path=/runs/l2m-pretrained.bundle \
  tabicl_checkpoint_path=/inputs/tabicl.ckpt \
  save_path=/runs/backbone.bundle \
  initializer=cold unmasker=direct dataset_key=miniboone_subset \
  method_name=l2m_tabicl_backbone hard_budget=3 soft_budget_param=null \
  device=cuda seed=17 smoke_test=false use_wandb=false \
  batch_size=1 sequence_length=51 n_steps=10 checkpoint_interval=1 \
  n_validation_tasks=2 pretraining_pool_size=5000 context_set_size=96 \
  policy_lr=1e-4 backbone_lr=1e-5 temperature=0.1 \
  hydra/launcher=basic
```

This is an initial timing recipe with 50 context instances and one query
per training task. Measure GPU memory and runtime before increasing the
query count or steps. No large run has been validated. `smoke_test=true`
caps this at one update, one task and a small context/pool. Normal training
requires a compatible predictor-pretrained bundle; it has no silent random
backbone fallback. Optional `policy_checkpoint_path` loads a selector-only
PyTorch state dictionary.

The final bundle includes both models, their architecture settings, the
labeled inference context and `training.json`, which records the TabICL
checkpoint SHA-256 and fit history. The best synthetic-validation state
is exported, including the initial state if it remains best. A single
update may therefore leave exported actions unchanged despite nonzero
training gradients.

## Evaluate through AFABench

Pass the saved method bundle to `scripts/eval/eval_afa_method.py` through
the standard evaluation contract. The method exposes `act`, `predict`,
`has_builtin_classifier=True`, and `output_kind="logits"`; the shared
evaluator converts logits to probabilities. Use its built-in-classifier
results to measure this hybrid's TabICL predictions. External-classifier
results measure the acquisition policy with the benchmark's classifier.

For Snakemake registration, configure a new method option following
[add a method](add_method.md): `train_script_name=l2m_tabicl_backbone`,
`pretrained_model_name=l2m_official`, and
`method_specific_params=[tabicl_checkpoint_path=/inputs/tabicl.ckpt]`.
Use only hard budgets and direct individual feature acquisition. No
default benchmark method set is changed by this experimental addition.

Before a larger NAISS run, select the actual cluster/allocation and GPU,
measure the reference loop on that GPU, and decide on restart checkpoints.
SUPR is the allocation portal, not a cluster execution target.
