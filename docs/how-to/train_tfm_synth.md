# Train TFM-Synth on saved synthetic tasks

For a method developer ([user types](../explanation/user_types.md)) running
TFM-Synth through the AFABench training contract.

The method keeps the whole pretrained TabICL v2 predictor frozen, including
its prediction head. Its trainable L2M-style selector receives the detached
TabICL query representation concatenated with the query observation mask.
The original L2M supplies mask information through its encoder; this method
supplies it directly to the selector. Hidden query features are imputed
using context-fitted preprocessing. Acquired features are blocked when
selecting the next action.

## Prepare the inputs

Provide a local TabICL classification checkpoint, separate directories of
Mother-Tree v2 `batch_*.pt` files for training and validation, and the usual
AFABench train, validation, and classifier bundles. The classifier bundle
is required by the training contract and recorded in provenance; the method
uses TabICL's own classifier for its loss and built-in predictions.

Synthetic files must contain `X`, `y`, `d`, `seq_lens`, `train_sizes`, and
`batch_size`. Every loaded task must have the same active feature count as
the benchmark dataset. Padding is removed; each task retains its saved
context/query split. Labels must be finite nonnegative integers, and every
query class must appear in that task's context. Training and validation
pools must not share a source task or identical task contents. A pool is
finite and is cycled through during training.

Policy updates use only the synthetic tasks. The benchmark train bundle
supplies dataset shapes; a seeded draw from the real validation bundle
supplies the method's fixed labeled inference context. Evaluate on a
separate test bundle, not those context rows. This implementation uses
context labels only; it does not reproduce original L2M's causal access to
preceding query labels during training.

## Run a small training check

Run from the repository root, replacing the paths below with your inputs:

```bash
.venv/bin/python scripts/train_method/l2m_tabicl.py \
  train_dataset_bundle_path=/path/to/train.bundle \
  val_dataset_bundle_path=/path/to/val.bundle \
  classifier_bundle_path=/path/to/classifier.bundle \
  save_path=/path/to/tfm_synth.bundle \
  initializer=cold unmasker=direct dataset_key=miniboone_subset \
  method_name=l2m_tabicl_synth device=cpu seed=17 \
  hard_budget=3 soft_budget_param=null use_wandb=false \
  tabicl_checkpoint_path=/path/to/tabicl.ckpt \
  training_prior_dir=/path/to/synthetic/train \
  validation_prior_dir=/path/to/synthetic/validation \
  smoke_test=true hydra/launcher=basic
```

The smoke setting limits training to one update, one batch file and one
task per pool, with at most eight real context examples. It preserves each
synthetic task's original row count and split: generate short tasks for a
small check. This checks execution, not policy improvement.

The script records SHA-256 hashes of the selected prior files and TabICL
checkpoint in the saved training provenance and checks them before use.
It logs synthetic validation loss, training loss at validation checkpoints,
and the restored best step. The initial policy is eligible for restoration.

The saved bundle includes TabICL weights, the mask-aware policy, and labeled
inference context, so reloading does not require the original checkpoint
or prior files. It can be consumed by `scripts/eval/eval_afa_method.py`
using the common evaluation contract.

## Choose a training run

Set `smoke_test=false` and explicitly choose `n_steps`,
`training_batch_limit`, `validation_batch_limit`, `checkpoint_interval`,
`context_set_size`, and `policy_lr`. Optional `training_task_limit` and
`validation_task_limit` cap the loaded task pools; `null` uses all tasks in
the selected files. The checked-in defaults are small development settings,
not a validated benchmark training recipe. Use disjoint held-out synthetic
tasks to select weights before evaluating on benchmark test examples.

Current support is fully available finite numerical features, individual
feature acquisition with `DirectUnmasker`, and hard budgets strictly below
the feature count. This entry point can be called directly; it has no
shipped Snakemake method preset yet. Register a method option with the
chosen checkpoint and prior paths when setting up a benchmark experiment,
following [add a method](add_method.md).

## Run the regression checks

The default QA suite includes policy mask, prior reader, input provenance,
configuration, and nonfinite-gradient checks. The offline pipeline check
creates a tiny randomly initialized TabICL checkpoint, trains on generated
synthetic fixtures, saves and moves a bundle, reloads it, and runs two
acquisition episodes through the shared evaluator:

```bash
.venv/bin/python -m pytest test/scripts/test_l2m_tabicl_contract.py \
  -m pipeline -n 0
```

This test requires no downloaded weights or dataset files. It validates the
integration contract; its random tiny model does not measure performance.

## Save restart checkpoints

Set `checkpoint_path=/path/to/checkpoints/latest.pt` to persist the latest
policy, optimizer, best policy, completed step and PyTorch RNG states after
each validation checkpoint. A `latest.json` sidecar records progress, loss
history and CUDA memory peaks. Writes replace the checkpoint atomically.
Frozen TabICL weights remain in the input checkpoint; the final method
bundle includes them.

Restart with `resume_path=/path/to/checkpoints/latest.pt` and the same input
contents, fit settings and target `n_steps`. The saved best policy remains
eligible for selection. A `SIGUSR1` requests validation, checkpointing and
saving a selected method bundle after the current update. Check the completed
step against the target before treating an early-stop bundle as complete.
A hard kill can lose updates since the last persisted checkpoint.
