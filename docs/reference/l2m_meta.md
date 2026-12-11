# L2M-meta

L2M-meta (method name `l2m_meta`) is one [L2M](l2m.md) model for every
dataset of at most 45 features and 8 classes. It is pretrained once on the
TabICL v1 [task prior](../../CONTEXT.md), with a random number of real
features and classes per task scattered over its 45 feature slots and 8
class slots, and never reads a benchmark dataset while it learns. At
training and evaluation a dataset is padded into the slots; nothing is
fitted on it. It is the `meta_l2m` run of the thesis repository
`lerning-to-measure` (branch `meta-l2m-padding`, `configs/meta_l2m.yaml`,
`CHANGES_meta_l2m.md`), ported onto AFABench's copy of the L2M code.

Terms: [in-context method](../../CONTEXT.md),
[context set](../../CONTEXT.md), [pretrained model](../../CONTEXT.md).

## Stages

| Stage | Script and config | What it does |
| --- | --- | --- |
| Pretraining | `scripts/pretrain_model/l2m_meta.py`, `conf/scripts/pretrain_model/l2m_meta/config.yaml` | Both phases of the thesis run: phase 1 (`--mode train`) pretrains the classifier, phase 2 (`--mode train_afa`) the policy. Reads no dataset; the same config and seed give the same model for every dataset key |
| Training | `scripts/train_method/l2m_meta.py`, `conf/scripts/train_method/l2m_meta/config.yaml` | Checks that the dataset fits the slots, draws the context set from the validation split and the placements of features and classes; no gradient step |
| Evaluation | the shared evaluation script | `L2MMetaAFAMethod.act` and `predict` on the padded queries |

The other L2M runs pretrain only the classifier and train the policy per
dataset in the training stage. L2M-meta moves the policy phase into
pretraining because it, too, reads only the prior: in the training stage it
would rerun the same 100,000 steps for every dataset.

## Padding a dataset into the slots

A dataset of d features and k classes fits if 1 ≤ d ≤ 45 and 2 ≤ k ≤ 8;
otherwise the training stage raises a `ValueError` naming both counts. A
*placement* assigns every feature a feature slot and every class a class
slot. Slots without a feature are padding: value 0, `r` = 0 (not recorded,
not acquirable) and acquisition mask 0, as the padded columns of the
pretraining tasks. The policy chooses among the dataset's slots only, and
its choice is mapped back to the dataset's feature index; the classifier's
probabilities of the dataset's class slots, renormalized, are its class
probabilities.

| `placement` | Placements | Output |
| --- | --- | --- |
| `fixed` (default) | One: feature i in slot i, class c in slot c | That placement's logits |
| `average` | `n_placements` random slot subsets, drawn from the contract seed and stored in the method bundle | Policy logits and class probabilities averaged over the placements, which run as one batch of tasks |

Features are normalized by the context set's means and deviations, as for
the other L2M runs. The policy has no stop action and ignores feature costs,
as the other L2M runs, so evaluation needs a hard budget below the dataset's
number of selections.

## Configuration

### Pretraining

`conf/scripts/pretrain_model/l2m_meta/config.yaml` mirrors
`configs/meta_l2m.yaml`; its comments name the thesis key of every value.
It has no `dataset_override` and no `task_prior` group.

| Key | Default | Thesis key | Meaning |
| --- | --- | --- | --- |
| `input_width` | 45 | `feature_dim` | Feature slots D |
| `n_class_slots` | 8 | `label_dim` | Class slots K, 2–10 |
| `mask_absent_classes` | true | `mask_absent_classes` | Logits of classes without a context instance become −1e4; in the training loss never the query's true class |
| `prior_type` | `prior_bag_plus_tree` | `prior_type` | TabICL v1 sub-priors |
| `fixed_n_features` | false | `prior_fix_num_features` | false: 1..D real features per task, zero-padded |
| `fixed_n_classes` | false | `prior_fix_num_classes` | false: the prior's own class count (2 in half the tasks, else 2–10); more than K is rejected |
| `scatter_features`, `scatter_classes` | true, true | `prior_scatter_features`, `prior_scatter_classes` | Real features and classes at random slots per task |
| `task_workers` | 4 | – | Processes generating tasks ahead of use |
| `architecture` | 256, 4, 1, 6, 4, 1024, 0.0 | `d_model`, `emb_depth`, `pred_depth`, `num_layers`, `nhead`, `dim_feedforward`, `dropout` | Model size |
| `batch_size`, `grad_accum_steps` | 16, 4 | `batch_size`, `grad_accum_steps` | Tasks per micro-batch, micro-batches per optimizer step (64 tasks), both phases |
| `n_context_min`, `n_context_max`, `n_context_log_uniform` | 10, 256, true | `num_ctx_min`, `num_ctx_max`, `num_ctx_log_uniform` | Context instances, drawn per micro-batch |
| `validation_n_context` | 50 | `eval_num_ctx` | Context instances of the validation tasks |
| `n_validation_tasks` | 200 | `eval_batch_size` | Validation tasks, one forward pass |
| `mixed_precision` | true | – | bf16 autocast |
| `max_grad_norm` | 1.0 | `max_grad_norm` | Gradient-norm clip of every optimizer step, both phases; null does not clip |
| `sequence_length` | 512 | `num_points` | Phase 1 rows per task and per validation task |
| `n_steps` | 100000, placeholder | `num_steps` | Phase 1 optimizer steps |
| `lr`, `lr_schedule`, `warmup_steps` | 1e-4, `cosine`, 1000 | `lr`, `lr_schedule`, `num_warmup_steps` | Phase 1 Adam, linear warm-up then `linear` or `cosine` decay to 0 |
| `checkpoint_interval` | 500 | `checkpoint_interval` | Validation every so many steps, from step 0 |
| `levels_per_step` | 8 | `num_levels_per_step` | Loss on this many random levels of the D + 1, scaled to an unbiased estimate; null uses all |
| `backward_per_level` | true | `backward_per_level` | One backward pass per level, the same gradient |
| `curriculum` | null | `curriculum` | Optional phase-1 stages; see below |
| `stage_checkpoint_dir` | null | – | Folder for `best_model_stageI.pt` and `last_model_stageI.pt`; null keeps them in memory |
| `policy_sequence_length` | 1024 | `num_points_afa` | Phase 2 rows per task and per validation task |
| `policy_n_steps` | 100000, placeholder | `num_steps_afa` | Phase 2 optimizer steps; 0 skips phase 2 |
| `policy_lr`, `backbone_lr` | 1e-4, 1e-5 | `lr_selector`, `lr_backbone` | Policy head, and the classifier head |
| `policy_lr_schedule`, `policy_warmup_steps` | `constant`, 500 | `scheduler_afa: None`, `num_steps_afa_warmup` | Phase 2 schedule: `constant`, `linear` or `cosine` |
| `temperature` | 0.1 | `temp` | Straight-through Gumbel-softmax temperature, constant |
| `policy_checkpoint_interval` | 200 | `checkpoint_interval_afa` | Phase 2 validation interval |
| `policy_select_autoreg` | false | `afa_select_autoreg` | The policy's forward pass without labelled query copies, as at evaluation |
| `policy_freeze_classifier` | false | `freeze_encoder` | true trains the policy head only |
| `policy_train_encoder` | false | – | true trains the token embedder and the encoder in phase 2 too, at `backbone_lr`, as upstream's `real_train_afa` |
| `policy_levels_per_step` | null | – | Score the policy on this many of the 45 acquisition states of each task, scaled to an unbiased estimate; null scores all 45. The states advance by random features, so they do not depend on the policy; fewer states mean fewer forward passes and less memory |
| `init_from` | null | – | An existing l2m_meta `model.bundle` to start from; its model config must match. With `n_steps: 0` and no curriculum, phase 1 is skipped and only the policy trains |
| `init_reset_policy` | true | – | With `init_from`, draw the policy head anew instead of loading it |

A curriculum stage has `n_steps` and either `sequence_length` or
`sequence_length_min` and `sequence_length_max` (drawn per micro-batch,
log-uniformly with `log_uniform: true`), and optionally `lr`,
`warmup_steps`, `lr_schedule`, `freeze_embedder` (the token embedder only)
and `validation_sequence_length` (`eval_num_points`, default the fixed
length or `sequence_length_min`). Each stage recreates the optimizer and
schedule, validates on its own tasks, also at its last step, and keeps its
own best state; step numbers run on across stages, and phase 2 starts from
the best state of the last stage. The commented example in the config is
the thesis example. Set it on the command line as a list, for example
`"curriculum=[{n_steps: 60000, sequence_length: 512}, {n_steps: 30000,
sequence_length_min: 1024, sequence_length_max: 8000, log_uniform: true,
validation_sequence_length: 1024}]"`. The 200 validation tasks run as one
forward pass: keep `validation_sequence_length` small for long-row stages.

In phase 2 the token embedder and the transformer encoder are frozen, as in
the thesis loop `sim_train_afa`; the policy head trains at `policy_lr`, the
classifier head at `backbone_lr`. The other L2M runs train every parameter
in their training stage (`real_train_afa`).

Every validation logs, under `l2m_meta_classifier/` and
`l2m_meta_policy/`: `step`, `stage` (phase 1), `train_loss` (mean of the
last interval's steps, the thesis's running average), `step_train_loss`,
`val_loss`, `val_rows` (phase 1), `grad_norm` (before clipping), `lr` and
`prior_rejected_fraction` (of the datasets the training tasks drew so far),
then the resource usage since the previous validation, where it can be
measured (`resource_monitor.py`, a background thread sampling every 5 s):
`gpu_util` (mean GPU utilization in percent, through NVML or
`nvidia-smi`), `gpu_mem_gb` (peak memory torch allocated on the GPU) and
`cpu_util` (mean CPU use of the fit and its task worker processes, in
percent of the job's CPUs, through `psutil`). On a CPU-only machine the GPU
fields are absent. The job's first `L2M meta resources:` line names the
allocated CPUs, the GPU and its memory, and the task worker count.

In phase 2 each validation also logs `val_loss_random`: the same
validation tasks and starting states with one random available feature
acquired instead of the policy's. The policy has learned something only
where `val_loss` is below it.

### Diagnosing the policy

`scripts/misc/l2m_meta_policy_headroom.py` scores, at random acquisition
states, the classifier's NLL and accuracy after one more acquisition:
random, the policy's choice, and the feature that is best in hindsight with
the true label (an upper bound for any one-step policy). It trains nothing.

```bash
uv run python scripts/misc/l2m_meta_policy_headroom.py prior --model <model.bundle> --device cuda --out headroom_prior.json
uv run python scripts/misc/l2m_meta_policy_headroom.py dataset --method <method.bundle> --split output/production/datasets/<key>/0/test.bundle --device cuda --out headroom_<key>.json
```

`prior` draws tasks from the prior the model was pretrained on (settings
from the bundle's metadata; `--n-tasks`, `--rows`, `--n-context`);
`dataset` uses a trained method's context set and first placement on
`--n-queries` instances of a split. `--levels` (repeatable) chooses the
acquisition levels. `nll_oracle` close to `nll_random` means one
acquisition gains little, so the one-step training loss carries little
signal; `nll_policy` close to `nll_random` with `nll_oracle` clearly lower
means the policy fails to learn it. `policy_rank` is 0 for the best
feature, 1 for the worst and 0.5 on average for random choices. Queries
whose true class has no context instance (`true_class_absent`) are left out
of the means, since class masking gives them an NLL of about 1e4.

To train only a policy on an existing model, copy its bundle out of
`output/` (a rerun of the pretraining deletes its output folder first) and
set, for example,
`pretrain_params: ["init_from=models/l2m_meta_20k.bundle", "n_steps=0", "policy_n_steps=2000", "policy_levels_per_step=8"]`.

### Training

| Key | Default | Meaning |
| --- | --- | --- |
| `context_set_size` | 256 | Validation-split instances stored as the context set, capped at the split's size. Pretraining draws 10–256 context instances per task. The other L2M runs store up to 900 and train on tasks of 500–1000 instances, so their context sets reach 200–900 instances (the validation split of `cube` has 200) |
| `placement` | `fixed` | `fixed` or `average` |
| `n_placements` | 1 | Placements averaged with `average`; must be 1 with `fixed` |

## Pipeline entries

| File | Entry |
| --- | --- |
| `workflow/conf/pretrain_mappings/all.yaml` | `l2m_meta`: script `l2m_meta`, no parameters |
| `workflow/conf/method_options/all.yaml` | `l2m_meta`: pretrained model `l2m_meta`, training script `l2m_meta`, `train_hard_budget` per fitting dataset, the others in `hard_budget_ignored_datasets` |
| `workflow/conf/soft_budget_params/all.yaml` | `l2m_meta`: none (hard-budget setting only) |
| `workflow/profiles/execution/default.yaml` | `l2m_meta`: training on CPU, evaluation on CUDA; pretraining takes the CUDA default |
| `conf/scripts/plotting/common/default.yaml` | Name `L2M(meta)`, policy family `l2m_meta`, colour |

`l2m_meta` is in no `methods` list; select it with `"methods=[l2m_meta]"`.
No site profile has a walltime rule for it, so its pretraining gets the
site's default limit (4 hours on Arrhenius); add a rule under
`walltime.rules.pretrain_model.pretrained_models.l2m_meta` before a real run.

## Running it once for every dataset

The pipeline addresses a pretrained model per dataset and realization:
`<output_root>/pretrained_models/initializer-cold/l2m_meta/dataset-<key>+realization_index-<r>/pretrain_seed-<r>/`,
holding `model.bundle` and `model.job_record.json`. With the pretraining
seed equal to the realization index, the models of one realization are the
same for every dataset key, so pretrain once and copy:

1. Generate the datasets and the external classifiers of every dataset the
   run will use, so that they are older than the copied model:

   ```bash
   uv run workflow/run.py --site <site> --target all_train_classifiers "methods=[l2m_meta]" "datasets=[cube,metabric,miniboone_subset]" "dataset_realization_indices=[0]"
   ```

2. Pretrain on one dataset key:

   ```bash
   uv run workflow/run.py --site <site> --target all_pretrain_models "methods=[l2m_meta]" "datasets=[cube]" "dataset_realization_indices=[0]"
   ```

3. Copy the bundle and its job record to the other dataset keys. Copy
   without preserving times (`cp -r`, not `cp -a`), so that the copies are
   newer than the datasets of step 1:

   ```bash
   root=output/production/pretrained_models/initializer-cold/l2m_meta
   for key in metabric miniboone_subset; do
       target="$root/dataset-$key+realization_index-0/pretrain_seed-0"
       mkdir -p "$target"
       cp -r "$root/dataset-cube+realization_index-0/pretrain_seed-0/." "$target/"
   done
   ```

4. Check that the plan has no `pretrain_model` job, then run:

   ```bash
   uv run workflow/run.py --site <site> -n "methods=[l2m_meta]" "datasets=[cube,metabric,miniboone_subset]" "dataset_realization_indices=[0]"
   ```

   Snakemake reports the copies under "Rules with missing metadata:
   pretrain_model" and does not rerun them. If it still plans
   `pretrain_model` jobs, the datasets or classifiers are newer than the
   copies: copy again.

For one model for every realization too, copy the same bundle to every
`realization_index-<r>/pretrain_seed-<r>` folder. A copied bundle's
provenance record names the dataset it was launched for, which its
pretraining never read.

Without the pipeline, the scripts take the training contract as `key=value`
arguments (`workflow/src/contract_arguments.py`), for example:

```bash
uv run python scripts/pretrain_model/l2m_meta.py train_dataset_bundle_path=<train.bundle> val_dataset_bundle_path=<val.bundle> classifier_bundle_path=<classifier.bundle> save_path=<model.bundle> initializer=cold unmasker=direct dataset_key=cube device=cuda seed=0
```

## Running on Arrhenius: cube first, then copy

`l2m_meta` against the random policy (`random_dummy`) only, with
`_arrhenius_test_run/run.sh` (pipeline profile `l2m_comparison`, site
profile `arrhenius`, realization 0). Run every command from the checkout
root on the login node, in `tmux`. `METHODS` must be the same in every step,
because the merge and plot jobs build their tables from it.
`--no-soft-budget` keeps the random policy in the hard-budget setting, the
only one `l2m_meta` has.

### 0. Before the first job

1. **The checkout must be on `l2m-meta`.** The branch exists only locally
   until it is pushed; `git log -1 --oneline` on the cluster must show its
   last commit.
2. **Accounts and venvs.** `workflow/profiles/site/arrhenius/site.yaml` names
   the accounts `naiss2026-4-1737-cpu`/`-gpu` and a CPU venv
   `.venv-x86_64`. If they are still not yours
   (`_arrhenius_test_run/venv_build_notes.md`, section 2), every job fails
   at `sbatch` or the launcher refuses to submit. Fix them first. The CPU
   jobs here are dataset generation, the external classifier, the
   `l2m_meta` training stage, the random policy's training and evaluation,
   and the merge and plot jobs.
3. **Walltime of the pretraining job.** `site.yaml` has no rule for
   `l2m_meta`, so the job gets the site's 4 hours, and it cannot resume
   after a time limit. Add under `walltime.rules.pretrain_model.pretrained_models`:

   ```yaml
           l2m_meta:
             # Both phases in one job, no resumption. Not measured.
             default_hours: 72 # the partitions' limit
   ```

4. **Steps of the first run.** `n_steps` and `policy_n_steps` are 100,000
   placeholders. Set them in `workflow/conf/pretrain_mappings/all.yaml`:

   ```yaml
     l2m_meta:
       pretrain_script_name: "l2m_meta"
       pretrain_params: ["n_steps=20000", "policy_n_steps=10000"]
   ```

   No step time on a GPU has been measured. The CPU smoke run (2 tasks of 64
   rows, one micro-batch) took about 40 s per phase-1 step and 3 minutes per
   phase-2 step, which says nothing about a GH200. Phase 2 keeps the graph of
   all 45 acquisitions of 16 tasks of 1024 rows for one backward pass, which
   may not fit in GPU memory. To find both out cheaply, run step 1 first with
   `["n_steps=1000", "policy_n_steps=400"]`: the log shows a phase-1 line every
   500 steps and a phase-2 line every 200, and their timestamps give the step
   times. Then set the steps for the real run and a walltime from them; a
   change of `pretrain_params` reruns the pretraining and everything after it.

### 1. Cube: pretrain, train, evaluate

```shell
METHODS=l2m_meta,random_dummy DATASETS=cube bash _arrhenius_test_run/run.sh --no-soft-budget -n
METHODS=l2m_meta,random_dummy DATASETS=cube bash _arrhenius_test_run/run.sh --no-soft-budget
```

The plan has 34 jobs: dataset generation, the external classifier, one
`pretrain_model` (GPU), four `train_method` (one `l2m_meta`, three random
policy), six evaluations (hard budgets 3, 5 and 10 for each method),
transformations, merge and plots. The pretraining log is
`logs/hydra/outputs/<date>/<time>/l2m_meta.log`; its lines read
`L2M meta classifier step N: ...` and `L2M meta policy step N: ...` with
`train_loss`, `val_loss`, `grad_norm`, `lr` and `prior_rejected_fraction`.

### 2. Datasets and classifiers of the other datasets

Any time, also while step 1 runs:

```shell
OTHERS=actg,bank_marketing,ckd,cube_without_noise,cube_nonuniform_costs,diabetes,metabric,miniboone_subset,physionet_challenge_2012
METHODS=l2m_meta,random_dummy DATASETS=$OTHERS bash _arrhenius_test_run/run.sh --no-soft-budget --target all_train_classifiers
```

`actg` is downloaded from the UCI repository by its dataset-generation job,
which needs internet on the node.

### 3. Copy the pretrained model

Only after the cube `pretrain_model` job has finished (`squeue -u $USER`
no longer lists it, and `model.bundle/manifest.json` and
`model.job_record.json` exist in the source folder) and after step 2 has
finished, so that the copies are newer than the datasets and classifiers:

```shell
root=output/production/pretrained_models/initializer-cold/l2m_meta
source="$root/dataset-cube+realization_index-0/pretrain_seed-0"
ls "$source/model.bundle/manifest.json" "$source/model.job_record.json"
for key in actg bank_marketing ckd cube_without_noise cube_nonuniform_costs diabetes metabric miniboone_subset physionet_challenge_2012; do
    target="$root/dataset-$key+realization_index-0/pretrain_seed-0"
    mkdir -p "$target"
    cp -r "$source/." "$target/"
done
```

Source: `<root>/dataset-cube+realization_index-0/pretrain_seed-0/{model.bundle,model.job_record.json}`.
Destination for each key:
`<root>/dataset-<key>+realization_index-0/pretrain_seed-0/{model.bundle,model.job_record.json}`.
Use `cp -r`, not `cp -a`: preserved times would make the copies older than
the datasets of step 2, and Snakemake would pretrain again.

### 4. Check the plan, then evaluate everywhere

```shell
ALL=cube,$OTHERS
METHODS=l2m_meta,random_dummy DATASETS=$ALL bash _arrhenius_test_run/run.sh --no-soft-budget -n
```

The plan must have no `pretrain_model` job; Snakemake lists the copies under
"Rules with missing metadata: pretrain_model". If it plans `pretrain_model`
jobs, step 2 finished after the copy: copy again. Then:

```shell
METHODS=l2m_meta,random_dummy DATASETS=$ALL bash _arrhenius_test_run/run.sh --no-soft-budget
```

For realization 0 the whole selection is 210 jobs, 176 more than step 1.

### 5. Plots

- **Evaluation plots** (accuracy against hard budget, per dataset):
  `output/production/plots/eval_split-test/initializer-cold/eval_perf/`, made
  by the last run of step 4. `l2m_meta` is labelled `L2M(meta)`, the random
  policy `Random`.
- **Job time plot** (`.../time/`): a copied `model.job_record.json` still
  records the cube job, so the plot adds the pretraining time once more to
  `cube` for every copy and shows none for the other datasets. Read the
  pretraining time from the cube job alone.
- **Loss curves**: `_minerva_test_run/plot_training_curves.py` reads only the
  other L2M runs' log lines (`L2M <pretrain|train> step N: train loss X,
  validation loss Y`) and does not find the `l2m_meta` lines. The same
  values are in the log, under `classifier` and `policy`, and in Weights &
  Biases with `--wandb` (`l2m_meta_classifier/*`, `l2m_meta_policy/*`).

## Datasets that fit

From the dataset classes (`afabench.datasets`); ACTG from its reference
page, since its file was not present to load.

| Dataset key | Features | Classes | Fits |
| --- | --- | --- | --- |
| `actg` | 23 | 2 | yes |
| `bank_marketing` | 16 | 2 | yes |
| `ckd` | 24 | 2 | yes |
| `cube`, `cube_without_noise`, `cube_nonuniform_costs` | 20 | 8 | yes |
| `diabetes` | 45 | 3 | yes, every feature slot used: `average` placements only permute the features |
| `metabric` | 11 | 6 | yes |
| `miniboone_subset` | 10 | 2 | yes |
| `physionet_challenge_2012` | 41 | 2 | yes |
| `cube_nm`, `cube_nm_without_noise` | 55 | 8 | no |
| `miniboone` | 50 | 2 | no |
| `mnist`, `fashion_mnist`, `synthetic_mnist`, `synthetic_mnist_without_noise` | 784 | 10 | no |
| `imagenette` | 150,528 | 10 | no |

## What was ported, and how it differs

| Thesis change (`CHANGES_meta_l2m.md`) | Here |
| --- | --- |
| 1 Scatter of features and classes, variable h ≤ D and k ≤ K, rejection of > K classes | `TabICLTaskSampler` (`fixed_n_features`, `fixed_n_classes`, `scatter_*`, `draw_padded_task`); the defaults keep the other runs' fixed shapes. One dataset per prior call (thesis `prior_group_size: 1`); a task gives up after 100 draws rather than a batch after 100 calls per task |
| 2 Absent-class masking | `class_masking.py`: `ClassMaskingLTM`, a subclass of the vendored `LTM`, built when the model config has `mask_absent_classes`; `L2MModel.forward` masks by the context too |
| 3 Validation cache key | No counterpart: validation tasks are generated in memory per fit |
| 4 Collapse statistics over available features | Not ported: AFABench does not log the collapse statistics |
| 5 Context size per batch, `eval_num_ctx` | Drawn per micro-batch from the micro-batch's own seed (`BatchShapes`), not the global `random`, so that task workers do not change it |
| 6 Curriculum, per-stage validation and checkpoints, `freeze_embedder` | `meta_pretrain._fit_classifier`; stage checkpoints only with `stage_checkpoint_dir` |
| 7 Level subsampling, backward per level | `meta_steps.predictor_training_step` |
| 8 Accumulation, clipping, cosine schedule, grad-norm logging | `meta_steps`, `meta_pretrain.make_scheduler`; the `random` strategy is not ported |
| 9 Rejection-rate logging | `prior_rejected_fraction`, from the training batches' draws (workers included), not the validation tasks' |
| 10 `afa_select_autoreg` | `policy_select_autoreg` |
| 11 `meta_l2m.yaml`, `num_points_afa` | The pretraining config, `policy_sequence_length` |

Not ported: `temp_decay`, `inner_loop_steps` > 1, `afa_training_strategy:
random`, `running_avg_window` (the window is the checkpoint interval),
training without a phase-1 checkpoint (`from_checkpoint: False`). The
thesis loops do not seed training; here the contract seed seeds the model,
the tasks and the validation tasks.

The vendored `upstream/` code is unchanged; the new steps and loops live in
`meta_steps.py` and `meta_pretrain.py` beside it, and `l2m`, `l2m_synth` and
`l2m_better_synth` call the same code as before.

## Files

| File | Role |
| --- | --- |
| `src/afabench/components/methods/discriminative/l2m/meta_config.py` | `L2MMetaPretrainingConfig`, `L2MMetaStageConfig`, `L2MMetaTrainingConfig`, `LRSchedule`, `Placement` |
| `src/afabench/components/methods/discriminative/l2m/meta_steps.py` | The ported phase-1 and phase-2 training steps |
| `src/afabench/components/methods/discriminative/l2m/meta_pretrain.py` | `pretrain_l2m_meta`: batches, schedules, both phase loops |
| `src/afabench/components/methods/discriminative/l2m/meta_train.py` | `train_l2m_meta`: the dataset adapter |
| `src/afabench/components/methods/discriminative/l2m/meta_afa_method.py` | `L2MMetaAFAMethod`, `draw_placements`, `check_dataset_fits` |
| `src/afabench/components/methods/discriminative/l2m/class_masking.py` | `ClassMaskingLTM`, `mask_absent_class_logits` |
| `src/afabench/components/methods/discriminative/l2m/tabicl_task_sampler.py` | Variable and scattered tasks (changed; defaults as before) |
| `src/afabench/components/methods/discriminative/l2m/models.py` | `mask_absent_classes` in `L2MModel` (changed; off by default) |
| `src/afabench/core/registry.py` | `L2MMetaAFAMethod` bundle entry |
| `scripts/pretrain_model/l2m_meta.py`, `scripts/train_method/l2m_meta.py` | Stage scripts |
| `conf/scripts/pretrain_model/l2m_meta/config.yaml`, `conf/scripts/train_method/l2m_meta/config.yaml` | Stage configs |
| `test/src/afa_discriminative/test_l2m_meta.py`, `test/config/test_l2m_meta_config.py` | Tests |

## Tests

`test/src/afa_discriminative/test_l2m_meta.py` (19 tests) and
`test/config/test_l2m_meta_config.py` (6) check, on CPU:

- padding: each dataset feature and class lands in its placement's slot,
  padded slots hold 0 with `r` = 0, for `fixed` and `average`;
- actions map slots back to dataset features and never choose a padded slot,
  even when the policy scores padding highest; predictions cover the
  dataset's classes and sum to 1; the method survives its bundle;
- datasets wider than the slots are rejected, at the check and in training;
- absent-class masking, the true class kept in the loss, finite losses;
- variable and scattered prior tasks: shapes, `r` constant over rows, 0 on
  padding, reproducible from the seed;
- one backward pass per level gives the single backward pass's gradient;
  two accumulated micro-batches give the mean of their gradients;
- pretraining is identical for two different dataset bundles; curriculum
  stages write their checkpoints and a frozen embedder stays unchanged;
  training changes no parameter;
- the configs resolve the same pretraining values for every dataset key and
  mirror `configs/meta_l2m.yaml`.

The existing L2M tests pass unchanged. A CPU smoke run of the pipeline
(`smoke_test=true`, `execution_file=workflow/profiles/execution/cpu.yaml`,
`methods=[l2m_meta]`, `datasets=[cube]`, realization 0) ran every stage with
the real 45 × 8 architecture; a second run reused that pretrained bundle,
copied as above, for `metabric` without a `pretrain_model` job.

## Open questions

1. **Policy phase in pretraining.** The policy is trained in the
   pretraining stage, not the training stage, so that it is trained once.
   The training stage then fits nothing. Keep, or train the policy per
   dataset as the other L2M runs do?
2. **Frozen encoder in phase 2.** Phase 2 freezes the embedder and the
   encoder, as the thesis loop `sim_train_afa` does; the other L2M runs train
   every parameter (`real_train_afa`). `policy_freeze_classifier` freezes the
   classifier head as well. Is the thesis behaviour the intended one?
3. **One model per pipeline.** The pipeline has no pretrained model shared by
   datasets, so the bundle is copied (above). A pipeline option for a
   dataset-independent pretrained model would remove the copying; it is not
   implemented.
4. **Walltime and resumption.** Pretraining runs both phases in one job and
   cannot resume from a checkpoint. At 100,000 steps per phase this probably
   exceeds a site's job limit; `n_steps` and `policy_n_steps` are
   placeholders, and no site profile has a walltime rule for `l2m_meta`.
5. **Placement averaging permutes classes too.** `average` draws random class
   slots as well as feature slots, as the pretraining tasks scatter both.
   Keep, or average over feature placements only?
6. **Prediction output.** `predict` returns the log of the averaged class
   probabilities of the dataset's slots. With `fixed` this is the softmax of
   the dataset's slots only; probability on other slots is dropped and the
   rest renormalized.
7. **Seeds of the shape draws.** Context sizes and curriculum row counts come
   from each micro-batch's seed, not from the global `random` generator of
   the thesis loops, so the stream of shapes differs from the thesis run's,
   with the same distribution. The validation tasks use the contract seed,
   not the thesis `train_seed: 42`.
8. **Rejection counting.** `prior_rejected_fraction` counts the training
   batches' prior draws, with failed prior calls as rejected datasets; the
   thesis sampler also counts its validation tasks. A task gives up after 100
   draws, the thesis batch after 100 calls per task.
9. **Hard budgets.** `train_hard_budget` is the largest evaluation hard budget
   of each fitting dataset. L2M's policy does not depend on it.
