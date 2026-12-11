"""
Configs of `l2m_meta`: one L2M model for every dataset that fits its width.

Ported from the thesis repository's `meta-l2m-padding` branch
(`configs/meta_l2m.yaml`, `configs/README.md`); the comment on each field
names the key there. The pretraining stage runs both of that branch's
phases on the TabICL v1 task prior, without reading the dataset: phase 1
pretrains the classifier (`--mode train`), phase 2 the policy
(`--mode train_afa`). The training stage fits nothing; it pads a dataset
into the model's input width and class slots and stores its context set
(`meta_train.py`).
"""

from dataclasses import dataclass
from enum import StrEnum

from afabench.components.methods.discriminative.l2m.config import (
    L2MArchitectureConfig,
    TabICLPriorType,
)
from afabench.components.methods.discriminative.l2m.tabicl_task_sampler import (
    MAX_PRIOR_CLASSES,
)
from afabench.fit.contract import (
    PretrainingContract,
    TrainingContract,
    store_contract_config,
)


class LRSchedule(StrEnum):
    """A learning-rate schedule after its linear warm-up; values are names."""

    # Linear decay to 0, as `transformers.get_linear_schedule_with_warmup`.
    linear = "linear"
    # Cosine decay to 0, as `transformers.get_cosine_schedule_with_warmup`.
    cosine = "cosine"
    # No warm-up and no decay (the branch's `scheduler_afa: None`).
    constant = "constant"


class Placement(StrEnum):
    """Where a dataset's features and classes go in the model's slots."""

    # Features in their order in the first slots, classes likewise.
    fixed = "fixed"
    # `n_placements` random slot subsets; outputs are averaged over them.
    average = "average"


# Not frozen: OmegaConf would make the nested node read-only.
@dataclass(kw_only=True)
class L2MMetaStageConfig:
    """
    One stage of the optional phase-1 curriculum (`curriculum`).

    A stage has either a fixed `sequence_length` (`num_points`) or a range
    `sequence_length_min`..`sequence_length_max`
    (`num_points_min`/`num_points_max`), drawn once per micro-batch,
    log-uniformly with `log_uniform`. `lr`, `warmup_steps` and
    `lr_schedule` default to the top-level values. `freeze_embedder` freezes
    the token embedder only. `validation_sequence_length`
    (`eval_num_points`) is the row count of the stage's own validation
    tasks; it defaults to the fixed length, or to `sequence_length_min`.
    """

    n_steps: int
    sequence_length: int | None = None
    sequence_length_min: int | None = None
    sequence_length_max: int | None = None
    log_uniform: bool = False
    lr: float | None = None
    warmup_steps: int | None = None
    lr_schedule: LRSchedule | None = None
    freeze_embedder: bool = False
    validation_sequence_length: int | None = None

    def __post_init__(self) -> None:
        if self.n_steps < 1:
            msg = f"curriculum stage n_steps={self.n_steps} must be at least 1"
            raise ValueError(msg)
        ranged = (self.sequence_length_min, self.sequence_length_max)
        has_range = None not in ranged
        partial_range = not has_range and ranged != (None, None)
        if (self.sequence_length is not None) == has_range or partial_range:
            msg = (
                "A curriculum stage needs either sequence_length or both "
                f"sequence_length_min and sequence_length_max; got "
                f"{self.sequence_length}, {ranged}"
            )
            raise ValueError(msg)
        minimum, maximum = ranged
        if minimum is not None and maximum is not None and maximum < minimum:
            msg = (
                f"sequence_length_max={maximum} is below "
                f"sequence_length_min={minimum}"
            )
            raise ValueError(msg)

    @property
    def shortest_sequence(self) -> int:
        length = self.sequence_length or self.sequence_length_min
        assert length is not None
        return length

    @property
    def validation_rows(self) -> int:
        return self.validation_sequence_length or self.shortest_sequence


def _check_positive(**values: int) -> None:
    for name, value in values.items():
        if value < 1:
            msg = f"{name}={value} must be at least 1"
            raise ValueError(msg)


@dataclass(frozen=True, kw_only=True)
class L2MMetaPretrainingConfig(PretrainingContract):
    """Both phases of the branch's `meta_l2m` run; see the module docstring."""

    # Model input width (`feature_dim`, D) and class slots (`label_dim`, K).
    input_width: int
    n_class_slots: int
    mask_absent_classes: bool
    architecture: L2MArchitectureConfig
    # The TabICL v1 prior: sub-priors, whether every task has exactly
    # `input_width` features or `n_class_slots` classes
    # (`prior_fix_num_features`, `prior_fix_num_classes`), whether the
    # features and classes go to random slots (`prior_scatter_*`).
    prior_type: TabICLPriorType
    fixed_n_features: bool
    fixed_n_classes: bool
    scatter_features: bool
    scatter_classes: bool
    # Processes generating tasks ahead of use; 0 generates them in the fit.
    task_workers: int
    # Tasks per micro-batch, and micro-batches per optimizer step.
    batch_size: int
    grad_accum_steps: int
    # Context instances of a task, drawn per micro-batch (`num_ctx_min`,
    # `num_ctx_max`, `num_ctx_log_uniform`), and of the validation tasks
    # (`eval_num_ctx`).
    n_context_min: int
    n_context_max: int
    n_context_log_uniform: bool
    validation_n_context: int
    n_validation_tasks: int
    mixed_precision: bool
    # Clip every optimizer step's gradient norm to this; None does not.
    max_grad_norm: float | None
    # Phase 1. `sequence_length` is `num_points`, rows per task; `n_steps`
    # counts optimizer steps.
    sequence_length: int
    n_steps: int
    lr: float
    lr_schedule: LRSchedule
    warmup_steps: int
    checkpoint_interval: int
    # Loss on this many random levels of the D + 1 per step; None = all.
    levels_per_step: int | None
    backward_per_level: bool
    # Replaces the single stage of the four keys above (except the
    # interval) when set.
    curriculum: list[L2MMetaStageConfig] | None
    # Folder for each curriculum stage's best and last weights; None keeps
    # them in memory only.
    stage_checkpoint_dir: str | None
    # Phase 2 (`num_points_afa`, `num_steps_afa`, `lr_selector`,
    # `lr_backbone`, `scheduler_afa`, `num_steps_afa_warmup`, `temp`,
    # `checkpoint_interval_afa`, `afa_select_autoreg`). The embedder and
    # encoder are frozen; the classifier head trains at `backbone_lr`
    # unless `policy_freeze_classifier` (the branch's `freeze_encoder`).
    policy_sequence_length: int
    policy_n_steps: int
    policy_lr: float
    backbone_lr: float
    policy_lr_schedule: LRSchedule
    policy_warmup_steps: int
    temperature: float
    policy_checkpoint_interval: int
    policy_select_autoreg: bool
    policy_freeze_classifier: bool
    # Not in the thesis branch; the defaults keep its behaviour. Train the
    # token embedder and the encoder in phase 2 as well, at `backbone_lr`,
    # as upstream's `real_train_afa` does.
    policy_train_encoder: bool = False
    # Score the policy on this many of the D acquisition states of a task's
    # random trajectory, scaled to an unbiased estimate of the all-state
    # loss; None scores all D, as the thesis branch.
    policy_levels_per_step: int | None = None
    # Start from this existing l2m_meta pretrained model bundle instead of
    # a new model; with n_steps 0 (and no curriculum) phase 1 is skipped and
    # only the policy trains. `init_reset_policy` draws the policy head anew.
    init_from: str | None = None
    init_reset_policy: bool = True

    @property
    def skips_classifier(self) -> bool:
        """Whether phase 1 is skipped: a loaded model and no phase-1 steps."""
        return (
            self.init_from is not None
            and self.n_steps == 0
            and self.curriculum is None
        )

    def __post_init__(self) -> None:
        _check_positive(
            input_width=self.input_width,
            batch_size=self.batch_size,
            grad_accum_steps=self.grad_accum_steps,
            n_context_min=self.n_context_min,
            validation_n_context=self.validation_n_context,
            n_validation_tasks=self.n_validation_tasks,
            checkpoint_interval=self.checkpoint_interval,
            policy_checkpoint_interval=self.policy_checkpoint_interval,
        )
        if self.n_steps < 1 and not self.skips_classifier:
            msg = (
                f"n_steps={self.n_steps} must be at least 1; 0 only skips "
                f"phase 1 with init_from set and no curriculum"
            )
            raise ValueError(msg)
        if (
            self.policy_levels_per_step is not None
            and self.policy_levels_per_step < 1
        ):
            msg = (
                f"policy_levels_per_step={self.policy_levels_per_step} "
                f"must be at least 1"
            )
            raise ValueError(msg)
        if not 2 <= self.n_class_slots <= MAX_PRIOR_CLASSES:
            msg = (
                f"n_class_slots={self.n_class_slots} must be between 2 and "
                f"{MAX_PRIOR_CLASSES}, the class counts of the TabICL v1 prior"
            )
            raise ValueError(msg)
        if self.n_context_max < self.n_context_min:
            msg = (
                f"n_context_max={self.n_context_max} is below "
                f"n_context_min={self.n_context_min}"
            )
            raise ValueError(msg)
        if self.task_workers < 0:
            msg = f"task_workers={self.task_workers} must not be negative"
            raise ValueError(msg)
        if self.policy_n_steps < 0:
            msg = f"policy_n_steps={self.policy_n_steps} must not be negative"
            raise ValueError(msg)
        if self.levels_per_step is not None and self.levels_per_step < 1:
            msg = f"levels_per_step={self.levels_per_step} must be at least 1"
            raise ValueError(msg)
        if self.max_grad_norm is not None and not self.max_grad_norm > 0:
            msg = f"max_grad_norm={self.max_grad_norm} must be positive"
            raise ValueError(msg)
        if self.policy_lr_schedule is not LRSchedule.constant and (
            self.policy_warmup_steps < 0
        ):
            msg = f"policy_warmup_steps={self.policy_warmup_steps} is negative"
            raise ValueError(msg)
        self._check_rows()

    def _check_rows(self) -> None:
        """Every task needs a query instance beyond its largest context."""
        rows = {
            "sequence_length": self.sequence_length,
            "policy_sequence_length": self.policy_sequence_length,
        }
        for index, stage in enumerate(self.curriculum or []):
            rows[f"curriculum[{index}] shortest sequence"] = (
                stage.shortest_sequence
            )
            rows[f"curriculum[{index}] validation sequence"] = (
                stage.validation_rows
            )
        for name, length in rows.items():
            if length <= max(self.n_context_max, self.validation_n_context):
                msg = (
                    f"{name}={length} must exceed the largest context set, "
                    f"n_context_max={self.n_context_max} and "
                    f"validation_n_context={self.validation_n_context}"
                )
                raise ValueError(msg)

    @property
    def stages(self) -> list[L2MMetaStageConfig]:
        """The phase-1 stages: the curriculum, or the single top-level one."""
        if self.curriculum is not None:
            return self.curriculum
        return [
            L2MMetaStageConfig(
                n_steps=self.n_steps,
                sequence_length=self.sequence_length,
                lr=self.lr,
                warmup_steps=self.warmup_steps,
                lr_schedule=self.lr_schedule,
            )
        ]


store_contract_config(
    name="pretrain_l2m_meta", config_class=L2MMetaPretrainingConfig
)


@dataclass(frozen=True, kw_only=True)
class L2MMetaTrainingConfig(TrainingContract):
    """The dataset adapter: no fitting, only the context set and placement."""

    # Validation-split instances stored as the context set; capped at the
    # split's size. The pretraining stage draws 10..256 context instances.
    context_set_size: int
    placement: Placement
    # Random placements averaged over with `average`; 1 with `fixed`.
    n_placements: int

    def __post_init__(self) -> None:
        _check_positive(
            context_set_size=self.context_set_size,
            n_placements=self.n_placements,
        )
        if self.placement is Placement.fixed and self.n_placements != 1:
            msg = (
                f"n_placements={self.n_placements} needs placement=average; "
                f"placement=fixed has one placement"
            )
            raise ValueError(msg)


store_contract_config(
    name="train_l2m_meta", config_class=L2MMetaTrainingConfig
)
