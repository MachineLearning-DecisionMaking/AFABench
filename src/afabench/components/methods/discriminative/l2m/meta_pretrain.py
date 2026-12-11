"""
`l2m_meta` pretraining: both phases of the thesis branch's `meta_l2m` run.

The loops follow `sim_train` and `sim_train_afa` (`src/experiments/sim.py`
on the thesis repository's `meta-l2m-padding` branch), on tasks from the
TabICL v1 task prior with up to `input_width` features and
`n_class_slots` classes. The evaluation dataset is never read, so the
same config and seed give the same pretrained model on every dataset key.

Phase 1 trains the classifier with `meta_steps.predictor_training_step`,
in one stage or a curriculum of stages. A stage recreates the optimizer
and its warm-up schedule (linear or cosine decay), may freeze the token
embedder, and keeps its own best validation state; step numbers run on
across stages. At step 0, every `checkpoint_interval` steps and, with a
curriculum, at a stage's last step, the stage's fixed validation tasks are
scored. Phase 2 starts from the best state of the last stage, freezes the
embedder and the encoder, and trains the policy head (and the classifier
head unless `policy_freeze_classifier`) with
`meta_steps.afa_training_step`; its best validation state is the
pretrained model.

Every micro-batch has its own context size, and a ranged curriculum stage
its own row count, both drawn from the micro-batch's seed rather than from
the global `random` generator as in the branch, so that a batch does not
depend on which task worker generates it. Validation tasks are generated
once in memory; the branch's validation cache, and so its cache key, has
no counterpart here.
"""

import logging
import math
import random
from collections import Counter, deque
from collections.abc import Callable, Generator, Iterator, Sequence
from contextlib import AbstractContextManager, contextmanager
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path
from typing import Any, override

import torch
from numpy.random import SeedSequence
from torch.utils.data import DataLoader, Dataset

from afabench.components.methods.discriminative.l2m.meta_config import (
    L2MMetaPretrainingConfig,
    L2MMetaStageConfig,
    LRSchedule,
)
from afabench.components.methods.discriminative.l2m.meta_steps import (
    MicroStep,
    afa_training_step,
    predictor_training_step,
)
from afabench.components.methods.discriminative.l2m.models import (
    L2MModel,
    UpstreamBatch,
    label_dim,
)
from afabench.components.methods.discriminative.l2m.pretrain import (
    linear_schedule_with_warmup,
)
from afabench.components.methods.discriminative.l2m.resource_monitor import (
    ResourceMonitor,
)
from afabench.components.methods.discriminative.l2m.tabicl_task_sampler import (
    TabICLTaskSampler,
    batch_seed,
)
from afabench.components.methods.discriminative.l2m.upstream.experiment_utils import (
    eval as upstream_eval,
)
from afabench.components.methods.discriminative.l2m.upstream.experiment_utils import (
    eval_afa,
)
from afabench.components.methods.discriminative.l2m.upstream.ltm import LTM
from afabench.components.methods.discriminative.l2m.upstream.utils import (
    ConcreteSelector,
)
from afabench.components.methods.discriminative.l2m.upstream_fit import (
    UpstreamAccelerator,
)
from afabench.core.bundle_system.bundle import load_bundle
from afabench.fit.inputs import FitInputs

log = logging.getLogger(__name__)

# Seed of the random acquisitions the policy's validation is compared with.
_RANDOM_POLICY_SEED = 0
# The phases' own streams of seeded batches.
CLASSIFIER_STREAM = 0
POLICY_STREAM = 1
# Spawn key of a batch's shape draws, apart from its tasks' seed.
_SHAPE_KEY = 1

type MetricLogger = Callable[[dict[str, float]], None]
type ModelState = dict[str, torch.Tensor]


@dataclass(frozen=True, kw_only=True)
class BatchShape:
    """Rows per task and context instances of one micro-batch."""

    rows: int
    n_context: int


def draw_size(
    minimum: int, maximum: int, *, log_uniform: bool, rng: random.Random
) -> int:
    """
    One integer in [minimum, maximum], as the branch's `draw_size`.

    Log-uniform is the floor of exp(U(log minimum, log(maximum + 1))).
    """
    if minimum < 1 or maximum < minimum:
        msg = f"need 1 <= minimum <= maximum, got {minimum}, {maximum}"
        raise ValueError(msg)
    if log_uniform:
        value = int(
            math.exp(rng.uniform(math.log(minimum), math.log(maximum + 1)))
        )
        return min(max(value, minimum), maximum)
    return rng.randint(minimum, maximum)


class BatchShapes:
    """The shape of every micro-batch of a phase, from its seed alone."""

    def __init__(
        self,
        cfg: L2MMetaPretrainingConfig,
        stages: Sequence[L2MMetaStageConfig],
        *,
        stream: int,
    ) -> None:
        self.cfg: L2MMetaPretrainingConfig = cfg
        self.stages: list[L2MMetaStageConfig] = list(stages)
        self.stream: int = stream
        # The first optimizer step after each stage.
        self.stage_ends: list[int] = []
        total = 0
        for stage in self.stages:
            total += stage.n_steps
            self.stage_ends.append(total)

    @property
    def n_micro_batches(self) -> int:
        return self.stage_ends[-1] * self.cfg.grad_accum_steps

    def __call__(self, index: int) -> BatchShape:
        step = index // self.cfg.grad_accum_steps
        stage = next(
            stage
            for stage, end in zip(self.stages, self.stage_ends, strict=True)
            if step < end
        )
        rng = random.Random(
            int(
                SeedSequence(
                    [self.cfg.seed, self.stream, index, _SHAPE_KEY]
                ).generate_state(1)[0]
            )
        )
        rows = stage.sequence_length
        if rows is None:
            assert stage.sequence_length_min is not None
            assert stage.sequence_length_max is not None
            rows = draw_size(
                stage.sequence_length_min,
                stage.sequence_length_max,
                log_uniform=stage.log_uniform,
                rng=rng,
            )
        n_context = draw_size(
            self.cfg.n_context_min,
            self.cfg.n_context_max,
            log_uniform=self.cfg.n_context_log_uniform,
            rng=rng,
        )
        return BatchShape(rows=rows, n_context=n_context)


@dataclass(frozen=True, kw_only=True)
class PriorDraws:
    """Datasets a micro-batch drew from the prior, and how many it kept."""

    drawn: int
    accepted: int


class _MetaBatchStream(Dataset[tuple[UpstreamBatch, PriorDraws]]):
    """A phase's micro-batches by index, each under its own seed."""

    def __init__(
        self,
        sampler: TabICLTaskSampler,
        shapes: BatchShapes,
        *,
        batch_size: int,
        seed: int,
    ) -> None:
        self.sampler: TabICLTaskSampler = sampler
        self.shapes: BatchShapes = shapes
        self.batch_size: int = batch_size
        self.seed: int = seed

    def __len__(self) -> int:
        return self.shapes.n_micro_batches

    @override
    def __getitem__(self, index: int) -> tuple[UpstreamBatch, PriorDraws]:
        shape = self.shapes(index)
        # Failed prior calls count as drawn datasets, as in the branch.
        before = self.sampler.n_drawn + self.sampler.rejections["failed"]
        accepted_before = self.sampler.n_accepted
        batch = self.sampler.sample(
            batch_size=self.batch_size,
            num_ctx=shape.n_context,
            max_num_points=shape.rows,
            num_observed=self.sampler.n_features,
            seed=batch_seed(self.seed, self.shapes.stream, index),
        )
        after = self.sampler.n_drawn + self.sampler.rejections["failed"]
        return batch, PriorDraws(
            drawn=after - before,
            accepted=self.sampler.n_accepted - accepted_before,
        )


@contextmanager
def meta_task_batches(
    sampler: TabICLTaskSampler,
    shapes: BatchShapes,
    *,
    batch_size: int,
    seed: int,
    device: torch.device,
    n_workers: int,
) -> Generator[Iterator[tuple[UpstreamBatch, PriorDraws]]]:
    """Generate a phase's micro-batches in `n_workers` processes ahead of use."""
    loader = DataLoader(
        _MetaBatchStream(sampler, shapes, batch_size=batch_size, seed=seed),
        batch_size=None,
        num_workers=n_workers,
        prefetch_factor=2 if n_workers > 0 else None,
    )

    def on_device() -> Generator[tuple[UpstreamBatch, PriorDraws]]:
        for batch, draws in loader:
            yield (
                {name: value.to(device) for name, value in batch.items()},
                draws,
            )

    batches = on_device()
    try:
        yield batches
    finally:
        batches.close()


def cosine_schedule_with_warmup(
    step: int, *, warmup_steps: int, n_steps: int
) -> float:
    """Scale the learning rate as `transformers.get_cosine_schedule_with_warmup`."""
    if step < warmup_steps:
        return step / max(1, warmup_steps)
    progress = (step - warmup_steps) / max(1, n_steps - warmup_steps)
    return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))


def make_scheduler(
    optimizer: torch.optim.Optimizer,
    schedule: LRSchedule,
    *,
    warmup_steps: int,
    n_steps: int,
) -> torch.optim.lr_scheduler.LambdaLR | None:
    """Build the schedule's `LambdaLR`; None for a constant learning rate."""
    match schedule:
        case LRSchedule.constant:
            return None
        case LRSchedule.linear:
            factor = linear_schedule_with_warmup
        case LRSchedule.cosine:
            factor = cosine_schedule_with_warmup
    return torch.optim.lr_scheduler.LambdaLR(
        optimizer, partial(factor, warmup_steps=warmup_steps, n_steps=n_steps)
    )


def validation_tasks(
    sampler: TabICLTaskSampler,
    cfg: L2MMetaPretrainingConfig,
    *,
    rows: int,
    device: torch.device,
) -> dict[str, UpstreamBatch]:
    """
    Upstream's `gen_evalset` with the branch's fixed `eval_num_ctx`.

    The full tasks and the same tasks with a random query mask, as the
    vendored `eval` and `eval_afa` read them.
    """
    batch = sampler.sample(
        batch_size=cfg.n_validation_tasks,
        num_ctx=cfg.validation_n_context,
        max_num_points=rows,
        device=device,
        num_observed=cfg.input_width,
        seed=cfg.seed,
    )
    return {"full": batch, "eval": sampler.mask_features(batch)}


class _RunningLoss:
    """The branch's logged train loss: the mean of the last `window` steps."""

    def __init__(self, window: int) -> None:
        self.losses: deque[float] = deque(maxlen=window)

    def add(self, loss: float) -> None:
        self.losses.append(loss)

    @property
    def mean(self) -> float:
        return sum(self.losses) / len(self.losses)


class _PriorDrawCount:
    def __init__(self) -> None:
        self.counts: Counter[str] = Counter()

    def add(self, draws: PriorDraws) -> None:
        self.counts["drawn"] += draws.drawn
        self.counts["accepted"] += draws.accepted

    @property
    def rejected_fraction(self) -> float:
        drawn = self.counts["drawn"]
        return 1.0 - self.counts["accepted"] / drawn if drawn else 0.0


@dataclass(kw_only=True)
class _Best:
    loss: float = math.inf
    state: ModelState | None = None

    def offer(self, loss: float, model: L2MModel) -> bool:
        if not loss < self.loss:
            return False
        self.loss = loss
        self.state = {
            name: tensor.detach().clone()
            for name, tensor in model.state_dict().items()
        }
        return True


def _require_state(best: _Best, phase: str) -> ModelState:
    # Step 0 always validates; a non-finite loss there keeps no state.
    if best.state is None:
        msg = f"L2M meta {phase} never reached a finite validation loss"
        raise RuntimeError(msg)
    return best.state


def _save_stage_state(
    directory: Path, name: str, model: L2MModel, state: ModelState
) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    prefix = "ltm."
    torch.save(
        {
            "model_config": model.model_config,
            "state_dict": {
                key.removeprefix(prefix): value for key, value in state.items()
            },
        },
        directory / name,
    )


@dataclass(kw_only=True)
class _Fit:
    """What both phases share: model, sampler, accelerator and logging."""

    cfg: L2MMetaPretrainingConfig
    model: L2MModel
    sampler: TabICLTaskSampler
    accelerator: UpstreamAccelerator
    device: torch.device
    metric_logger: MetricLogger | None
    monitor: ResourceMonitor

    def batches(
        self, shapes: BatchShapes
    ) -> AbstractContextManager[Iterator[tuple[UpstreamBatch, PriorDraws]]]:
        return meta_task_batches(
            self.sampler,
            shapes,
            batch_size=self.cfg.batch_size,
            seed=self.cfg.seed,
            device=self.device,
            n_workers=self.cfg.task_workers,
        )

    def log(self, phase: str, metrics: dict[str, float]) -> None:
        # Usage since the previous log line, last so that readers of the
        # earlier fields are unaffected.
        metrics = {**metrics, **self.monitor.interval_summary()}
        log.info(
            "L2M meta %s step %d: %s",
            phase,
            int(metrics["step"]),
            ", ".join(
                f"{name} {value:.6g}"
                for name, value in metrics.items()
                if name != "step"
            ),
        )
        if self.metric_logger is not None:
            self.metric_logger(
                {
                    f"l2m_meta_{phase}/{name}": value
                    for name, value in metrics.items()
                }
            )


def pretrain_l2m_meta(
    cfg: L2MMetaPretrainingConfig,
    metric_logger: MetricLogger | None = None,
    *,
    inputs: FitInputs | None = None,
) -> L2MModel:
    """
    Pretrain the `l2m_meta` model; `inputs` are not read.

    The fit contract hands every pretraining stage its dataset bundles;
    this one ignores them, so that its model does not depend on the dataset
    key it was launched for.
    """
    del inputs
    device = torch.device(cfg.device)
    torch.manual_seed(cfg.seed)
    model = L2MModel.build(
        cfg.input_width,
        cfg.n_class_slots,
        **asdict(cfg.architecture),
        mask_absent_classes=cfg.mask_absent_classes,
    ).to(device)
    if cfg.init_from is not None:
        _load_initial_state(model, cfg)
    fit = _Fit(
        cfg=cfg,
        model=model,
        sampler=TabICLTaskSampler(
            n_features=cfg.input_width,
            n_classes=cfg.n_class_slots,
            label_dim=label_dim(cfg.n_class_slots),
            prior_type=cfg.prior_type,
            fixed_n_features=cfg.fixed_n_features,
            fixed_n_classes=cfg.fixed_n_classes,
            scatter_features=cfg.scatter_features,
            scatter_classes=cfg.scatter_classes,
        ),
        accelerator=UpstreamAccelerator(
            device, mixed_precision=cfg.mixed_precision
        ),
        device=device,
        metric_logger=metric_logger,
        monitor=ResourceMonitor(device),
    )
    log.info(
        "L2M meta resources: %s, %d task worker processes",
        fit.monitor.describe(),
        cfg.task_workers,
    )
    with fit.monitor, fit.accelerator.prepared(model):
        if not cfg.skips_classifier:
            model.load_state_dict(_fit_classifier(fit))
        if cfg.policy_n_steps:
            model.load_state_dict(_fit_policy(fit))
    for parameter in model.parameters():
        parameter.requires_grad = True
    return model.cpu().eval()


def _load_initial_state(
    model: L2MModel, cfg: L2MMetaPretrainingConfig
) -> None:
    """
    Load `cfg.init_from` into `model`, which must have the same config.

    With `init_reset_policy` the policy head keeps the fresh, seeded
    initialization of `model`, so that a policy trains from scratch on the
    loaded classifier.
    """
    assert cfg.init_from is not None
    loaded = load_bundle(
        Path(cfg.init_from), expect=L2MModel, device=model.device
    ).obj
    if loaded.model_config != model.model_config:
        msg = (
            f"init_from={cfg.init_from!r} has the model config "
            f"{loaded.model_config}, not this config's {model.model_config}"
        )
        raise ValueError(msg)
    state = loaded.state_dict()
    if cfg.init_reset_policy:
        fresh = model.state_dict()
        state = {
            name: fresh[name] if name.startswith("ltm.selector.") else tensor
            for name, tensor in state.items()
        }
    model.load_state_dict(state)
    log.info(
        "L2M meta: loaded %s (policy head %s)",
        cfg.init_from,
        "drawn anew" if cfg.init_reset_policy else "loaded",
    )


def _random_policy_validation_loss(
    upstream: dict[str, Any],
    sampler: TabICLTaskSampler,
    ltm: LTM,
    temperature: float,
) -> float:
    """
    Compute the vendored `eval_afa` loss with random acquisitions.

    The same validation tasks and starting masks, one random available
    feature per query instead of the policy's; a fixed generator draws the
    same features at every validation, so the value moves only with the
    classifier head.
    """
    eval_batch = upstream["eval_sets"]["afa"]["eval"]
    full_batch = upstream["eval_sets"]["afa"]["full"]
    mask = eval_batch["maskt"]
    available = (1 - mask) * eval_batch["rt"]
    has_available = (available.sum(dim=-1) > 0).float().unsqueeze(-1)
    generator = torch.Generator().manual_seed(_RANDOM_POLICY_SEED)
    random_logits = torch.randn(mask.shape, generator=generator).to(
        mask.device
    )
    khot = ConcreteSelector()(
        random_logits,
        temp=temperature,
        deterministic=True,
        feature_groups=sampler.feature_groups,
        available=available,
    )
    outs = ltm(
        sampler.mask_features(full_batch, mask=torch.max(mask, khot)),
        reduce_ll=False,
    )
    loss = (outs["loss"] * has_available).sum() / (has_available.sum() + 1e-8)
    return float(loss)


def _fit_classifier(fit: _Fit) -> ModelState:
    """Phase 1; returns the best state of the last stage."""
    cfg, model = fit.cfg, fit.model
    ltm = model.ltm
    stages = cfg.stages
    has_curriculum = cfg.curriculum is not None
    shapes = BatchShapes(cfg, stages, stream=CLASSIFIER_STREAM)
    running = _RunningLoss(cfg.checkpoint_interval)
    prior_draws = _PriorDrawCount()
    selector_fn = ConcreteSelector()
    best = _Best()
    step = 0
    model.train()
    with fit.batches(shapes) as batches:
        for stage_index, stage in enumerate(stages):
            validation_rows = (
                stage.validation_rows
                if has_curriculum
                else cfg.sequence_length
            )
            upstream = {
                "eval_batch_size": cfg.n_validation_tasks,
                "eval_sets": {
                    "predictor": validation_tasks(
                        fit.sampler,
                        cfg,
                        rows=validation_rows,
                        device=fit.device,
                    )
                },
            }
            best = _Best()
            for parameter in ltm.embedder.parameters():
                parameter.requires_grad = not stage.freeze_embedder
            optimizer = torch.optim.Adam(
                [p for p in model.parameters() if p.requires_grad],
                lr=cfg.lr if stage.lr is None else stage.lr,
            )
            scheduler = make_scheduler(
                optimizer,
                stage.lr_schedule or cfg.lr_schedule,
                warmup_steps=(
                    cfg.warmup_steps
                    if stage.warmup_steps is None
                    else stage.warmup_steps
                ),
                n_steps=stage.n_steps,
            )
            if has_curriculum:
                log.info(
                    "L2M meta stage %d from step %d: %s",
                    stage_index,
                    step,
                    stage,
                )
            for stage_step in range(stage.n_steps):
                loss, grad_norm = 0.0, math.nan
                for index in range(cfg.grad_accum_steps):
                    batch, draws = next(batches)
                    prior_draws.add(draws)
                    result = predictor_training_step(
                        ltm,
                        fit.sampler,
                        batch,
                        optimizer,
                        scheduler,
                        fit.accelerator,
                        selector_fn,
                        n_features=cfg.input_width,
                        micro_step=MicroStep(
                            index=index, count=cfg.grad_accum_steps
                        ),
                        max_grad_norm=cfg.max_grad_norm,
                        levels_per_step=cfg.levels_per_step,
                        backward_per_level=cfg.backward_per_level,
                    )
                    loss += result.loss
                    if result.grad_norm is not None:
                        grad_norm = result.grad_norm
                running.add(loss / cfg.grad_accum_steps)
                last_stage_step = stage_step == stage.n_steps - 1
                if step % cfg.checkpoint_interval == 0 or (
                    has_curriculum and last_stage_step
                ):
                    with torch.no_grad():
                        validation_loss, _ = upstream_eval(
                            upstream, fit.sampler, ltm, fit.accelerator
                        )
                    model.train()
                    best.offer(float(validation_loss), model)
                    fit.log(
                        "classifier",
                        {
                            "step": float(step),
                            "stage": float(stage_index),
                            "train_loss": running.mean,
                            "step_train_loss": loss / cfg.grad_accum_steps,
                            "val_loss": float(validation_loss),
                            "val_rows": float(validation_rows),
                            "grad_norm": grad_norm,
                            "lr": optimizer.param_groups[0]["lr"],
                            "prior_rejected_fraction": (
                                prior_draws.rejected_fraction
                            ),
                        },
                    )
                step += 1
            if has_curriculum and cfg.stage_checkpoint_dir is not None:
                directory = Path(cfg.stage_checkpoint_dir)
                _save_stage_state(
                    directory,
                    f"best_model_stage{stage_index}.pt",
                    model,
                    _require_state(best, f"stage {stage_index}"),
                )
                _save_stage_state(
                    directory,
                    f"last_model_stage{stage_index}.pt",
                    model,
                    model.state_dict(),
                )
    return _require_state(best, "pretraining")


def _fit_policy(fit: _Fit) -> ModelState:
    """Phase 2 from the classifier's best state; returns its best state."""
    cfg, model = fit.cfg, fit.model
    ltm = model.ltm
    # The branch's `sim_train_afa`: the embedder and the encoder stay
    # frozen; `freeze_encoder: False` trains the classifier head too.
    # `policy_train_encoder` trains them as well, as `real_train_afa`.
    for parameter in model.parameters():
        parameter.requires_grad = cfg.policy_train_encoder
    for parameter in ltm.selector.parameters():
        parameter.requires_grad = True
    for parameter in ltm.predictor.parameters():
        parameter.requires_grad = not cfg.policy_freeze_classifier
    policy_parameters = list(ltm.selector.parameters())
    policy_ids = {id(parameter) for parameter in policy_parameters}
    optimizer = torch.optim.Adam(
        [
            {"params": policy_parameters, "lr": cfg.policy_lr},
            {
                "params": [
                    parameter
                    for parameter in model.parameters()
                    if id(parameter) not in policy_ids
                ],
                "lr": cfg.backbone_lr,
            },
        ]
    )
    scheduler = make_scheduler(
        optimizer,
        cfg.policy_lr_schedule,
        warmup_steps=cfg.policy_warmup_steps,
        n_steps=cfg.policy_n_steps,
    )
    stage = L2MMetaStageConfig(
        n_steps=cfg.policy_n_steps, sequence_length=cfg.policy_sequence_length
    )
    shapes = BatchShapes(cfg, [stage], stream=POLICY_STREAM)
    upstream: dict[str, Any] = {
        "eval_batch_size": cfg.n_validation_tasks,
        "eval_sets": {
            "afa": validation_tasks(
                fit.sampler,
                cfg,
                rows=cfg.policy_sequence_length,
                device=fit.device,
            )
        },
    }
    running = _RunningLoss(cfg.policy_checkpoint_interval)
    prior_draws = _PriorDrawCount()
    selector_fn = ConcreteSelector()
    best = _Best()
    model.train()
    with fit.batches(shapes) as batches:
        for step in range(cfg.policy_n_steps):
            loss, grad_norm = 0.0, math.nan
            for index in range(cfg.grad_accum_steps):
                batch, draws = next(batches)
                prior_draws.add(draws)
                result = afa_training_step(
                    ltm,
                    fit.sampler,
                    batch,
                    optimizer,
                    scheduler,
                    fit.accelerator,
                    selector_fn,
                    temperature=cfg.temperature,
                    n_features=cfg.input_width,
                    micro_step=MicroStep(
                        index=index, count=cfg.grad_accum_steps
                    ),
                    max_grad_norm=cfg.max_grad_norm,
                    select_autoreg=cfg.policy_select_autoreg,
                    levels_per_step=cfg.policy_levels_per_step,
                )
                loss += result.loss
                if result.grad_norm is not None:
                    grad_norm = result.grad_norm
            running.add(loss / cfg.grad_accum_steps)
            if step % cfg.policy_checkpoint_interval:
                continue
            with torch.no_grad():
                validation_loss, _ = eval_afa(
                    upstream,
                    fit.sampler,
                    ltm,
                    fit.accelerator,
                    cfg.temperature,
                )
                random_loss = _random_policy_validation_loss(
                    upstream, fit.sampler, ltm, cfg.temperature
                )
            model.train()
            best.offer(float(validation_loss), model)
            fit.log(
                "policy",
                {
                    "step": float(step),
                    "train_loss": running.mean,
                    "step_train_loss": loss / cfg.grad_accum_steps,
                    "val_loss": float(validation_loss),
                    # The same validation with random acquisitions: the
                    # policy has learned something only below it.
                    "val_loss_random": random_loss,
                    "grad_norm": grad_norm,
                    "lr": optimizer.param_groups[0]["lr"],
                    "prior_rejected_fraction": prior_draws.rejected_fraction,
                },
            )
    return _require_state(best, "policy training")
