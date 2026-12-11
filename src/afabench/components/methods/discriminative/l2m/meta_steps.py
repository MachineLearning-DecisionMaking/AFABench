"""
The training steps of `l2m_meta`, ported from the thesis repository.

They are `predictor_training_step`, `predictor_training_step_levels` and
`afa_training_step` of `src/utils/train_utils.py` on the branch
`meta-l2m-padding`, which extend the vendored upstream steps
(`upstream/train_utils.py`) with:

- gradient accumulation: a step is called once per micro-batch, with
  `micro_step` 0..`n_micro_steps` - 1. Gradients are zeroed at micro-step 0,
  every backward pass is divided by `n_micro_steps`, and the optimizer and
  scheduler step only at the last micro-step;
- `max_grad_norm` clipping before every optimizer step, and the gradient's
  norm before clipping, returned with the loss;
- phase 1: the loss on `levels_per_step` random levels out of the D + 1,
  scaled by (D + 1) / `levels_per_step` and normalized by the points of all
  levels (an unbiased estimate of the all-level mean), and
  `backward_per_level`, one backward pass per level, so that only one
  level's activations are held at a time;
- phase 2: `select_autoreg`, the `autoreg` flag of the policy's forward
  pass. False is the evaluation layout, without labelled query instances
  (the branch's `afa_select_autoreg`, its KNOWN_ISSUES B2).

The branch's `inner_loop_steps` is fixed at 1 here, as in the other L2M
variants, and the policy is trained with its `sequential` strategy only.
The existing variants keep calling the vendored steps unchanged.
"""

from dataclasses import dataclass

import torch
from torch import nn

from afabench.components.methods.discriminative.l2m.models import (
    UpstreamBatch,
)
from afabench.components.methods.discriminative.l2m.upstream.data_utils import (
    RealDataSampler,
)
from afabench.components.methods.discriminative.l2m.upstream.ltm import LTM
from afabench.components.methods.discriminative.l2m.upstream.utils import (
    ConcreteSelector,
)
from afabench.components.methods.discriminative.l2m.upstream_fit import (
    UpstreamAccelerator,
)

type Scheduler = torch.optim.lr_scheduler.LRScheduler
type TargetMask = torch.Tensor


@dataclass(frozen=True, kw_only=True)
class MicroStep:
    """Which micro-batch of an optimizer step a training step is called on."""

    index: int = 0
    count: int = 1

    @property
    def first(self) -> bool:
        return self.index == 0

    @property
    def last(self) -> bool:
        return self.index == self.count - 1


@dataclass(frozen=True, kw_only=True)
class StepResult:
    """
    A training step's loss on its micro-batch, and the gradient's norm.

    The norm, before clipping, is that of the optimizer step and is set
    only on its last micro-step.
    """

    loss: float
    grad_norm: float | None


def gradient_norm(model: nn.Module) -> torch.Tensor:
    """Total L2 norm of every parameter gradient, 0 if there is none."""
    norms = [
        torch.linalg.vector_norm(parameter.grad.detach(), 2)
        for parameter in model.parameters()
        if parameter.grad is not None
    ]
    if not norms:
        return torch.tensor(0.0)
    return torch.linalg.vector_norm(torch.stack(norms), 2)


def update_parameters(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Scheduler | None,
    accelerator: UpstreamAccelerator,
    max_grad_norm: float | None,
) -> float:
    """Clip to `max_grad_norm` if set, step, and return the norm before."""
    if max_grad_norm is None:
        norm = gradient_norm(model)
    else:
        norm = accelerator.clip_grad_norm_(model.parameters(), max_grad_norm)
    optimizer.step()
    if scheduler is not None:
        scheduler.step()
    return float(norm)


def _reveal_random_feature(
    selector_fn: ConcreteSelector,
    batch: UpstreamBatch,
    mask: TargetMask,
    temperature: float,
    feature_groups: object,
) -> TargetMask:
    """Acquire one random feature per query among those still available."""
    available = (1 - mask) * batch["rt"]
    khot = selector_fn(
        torch.randn_like(batch["xt"]),
        temp=temperature,
        deterministic=True,
        feature_groups=feature_groups,
        available=available,
    )
    return torch.max(mask, khot)


def predictor_training_step(
    model: LTM,
    sampler: RealDataSampler,
    batch: UpstreamBatch,
    optimizer: torch.optim.Optimizer,
    scheduler: Scheduler | None,
    accelerator: UpstreamAccelerator,
    selector_fn: ConcreteSelector,
    *,
    n_features: int,
    micro_step: MicroStep,
    max_grad_norm: float | None,
    levels_per_step: int | None,
    backward_per_level: bool,
    temperature: float = 0.1,
) -> StepResult:
    """
    Phase 1: the classifier's loss over random acquisition levels.

    Features are acquired one at a time in random order, from none to all,
    and the queries' loss is summed over the levels where they still have a
    feature to acquire. Without `levels_per_step` and `backward_per_level`
    this is the branch's `predictor_training_step` (upstream's, with
    accumulation and clipping); with either, its
    `predictor_training_step_levels`.
    """
    if levels_per_step is not None or backward_per_level:
        return _predictor_training_step_levels(
            model,
            sampler,
            batch,
            optimizer,
            scheduler,
            accelerator,
            selector_fn,
            n_features=n_features,
            micro_step=micro_step,
            max_grad_norm=max_grad_norm,
            levels_per_step=levels_per_step,
            backward_per_level=backward_per_level,
            temperature=temperature,
        )
    feature_groups = sampler.feature_groups
    total_loss: torch.Tensor | float = 0.0
    total_points: torch.Tensor | float = 0.0
    mask = sampler.initialize_mask(batch)
    if micro_step.first:
        optimizer.zero_grad()
    done = torch.zeros(
        *batch["xt"].shape[:2], 1, dtype=torch.bool, device=batch["xt"].device
    )
    for _ in range(n_features + 1):
        with accelerator.autocast():
            input_batch = sampler.mask_features(batch, mask=mask)
            input_batch = {k: v.detach() for k, v in input_batch.items()}
            outs = model(input_batch, reduce_ll=False)
            done_mask = (~done).float()
            if done_mask.sum() > 0:
                total_loss += (outs["loss"] * done_mask).sum()
                total_points += done_mask.sum()
            else:
                total_loss += torch.tensor(0.0, device=outs["loss"].device)
            done = done | (mask >= batch["rt"]).all(dim=-1, keepdim=True)
            mask = _reveal_random_feature(
                selector_fn,
                input_batch,
                mask,
                temperature,
                feature_groups,
            )
    assert isinstance(total_loss, torch.Tensor)
    accelerator.backward(total_loss / total_points / micro_step.count)
    grad_norm = None
    if micro_step.last:
        grad_norm = update_parameters(
            model, optimizer, scheduler, accelerator, max_grad_norm
        )
    return StepResult(
        loss=float(total_loss.detach().item() / total_points),
        grad_norm=grad_norm,
    )


def _predictor_training_step_levels(
    model: LTM,
    sampler: RealDataSampler,
    batch: UpstreamBatch,
    optimizer: torch.optim.Optimizer,
    scheduler: Scheduler | None,
    accelerator: UpstreamAccelerator,
    selector_fn: ConcreteSelector,
    *,
    n_features: int,
    micro_step: MicroStep,
    max_grad_norm: float | None,
    levels_per_step: int | None,
    backward_per_level: bool,
    temperature: float,
) -> StepResult:
    """
    Phase 1 on a subset of levels and/or with one backward pass per level.

    Every level's mask is built first, since none depends on the model, so
    the normalizer (the not-done points of all levels) is known before the
    first forward pass. Levels without a not-done point are skipped.
    """
    feature_groups = sampler.feature_groups
    n_levels = n_features + 1
    level_masks: list[TargetMask] = []
    level_done_masks: list[torch.Tensor] = []
    mask = sampler.initialize_mask(batch)
    done = torch.zeros(
        *batch["xt"].shape[:2], 1, dtype=torch.bool, device=batch["xt"].device
    )
    with accelerator.autocast():
        for _ in range(n_levels):
            level_masks.append(mask)
            level_done_masks.append((~done).float())
            done = done | (mask >= batch["rt"]).all(dim=-1, keepdim=True)
            mask = _reveal_random_feature(
                selector_fn, batch, mask, temperature, feature_groups
            )
    total_points = sum(done_mask.sum() for done_mask in level_done_masks)

    if levels_per_step is None or levels_per_step >= n_levels:
        chosen_levels = list(range(n_levels))
        level_scale = 1.0
    else:
        chosen_levels = sorted(
            torch.randperm(n_levels)[:levels_per_step].tolist()
        )
        level_scale = n_levels / levels_per_step

    if micro_step.first:
        optimizer.zero_grad()
    total_loss: torch.Tensor | float = 0.0
    loss_value: torch.Tensor | float = 0.0
    for level in chosen_levels:
        done_mask = level_done_masks[level]
        if done_mask.sum() == 0:
            continue
        with accelerator.autocast():
            input_batch = sampler.mask_features(batch, mask=level_masks[level])
            input_batch = {k: v.detach() for k, v in input_batch.items()}
            outs = model(input_batch, reduce_ll=False)
            level_loss = (
                (outs["loss"] * done_mask).sum() * level_scale / total_points
            )
        if backward_per_level:
            accelerator.backward(level_loss / micro_step.count)
            loss_value += level_loss.detach()
        else:
            total_loss = total_loss + level_loss
    # Not a tensor if every chosen level was skipped.
    if not backward_per_level and isinstance(total_loss, torch.Tensor):
        accelerator.backward(total_loss / micro_step.count)
        loss_value = total_loss.detach()
    grad_norm = None
    if micro_step.last:
        grad_norm = update_parameters(
            model, optimizer, scheduler, accelerator, max_grad_norm
        )
    return StepResult(loss=float(loss_value), grad_norm=grad_norm)


def afa_training_step(
    model: LTM,
    sampler: RealDataSampler,
    batch: UpstreamBatch,
    optimizer: torch.optim.Optimizer,
    scheduler: Scheduler | None,
    accelerator: UpstreamAccelerator,
    selector_fn: ConcreteSelector,
    *,
    temperature: float,
    n_features: int,
    micro_step: MicroStep,
    max_grad_norm: float | None,
    select_autoreg: bool,
    levels_per_step: int | None = None,
) -> StepResult:
    """
    Phase 2, upstream's `sequential` strategy: train the policy.

    For each of the D acquisitions from an empty mask, the policy's
    straight-through Gumbel-softmax action is scored by the classifier's
    loss after acquiring it; the state then advances by a random feature.
    With `levels_per_step`, `_afa_training_step_levels` scores only that
    many of the D states.
    """
    if levels_per_step is not None:
        return _afa_training_step_levels(
            model,
            sampler,
            batch,
            optimizer,
            scheduler,
            accelerator,
            selector_fn,
            temperature=temperature,
            n_features=n_features,
            micro_step=micro_step,
            max_grad_norm=max_grad_norm,
            select_autoreg=select_autoreg,
            levels_per_step=levels_per_step,
        )
    feature_groups = sampler.feature_groups
    mask = sampler.initialize_mask(batch)
    total_loss: torch.Tensor | float = 0.0
    total_actions = 0.0
    if micro_step.first:
        optimizer.zero_grad()
    for _ in range(n_features):
        with accelerator.autocast():
            full_batch = {k: v.clone().detach() for k, v in batch.items()}
            input_batch = sampler.mask_features(full_batch, mask=mask)
            logits = model.select_action(input_batch, autoreg=select_autoreg)
            available = (1 - mask) * input_batch["rt"]
            has_available = (available.sum(dim=-1) > 0).float().unsqueeze(-1)
            soft = selector_fn(
                logits,
                temp=temperature,
                feature_groups=feature_groups,
                available=available,
            )
            soft_batch = sampler.mask_features(
                full_batch, mask=torch.max(mask, soft)
            )
            outs = model(soft_batch, reduce_ll=False)
            total_loss += (outs["loss"] * has_available).sum()
            total_actions += has_available.sum().item()
            mask = _reveal_random_feature(
                selector_fn, input_batch, mask, temperature, feature_groups
            )
    assert isinstance(total_loss, torch.Tensor)
    accelerator.backward(total_loss / total_actions / micro_step.count)
    grad_norm = None
    if micro_step.last:
        grad_norm = update_parameters(
            model, optimizer, scheduler, accelerator, max_grad_norm
        )
    return StepResult(
        loss=float(total_loss.detach().item() / total_actions),
        grad_norm=grad_norm,
    )


def _afa_training_step_levels(
    model: LTM,
    sampler: RealDataSampler,
    batch: UpstreamBatch,
    optimizer: torch.optim.Optimizer,
    scheduler: Scheduler | None,
    accelerator: UpstreamAccelerator,
    selector_fn: ConcreteSelector,
    *,
    temperature: float,
    n_features: int,
    micro_step: MicroStep,
    max_grad_norm: float | None,
    select_autoreg: bool,
    levels_per_step: int,
) -> StepResult:
    """
    Phase 2 on `levels_per_step` of the D acquisition states.

    The states advance by random features, not by the policy, so they do
    not depend on the model: all D are drawn first, with the normalizer
    (the queries that still have a feature to acquire, over all D states),
    and the policy is scored on a random subset of them, scaled by
    D / `levels_per_step`. That is an unbiased estimate of the all-state
    loss at a fraction of the forward passes and of the memory, since the
    graph holds only the chosen states. Not in the thesis branch.
    """
    feature_groups = sampler.feature_groups
    masks: list[TargetMask] = []
    has_available: list[torch.Tensor] = []
    mask = sampler.initialize_mask(batch)
    with torch.no_grad():
        for _ in range(n_features):
            available = (1 - mask) * batch["rt"]
            masks.append(mask)
            has_available.append(
                (available.sum(dim=-1) > 0).float().unsqueeze(-1)
            )
            mask = _reveal_random_feature(
                selector_fn, batch, mask, temperature, feature_groups
            )
    total_actions = float(sum(h.sum().item() for h in has_available))
    if levels_per_step >= n_features:
        chosen, scale = list(range(n_features)), 1.0
    else:
        chosen = sorted(torch.randperm(n_features)[:levels_per_step].tolist())
        scale = n_features / levels_per_step
    if micro_step.first:
        optimizer.zero_grad()
    total_loss: torch.Tensor | float = 0.0
    for level in chosen:
        if not has_available[level].any():
            continue
        mask = masks[level]
        with accelerator.autocast():
            full_batch = {k: v.clone().detach() for k, v in batch.items()}
            input_batch = sampler.mask_features(full_batch, mask=mask)
            logits = model.select_action(input_batch, autoreg=select_autoreg)
            soft = selector_fn(
                logits,
                temp=temperature,
                feature_groups=feature_groups,
                available=(1 - mask) * input_batch["rt"],
            )
            soft_batch = sampler.mask_features(
                full_batch, mask=torch.max(mask, soft)
            )
            outs = model(soft_batch, reduce_ll=False)
            total_loss = total_loss + (
                (outs["loss"] * has_available[level]).sum() * scale
            )
    grad_norm = None
    if isinstance(total_loss, torch.Tensor):
        accelerator.backward(total_loss / total_actions / micro_step.count)
    if micro_step.last:
        grad_norm = update_parameters(
            model, optimizer, scheduler, accelerator, max_grad_norm
        )
    return StepResult(
        loss=(
            float(total_loss.detach())
            if isinstance(total_loss, torch.Tensor)
            else 0.0
        )
        / total_actions
        if total_actions
        else 0.0,
        grad_norm=grad_norm,
    )
