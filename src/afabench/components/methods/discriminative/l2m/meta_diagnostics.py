"""
How much a one-step acquisition can gain, and how much the policy gains.

`acquisition_headroom` takes tasks in upstream's layout (context set and
query instances with their true classes) and, for queries at random
acquisition states (random prefixes of a random feature order, as the
policy is trained on), compares the classifier's NLL and accuracy

- with the current features (`current`),
- after one more random available feature (`random`),
- after the policy's choice (`policy`, the argmax of its logits over the
  available features, without labelled query copies as at evaluation),
- after the feature that, in hindsight with the true label, gives the
  lowest NLL (`oracle`, an upper bound for any one-step policy).

`oracle` close to `random` means one acquisition can gain little on these
tasks, so no policy can learn much from the one-step loss; `policy` close
to `random` with `oracle` clearly below means the policy fails to learn
what is there. `policy_rank` is the rank of the policy's choice among the
available features by hindsight NLL, 0 the best and 1 the worst; random
choices average 0.5. Predictions read the context set only, as at
evaluation, so this is the classifier of `L2MModel.forward`.

With `mask_absent_classes`, a query whose true class has no context
instance gets an NLL of about 1e4 whatever is acquired; such queries are
left out of every mean and counted in `true_class_absent`.
"""

from dataclasses import asdict, dataclass

import torch
from jaxtyping import Bool, Float, Int

from afabench.components.methods.discriminative.l2m.models import (
    L2MModel,
    UpstreamBatch,
)

type ClassIndex = Int[torch.Tensor, "tasks queries"]
type QueryMask = Float[torch.Tensor, "tasks queries features"]
type QueryNll = Float[torch.Tensor, "tasks queries"]
type Valid = Bool[torch.Tensor, "tasks queries"]

DEFAULT_LEVELS = (0, 1, 2, 3, 5, 8, 12, 20)


@dataclass(frozen=True, kw_only=True)
class HeadroomRow:
    """Means over the queries that still have a feature to acquire."""

    level: int
    n_queries: int
    nll_current: float
    nll_random: float
    nll_policy: float
    nll_oracle: float
    accuracy_current: float
    accuracy_random: float
    accuracy_policy: float
    accuracy_oracle: float
    policy_is_oracle: float
    policy_rank: float
    # Of the queries with a feature to acquire: those left out because their
    # true class is absent from the context set.
    true_class_absent: float

    def as_dict(self) -> dict[str, float]:
        return {name: float(value) for name, value in asdict(self).items()}


def _with_mask(batch: UpstreamBatch, mask: QueryMask) -> UpstreamBatch:
    return {**batch, "maskt": mask}


def _nll_and_correct(
    model: L2MModel,
    batch: UpstreamBatch,
    mask: QueryMask,
    labels: ClassIndex,
) -> tuple[QueryNll, Valid]:
    logits = model(_with_mask(batch, mask)).float()
    log_probabilities = logits.log_softmax(dim=-1)
    nll = -log_probabilities.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
    return nll, logits.argmax(dim=-1) == labels


def _true_class_absent(
    model: L2MModel, batch: UpstreamBatch, labels: ClassIndex
) -> Valid:
    """Mark the queries whose true class the class masking rules out."""
    if not model.masks_absent_classes or model.label_dim == 1:
        return torch.zeros_like(labels, dtype=torch.bool)
    present = batch["yc"].sum(dim=1) > 0
    return ~present.gather(1, labels)


def random_feature_order(
    recorded: QueryMask, generator: torch.Generator
) -> torch.Tensor:
    """Draw a random order of each query's features, recorded ones first."""
    scores = torch.rand(recorded.shape, generator=generator).to(
        recorded.device
    )
    scores = scores.masked_fill(recorded == 0, -1.0)
    return scores.argsort(dim=-1, descending=True)


def _prefix_mask(order: torch.Tensor, level: int, n_slots: int) -> QueryMask:
    mask = torch.zeros(*order.shape[:-1], n_slots, device=order.device)
    if level:
        mask.scatter_(-1, order[..., :level], 1.0)
    return mask


def _mean(values: torch.Tensor, valid: Valid) -> float:
    return float(values[valid].float().mean()) if valid.any() else float("nan")


def acquisition_headroom(
    model: L2MModel,
    batch: UpstreamBatch,
    labels: ClassIndex,
    *,
    levels: tuple[int, ...] = DEFAULT_LEVELS,
    seed: int = 0,
) -> list[HeadroomRow]:
    """
    Compare current, random, policy and hindsight-best acquisitions.

    `batch` holds `xc`, `yc`, `rc`, `xt`, `rt` and `yt` in upstream's
    layout; `labels` the queries' true classes as class-slot indices.
    Level k is the state after k random acquisitions; queries with nothing
    left to acquire there are left out of its row.
    """
    with torch.no_grad():
        return _acquisition_headroom(
            model, batch, labels, levels=levels, seed=seed
        )


def _acquisition_headroom(
    model: L2MModel,
    batch: UpstreamBatch,
    labels: ClassIndex,
    *,
    levels: tuple[int, ...] = DEFAULT_LEVELS,
    seed: int = 0,
) -> list[HeadroomRow]:
    """
    Compare current, random, policy and hindsight-best acquisitions.

    `batch` holds `xc`, `yc`, `rc`, `xt`, `rt` and `yt` in upstream's
    layout; `labels` the queries' true classes as class-slot indices.
    Level k is the state after k random acquisitions; queries with nothing
    left to acquire there are left out of its row.
    """
    model.eval()
    recorded = batch["rt"].float()
    n_slots = recorded.shape[-1]
    generator = torch.Generator().manual_seed(seed)
    order = random_feature_order(recorded, generator)
    n_recorded = recorded.sum(dim=-1)
    absent = _true_class_absent(model, batch, labels)
    rows = []
    for level in levels:
        mask = _prefix_mask(order, level, n_slots) * recorded
        available = recorded * (1 - mask)
        acquirable = (n_recorded > level) & (available.sum(dim=-1) > 0)
        valid = acquirable & ~absent
        if not valid.any():
            continue
        nll_current, correct_current = _nll_and_correct(
            model, batch, mask, labels
        )
        # Random: the next feature of the random order, which is available
        # wherever the query has one left.
        random_next = order[..., level : level + 1].clamp(max=n_slots - 1)
        random_mask = mask.scatter(-1, random_next, 1.0) * recorded
        nll_random, correct_random = _nll_and_correct(
            model, batch, random_mask, labels
        )
        # Every available feature, for the hindsight best and the ranks.
        candidate_nll = torch.full(
            (*mask.shape[:-1], n_slots), torch.inf, device=mask.device
        )
        candidate_correct = torch.zeros(
            (*mask.shape[:-1], n_slots), dtype=torch.bool, device=mask.device
        )
        for slot in range(n_slots):
            if not available[..., slot].any():
                continue
            candidate = mask.clone()
            candidate[..., slot] = 1.0
            nll, correct = _nll_and_correct(model, batch, candidate, labels)
            is_available = available[..., slot] > 0
            candidate_nll[..., slot] = torch.where(
                is_available, nll, torch.inf
            )
            candidate_correct[..., slot] = correct & is_available
        nll_oracle, oracle_slot = candidate_nll.min(dim=-1)
        correct_oracle = candidate_correct.gather(
            -1, oracle_slot.unsqueeze(-1)
        ).squeeze(-1)
        policy_logits = model.ltm.select_action(
            _with_mask(batch, mask), autoreg=False
        ).float()
        policy_slot = policy_logits.masked_fill(
            available == 0, -torch.inf
        ).argmax(dim=-1, keepdim=True)
        nll_policy = candidate_nll.gather(-1, policy_slot).squeeze(-1)
        correct_policy = candidate_correct.gather(-1, policy_slot).squeeze(-1)
        # Rank of the policy's choice among the available features.
        n_available = available.sum(dim=-1)
        better = (
            (candidate_nll < nll_policy.unsqueeze(-1)) & (available > 0)
        ).sum(dim=-1)
        rank = better / (n_available - 1).clamp(min=1)
        rows.append(
            HeadroomRow(
                level=level,
                n_queries=int(valid.sum()),
                nll_current=_mean(nll_current, valid),
                nll_random=_mean(nll_random, valid),
                nll_policy=_mean(nll_policy, valid),
                nll_oracle=_mean(nll_oracle, valid),
                accuracy_current=_mean(correct_current, valid),
                accuracy_random=_mean(correct_random, valid),
                accuracy_policy=_mean(correct_policy, valid),
                accuracy_oracle=_mean(correct_oracle, valid),
                policy_is_oracle=_mean(
                    policy_slot.squeeze(-1) == oracle_slot, valid
                ),
                policy_rank=_mean(rank, valid & (n_available > 1)),
                true_class_absent=_mean(absent, acquirable),
            )
        )
    return rows


def weighted_summary(rows: list[HeadroomRow]) -> dict[str, float]:
    """Means over all rows, weighted by their query counts."""
    total = sum(row.n_queries for row in rows)
    if not total:
        return {}
    summary: dict[str, float] = {"n_queries": float(total)}
    for name in rows[0].as_dict():
        if name in {"level", "n_queries"}:
            continue
        weighted = [
            (getattr(row, name), row.n_queries)
            for row in rows
            if getattr(row, name) == getattr(row, name)  # not NaN
        ]
        weight = sum(n for _, n in weighted)
        summary[name] = (
            sum(v * n for v, n in weighted) / weight
            if weight
            else float("nan")
        )
    return summary


def slot_labels(batch: UpstreamBatch, label_dim: int) -> ClassIndex:
    """Return the queries' class-slot indices from upstream's `yt`."""
    targets = batch["yt"]
    if label_dim == 1:
        return targets[..., 0].round().long()
    return targets.argmax(dim=-1)
