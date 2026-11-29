"""
Tasks from the TabICL v1 task prior, in the layout of upstream's sampler.

The prior (the vendored `tabicl_v1_prior` package) generates a whole
classification dataset per call: features and labels. `TabICLTaskSampler`
replaces `RealDataSampler`'s task generator with it and inherits its
masking helpers, which the vendored training steps call. By default every
task has exactly the model's feature count and class count; the prior is
asked for them, and each dataset is checked and redrawn if it does not
match.

With `fixed_n_features=False` or `fixed_n_classes=False` (the `l2m_meta`
variant, ported from the thesis repository's `meta-l2m-padding` branch) a
task has 1 to `n_features` real features and the prior's own class count,
and datasets with more classes than the model has class slots are
rejected. The real features are zero-padded to `n_features` columns whose
`r` is 0, so the policy can never acquire a padded column. They fill the
first columns, and class `c` the `c`-th one-hot slot, unless
`scatter_features` and `scatter_classes` place them at a random subset of
the columns and slots per task.

The prior draws from the global `random`, numpy and torch generators, so
every batch is generated under its own seed (`seeded_generators`). A batch's
content then depends only on its seed, not on which process generates it
or on what else uses the global generators.

`TabICLPriorType` selects the sub-priors: the MLP and Gaussian-process bag
(`prior_bag`) or one that includes TreeSCM, whose XGBoost and scikit-learn
dependencies are imported only when it is used.
"""

import logging
import random
from collections import Counter
from collections.abc import Generator, Iterator
from contextlib import contextmanager
from typing import Any, cast, override

import numpy as np
import torch
import torch.nn.functional as F
from jaxtyping import Float
from numpy.random import SeedSequence
from torch import Tensor
from torch.utils.data import DataLoader, Dataset

from afabench.components.methods.discriminative.l2m.config import (
    UPSTREAM_CONTEXT_SET_SIZE,
    TabICLPriorType,
)
from afabench.components.methods.discriminative.l2m.models import (
    UpstreamBatch,
)
from afabench.components.methods.discriminative.l2m.models import (
    label_dim as upstream_label_dim,
)
from afabench.components.methods.discriminative.l2m.tabicl_v1_prior.data_prior_config import (
    get_prior_config,
)
from afabench.components.methods.discriminative.l2m.tabicl_v1_prior.tabiclv1.classification_adapter import (
    ClassificationAdapterPrior,
)
from afabench.components.methods.discriminative.l2m.tabicl_v1_prior.tabiclv1.fast_gp import (
    GPPrior,
)
from afabench.components.methods.discriminative.l2m.tabicl_v1_prior.tabiclv1.mlp import (
    MLPPrior,
)
from afabench.components.methods.discriminative.l2m.tabicl_v1_prior.tabiclv1.prior_bag import (
    BagPrior,
)
from afabench.components.methods.discriminative.l2m.upstream.data_utils import (
    RealDataSampler,
    TabularDataset,
)

log = logging.getLogger(__name__)

type TaskFeatures = Float[Tensor, "rows features"]
type TaskLabels = Float[Tensor, "rows label_dim"]
# 1 on the columns that hold a real feature, 0 on padded ones.
type TaskRecorded = Float[Tensor, "rows features"]

# The sub-priors' mixtures of the TabICL v1 data loader (`generate_one_batch`
# and the `prior_bag_plus_tree` and `tree_only` variants of its generate
# scripts): an MLP structural causal model, a Gaussian process, TreeSCM.
_PRIOR_WEIGHTS: dict[TabICLPriorType, dict[str, float]] = {
    TabICLPriorType.prior_bag: {"mlp": 0.961, "gp": 0.039},
    TabICLPriorType.prior_bag_plus_tree: {
        "mlp": 0.661,
        "gp": 0.039,
        "tree": 0.3,
    },
    TabICLPriorType.tree_only: {"tree": 1.0},
}
# The most classes the prior draws without a fixed class count.
MAX_PRIOR_CLASSES = 10
# Threads each TreeSCM tree model uses. The prior's own default is every CPU
# of the machine, which oversubscribes it as soon as several task workers
# generate tasks at once.
_TREE_MODEL_THREADS = 1
# The prior's own marker of a dataset without a usable train/test class
# overlap, which it emits instead of redrawing.
_INVALID_LABEL = -100
# Redraws per task before giving up; about a fifth of the draws are rejected.
_MAX_DRAWS_PER_TASK = 100
# The class count of a binary label column.
BINARY_CLASSES = 2


class TabICLTaskSampler(RealDataSampler):
    """
    Upstream's task sampler with the TabICL v1 prior as the task generator.

    Tasks are fully observed (`r` is 1 on every real feature): the prior has
    no missing values, and the context set is fully observed at evaluation.
    `RealDataSampler` simulates missingness on its pool's features instead.
    With a variable feature count, `r` is 0 on the padded columns.
    """

    def __init__(
        self,
        *,
        n_features: int,
        n_classes: int,
        label_dim: int,
        prior_type: TabICLPriorType = TabICLPriorType.prior_bag,
        fixed_n_features: bool = True,
        fixed_n_classes: bool = True,
        scatter_features: bool = False,
        scatter_classes: bool = False,
    ) -> None:
        _check_prior_shape(
            n_features=n_features, n_classes=n_classes, label_dim=label_dim
        )
        dataset = TabularDataset(
            data=torch.empty(0, n_features),
            dim_y=label_dim,
            feature_names=[f"feature_{i}" for i in range(n_features)],
            dataframe=None,
            free_indices=[],
        )
        super().__init__(dataset, dataset)
        self.n_features: int = n_features
        self.n_classes: int = n_classes
        self.prior_type: TabICLPriorType = prior_type
        self.fixed_n_features: bool = fixed_n_features
        self.fixed_n_classes: bool = fixed_n_classes
        self.scatter_features: bool = scatter_features
        # A binary label column has no slots to scatter over.
        self.scatter_classes: bool = scatter_classes and label_dim > 1
        # The thesis repository's `_build_prior` asks for one feature more
        # than the model's width when the count varies: the adapter draws
        # the used count with an exclusive upper bound, so 1..n_features
        # are all reachable.
        self.prior_n_features: int = n_features + (
            0 if fixed_n_features else 1
        )
        self.prior: BagPrior = _build_prior(
            n_features,
            n_classes,
            prior_type,
            fixed_n_features=fixed_n_features,
            fixed_n_classes=fixed_n_classes,
        )
        self.rejections: Counter[str] = Counter()
        # Datasets the prior returned, and those a task kept.
        self.n_drawn: int = 0
        self.n_accepted: int = 0

    @property
    def pads(self) -> bool:
        """Whether tasks can have fewer features or classes than the model."""
        return not (self.fixed_n_features and self.fixed_n_classes)

    def draw_task(
        self, n_rows: int, n_context: int
    ) -> tuple[TaskFeatures, TaskLabels]:
        """Draw one dataset from the prior, redrawing until it fits."""
        for _ in range(_MAX_DRAWS_PER_TASK):
            try:
                features, labels, _ = self.prior.get_batch(
                    batch_size=1,
                    n_samples=n_rows,
                    num_features=self.n_features,
                    device=torch.device("cpu"),
                    single_eval_pos=n_context,
                )
            except (AssertionError, ValueError):
                # The failures the prior's own data loader retries on.
                self.rejections["failed"] += 1
                continue
            # (rows, batch, features) and (rows, batch) with one dataset.
            features, labels = features[:, 0], labels[:, 0]
            reason = self._rejection_reason(features, labels)
            if reason is None:
                return features, self._label_columns(labels)
            self.rejections[reason] += 1
        msg = (
            f"No valid dataset after {_MAX_DRAWS_PER_TASK} draws from the "
            f"TabICL v1 prior; rejections: {dict(self.rejections)}"
        )
        raise RuntimeError(msg)

    def _rejection_reason(
        self, features: Tensor, labels: Tensor
    ) -> str | None:
        if (labels == _INVALID_LABEL).any():
            return "invalid"
        if not (features.isfinite().all() and labels.isfinite().all()):
            return "not_finite"
        if features.shape[1] != self.n_features:
            return "wrong_features"
        # Exactly the model's classes, with ids 0..n_classes - 1: the prior
        # can draw coinciding class boundaries or leave a class empty.
        classes = torch.unique(labels)
        if not torch.equal(
            classes, torch.arange(self.n_classes, dtype=classes.dtype)
        ):
            return "wrong_classes"
        return None

    def _label_columns(self, labels: Tensor) -> TaskLabels:
        """Upstream's label encoding: class 1's column if binary."""
        one_hot = F.one_hot(labels.long(), self.n_classes).float()
        return one_hot[:, 1:] if self.dim_y == 1 else one_hot

    def draw_padded_task(
        self, n_rows: int, n_context: int
    ) -> tuple[TaskFeatures, TaskRecorded, TaskLabels]:
        """
        Draw one dataset of up to the model's features and classes.

        The rejection rules, their order and the placement of features and
        classes are those of `TabICLv1PriorSampler._draw_group` in the
        thesis repository's `meta-l2m-padding` branch, with one dataset per
        prior call (its `prior_group_size: 1`).
        """
        for _ in range(_MAX_DRAWS_PER_TASK):
            try:
                features, labels, _ = self.prior.get_batch(
                    batch_size=1,
                    n_samples=n_rows,
                    num_features=self.prior_n_features,
                    device=torch.device("cpu"),
                    single_eval_pos=n_context,
                )
            except (AssertionError, ValueError):
                self.rejections["failed"] += 1
                continue
            self.n_drawn += 1
            features, labels = features[:, 0], labels[:, 0]
            reason = self._padded_rejection_reason(features, labels)
            if reason is not None:
                self.rejections[reason] += 1
                continue
            self.n_accepted += 1
            return self._pad(features, labels, n_rows)
        msg = (
            f"No valid dataset after {_MAX_DRAWS_PER_TASK} draws from the "
            f"TabICL v1 prior; rejections: {dict(self.rejections)}"
        )
        raise RuntimeError(msg)

    def _padded_rejection_reason(
        self, features: Tensor, labels: Tensor
    ) -> str | None:
        if (
            (labels == _INVALID_LABEL).any()
            or not features.isfinite().all()
            or not labels.isfinite().all()
        ):
            return "invalid"
        n_classes = int(labels.max().item()) + 1
        if self.dim_y == 1 and n_classes != BINARY_CLASSES:
            return "not_binary"
        if self.dim_y > 1 and n_classes > self.dim_y:
            return "too_many_classes"
        # A fixed class count must also leave no class id empty.
        if self.fixed_n_classes and (
            n_classes != self.n_classes
            or torch.unique(labels).numel() != self.n_classes
        ):
            return "fewer_classes"
        n_real = features.shape[1]
        if n_real > self.n_features:
            msg = (
                f"The prior returned {n_real} features, more than "
                f"n_features={self.n_features}"
            )
            raise RuntimeError(msg)
        if self.fixed_n_features and n_real != self.n_features:
            return "wrong_features"
        return None

    def _pad(
        self, features: Tensor, labels: Tensor, n_rows: int
    ) -> tuple[TaskFeatures, TaskRecorded, TaskLabels]:
        # torch.randperm draws from the CPU generator, which `sample` seeds,
        # so seeded tasks stay reproducible with scattering.
        n_real = features.shape[1]
        columns = (
            torch.randperm(self.n_features)[:n_real]
            if self.scatter_features
            else torch.arange(n_real)
        )
        padded = torch.zeros(n_rows, self.n_features)
        padded[:, columns] = features
        recorded = torch.zeros(n_rows, self.n_features)
        recorded[:, columns] = 1.0
        if self.dim_y == 1:
            return padded, recorded, labels.unsqueeze(-1).float()
        class_ids = labels.long()
        if self.scatter_classes:
            n_classes = int(labels.max().item()) + 1
            class_ids = torch.randperm(self.dim_y)[:n_classes][class_ids]
        return padded, recorded, F.one_hot(class_ids, self.dim_y).float()

    @override
    def sample(
        self,
        batch_size: int = 16,
        num_ctx: int | None = None,
        num_tar: int | None = None,
        max_num_points: int = 1000,
        device: str | torch.device = "cpu",
        num_observed: int | None = None,
        seed: int | None = None,
        # The signature of `RealDataSampler.sample`.
        return_groups: bool = False,
    ) -> UpstreamBatch:
        """
        Draw `batch_size` tasks of `max_num_points` instances.

        As `RealDataSampler.sample`, the first `num_ctx` (default 50)
        instances of a task are its context. With a `seed` the batch is
        reproducible and the global generators are left as they were.
        """
        if return_groups:
            msg = "The TabICL v1 task prior has no feature groups"
            raise NotImplementedError(msg)
        if "tree" in _PRIOR_WEIGHTS[self.prior_type]:
            # Set here rather than when the sampler is built, so that it
            # holds in task worker processes, which import the module anew.
            _limit_tree_model_threads()
        num_ctx = num_ctx or UPSTREAM_CONTEXT_SET_SIZE
        n_rows = num_ctx + (
            max_num_points - num_ctx if num_tar is None else num_tar
        )
        with seeded_generators(seed):
            if self.pads:
                padded_tasks = [
                    self.draw_padded_task(n_rows, num_ctx)
                    for _ in range(batch_size)
                ]
                x = torch.stack([task[0] for task in padded_tasks]).to(device)
                r = torch.stack([task[1] for task in padded_tasks]).to(device)
                y = torch.stack([task[2] for task in padded_tasks]).to(device)
            else:
                tasks = [
                    self.draw_task(n_rows, num_ctx) for _ in range(batch_size)
                ]
                x = torch.stack([features for features, _ in tasks]).to(device)
                y = torch.stack([labels for _, labels in tasks]).to(device)
                r = torch.ones_like(x)
            mask = torch.ones_like(x)
            mask[:, num_ctx:] = self._generate_missingness(
                x[:, num_ctx:], num_observed=num_observed
            )
        batch = {"x": x, "y": y, "mask": mask, "r": r}
        for name, values in list(batch.items()):
            batch[f"{name}c"] = values[:, :num_ctx]
            batch[f"{name}t"] = values[:, num_ctx:]
        return batch


def _check_prior_shape(
    *, n_features: int, n_classes: int, label_dim: int
) -> None:
    """Reject sizes the prior cannot generate or the model cannot encode."""
    if n_features < 1:
        msg = f"n_features={n_features} must be at least 1"
        raise ValueError(msg)
    if not 2 <= n_classes <= MAX_PRIOR_CLASSES:
        msg = (
            f"n_classes={n_classes} must be between 2 and "
            f"{MAX_PRIOR_CLASSES}, the class counts of the TabICL v1 prior"
        )
        raise ValueError(msg)
    if label_dim != upstream_label_dim(n_classes):
        msg = (
            f"label_dim={label_dim} does not encode n_classes={n_classes}; "
            f"upstream uses {upstream_label_dim(n_classes)}"
        )
        raise ValueError(msg)


def _limit_tree_model_threads() -> None:
    # Imported here: the module needs scikit-learn, and its trees XGBoost.
    from afabench.components.methods.discriminative.l2m.tabicl_v1_prior.tabiclv1 import (  # noqa: PLC0415
        treeSCM,
    )

    treeSCM.N_JOBS = _TREE_MODEL_THREADS


def _build_prior(
    n_features: int,
    n_classes: int,
    prior_type: TabICLPriorType,
    *,
    fixed_n_features: bool = True,
    fixed_n_classes: bool = True,
) -> BagPrior:
    """
    Build the `prior_type` mixture of TabICL v1's `generate_one_batch`.

    Padding is off. By default every dataset has exactly `n_features`
    features and `n_classes` classes, which the vendored `fixed` feature
    sampler and `fixed_num_classes` option (the two `L2M CHANGE` edits of
    the prior) request. Without `fixed_n_features` the prior's own uniform
    feature sampler draws 1..`n_features` (it is asked for one more,
    because its upper bound is exclusive), and without `fixed_n_classes`
    it draws its own class count. Only the sub-priors of the mixture are
    built.
    """
    prior_n_features = n_features + (0 if fixed_n_features else 1)
    config: dict[str, Any] = cast(
        "dict[str, Any]",
        get_prior_config(
            mlp_prior_type="tabiclv1", max_features=prior_n_features
        ),
    )["prior"]
    config["num_features"] = prior_n_features
    classification: dict[str, Any] = dict(config["classification"])
    if fixed_n_features:
        classification["num_features_sampler"] = "fixed"
    if fixed_n_classes:
        classification["fixed_num_classes"] = n_classes
    weights = _PRIOR_WEIGHTS[prior_type]
    base_priors: dict[str, Any] = {}
    for name in weights:
        base_priors[name] = ClassificationAdapterPrior(
            _sub_prior(name, config),
            num_features=prior_n_features,
            padding=False,
            **classification,
        )
    return BagPrior(base_priors=base_priors, prior_weights=weights)


def _sub_prior(name: str, config: dict[str, Any]) -> Any:  # noqa: ANN401
    """One sub-prior of the mixture, imported only when it is used."""
    if name == "mlp":
        return MLPPrior(config["mlp"], batch_size_per_subgroup=1)
    if name == "gp":
        return GPPrior(config["gp"], batch_size_per_subgroup=1)
    if name == "tree":
        from afabench.components.methods.discriminative.l2m.tabicl_v1_prior.tabiclv1.treeSCM import (  # noqa: PLC0415
            TreeSCMPrior,
        )

        return TreeSCMPrior(config["tree"], batch_size_per_subgroup=1)
    msg = f"Unknown sub-prior {name!r}"
    raise ValueError(msg)


@contextmanager
def seeded_generators(seed: int | None) -> Generator[None]:
    """
    Seed the global generators the prior draws from, then restore them.

    Python's `random`, numpy's and torch's CPU generator. Without a seed
    they are used as they are.
    """
    if seed is None:
        yield
        return
    # The prior draws from numpy's legacy global generator.
    python_state, numpy_state = random.getstate(), np.random.get_state()  # noqa: NPY002
    try:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            random.seed(seed)
            np.random.seed(seed % 2**32)  # noqa: NPY002
            yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)  # noqa: NPY002


def batch_seed(base_seed: int, stream: int, index: int) -> int:
    """Seed of the `index`-th batch of a stream of the fit seeded `base_seed`."""
    return int(SeedSequence([base_seed, stream, index]).generate_state(1)[0])


class _BatchStream(Dataset[UpstreamBatch]):
    """The fit's training batches by index, each under its own seed."""

    def __init__(
        self,
        sampler: TabICLTaskSampler,
        *,
        n_batches: int,
        batch_size: int,
        sequence_length: int,
        num_observed: int,
        seed: int,
        stream: int,
    ) -> None:
        self.sampler: TabICLTaskSampler = sampler
        self.n_batches: int = n_batches
        self.batch_size: int = batch_size
        self.sequence_length: int = sequence_length
        self.num_observed: int = num_observed
        self.seed: int = seed
        self.stream: int = stream

    def __len__(self) -> int:
        return self.n_batches

    @override
    def __getitem__(self, index: int) -> UpstreamBatch:
        return self.sampler.sample(
            batch_size=self.batch_size,
            max_num_points=self.sequence_length,
            num_observed=self.num_observed,
            seed=batch_seed(self.seed, self.stream, index),
        )


@contextmanager
def task_batches(
    sampler: TabICLTaskSampler,
    *,
    n_batches: int,
    batch_size: int,
    sequence_length: int,
    num_observed: int,
    seed: int,
    stream: int,
    device: torch.device,
    n_workers: int,
) -> Generator[Iterator[UpstreamBatch]]:
    """
    Generate the training batches in `n_workers` processes ahead of use.

    Batch `i` is seeded from `seed`, `stream` and `i` alone, so the batches
    do not depend on `n_workers`, up to floating-point rounding that torch's
    thread count changes (a worker uses one thread). Zero workers generate
    them in this process, on demand. The workers end when the block does.
    """
    loader = DataLoader(
        _BatchStream(
            sampler,
            n_batches=n_batches,
            batch_size=batch_size,
            sequence_length=sequence_length,
            num_observed=num_observed,
            seed=seed,
            stream=stream,
        ),
        batch_size=None,
        num_workers=n_workers,
        # Two batches per worker queued: more only fills memory.
        prefetch_factor=2 if n_workers > 0 else None,
    )

    def on_device() -> Generator[UpstreamBatch]:
        for batch in loader:
            yield {name: value.to(device) for name, value in batch.items()}

    batches = on_device()
    try:
        yield batches
    finally:
        # Ends the loader's iterator, whose worker processes stop with it.
        batches.close()
