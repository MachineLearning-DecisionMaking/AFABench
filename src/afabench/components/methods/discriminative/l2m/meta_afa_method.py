"""
The `l2m_meta` method: a dataset padded into the model's slots.

The pretrained model has `input_width` (D) feature slots and
`n_class_slots` (K) class slots; a dataset has d <= D features and k <= K
classes. A placement puts the dataset's features into d of the feature
slots and its classes into k of the class slots. The other slots are
padding: their values are 0 and their `r` is 0 (not recorded, not
acquirable), as for the padded columns of the pretraining tasks, so the
policy never acquires one and the classifier ignores them. The policy's
logits of the dataset's slots are its logits over the dataset's features;
the classifier's of the class slots, its logits over the dataset's
classes.

With one placement (`Placement.fixed`) feature i goes to slot i and class
c to slot c. With several (`Placement.average`), each is a random subset of
the slots, and the policy logits and classifier probabilities are averaged
over the placements, which form one batch of tasks.

Acting and predicting otherwise follow `L2MAFAMethod`: features are
normalized by the context set's means and deviations, the policy has no
stop action, and evaluation needs a hard budget below the dataset's number
of selections. Like the other L2M variants, the policy ignores feature
costs.
"""

from dataclasses import asdict
from pathlib import Path
from typing import Self, override

import torch
from jaxtyping import Int

from afabench.components.methods.common.afa_method_base import (
    AFAMethodBase,
    on_method_device,
)
from afabench.components.methods.discriminative.l2m.afa_methods import (
    require_direct_unmasker,
)
from afabench.components.methods.discriminative.l2m.meta_config import (
    Placement,
)
from afabench.components.methods.discriminative.l2m.models import (
    L2MModel,
    UpstreamBatch,
)
from afabench.components.unmaskers.config import UnmaskerConfig
from afabench.core.types import (
    AFAAction,
    ClassifierOutputKind,
    FeatureMask,
    Features,
    Label,
    MaskedFeatures,
    SelectionMask,
)

# Slot of each dataset feature, and of each dataset class, per placement.
type FeatureSlots = Int[torch.Tensor, "placements features"]
type ClassSlots = Int[torch.Tensor, "placements classes"]

# Upstream's `RealDataSampler._normalize` guard against a zero deviation.
_STD_EPSILON = 1e-8
# Floor of an averaged probability before its log.
_MIN_PROBABILITY = 1e-12


def check_dataset_fits(
    model: L2MModel, *, n_features: int, n_classes: int
) -> None:
    """Raise unless the dataset fits the model's feature and class slots."""
    if not 1 <= n_features <= model.n_features:
        msg = (
            f"The dataset has {n_features} features; the l2m_meta model "
            f"has {model.n_features} feature slots, so it takes datasets "
            f"of 1 to {model.n_features} features"
        )
        raise ValueError(msg)
    if not 2 <= n_classes <= model.n_classes:
        msg = (
            f"The dataset has {n_classes} classes; the l2m_meta model has "
            f"{model.n_classes} class slots, so it takes datasets of 2 to "
            f"{model.n_classes} classes"
        )
        raise ValueError(msg)


def draw_placements(
    model: L2MModel,
    *,
    n_features: int,
    n_classes: int,
    placement: Placement,
    n_placements: int,
    seed: int,
) -> tuple[FeatureSlots, ClassSlots]:
    """Draw the slots of `n_placements` placements; the first ones if fixed."""
    check_dataset_fits(model, n_features=n_features, n_classes=n_classes)
    if placement is Placement.fixed:
        return (
            torch.arange(n_features).unsqueeze(0),
            torch.arange(n_classes).unsqueeze(0),
        )
    generator = torch.Generator().manual_seed(seed)
    feature_slots = torch.stack(
        [
            torch.randperm(model.n_features, generator=generator)[:n_features]
            for _ in range(n_placements)
        ]
    )
    class_slots = torch.stack(
        [
            torch.randperm(model.n_classes, generator=generator)[:n_classes]
            for _ in range(n_placements)
        ]
    )
    return feature_slots, class_slots


class L2MMetaAFAMethod(AFAMethodBase):
    """A fixed context set and one or more placements into the model's slots."""

    def __init__(
        self,
        model: L2MModel,
        context_features: Features,
        context_labels: Label,
        *,
        feature_slots: FeatureSlots,
        class_slots: ClassSlots,
        unmasker: UnmaskerConfig,
    ) -> None:
        require_direct_unmasker(unmasker)
        n_features, n_classes = feature_slots.shape[1], class_slots.shape[1]
        check_dataset_fits(model, n_features=n_features, n_classes=n_classes)
        _check_slots(feature_slots, class_slots, model)
        if (
            context_features.ndim != 2
            or context_features.shape[0] < 2
            or context_features.shape[1] != n_features
        ):
            msg = (
                f"context_features shape {context_features.shape} must be "
                f"a matrix of at least two instances with {n_features} "
                f"features"
            )
            raise ValueError(msg)
        expected_labels = (context_features.shape[0], n_classes)
        if context_labels.shape != expected_labels:
            msg = (
                f"context_labels shape {context_labels.shape} must be "
                f"{expected_labels}"
            )
            raise ValueError(msg)
        super().__init__(model.device)
        self.model: L2MModel = model.eval()
        self.context_features: Features = (
            context_features.detach().clone().to(model.device)
        )
        self.context_labels: Label = (
            context_labels.detach().clone().to(model.device)
        )
        self.feature_slots: FeatureSlots = feature_slots.long().to(
            model.device
        )
        self.class_slots: ClassSlots = class_slots.long().to(model.device)
        self.unmasker: UnmaskerConfig = unmasker

    @property
    def n_features(self) -> int:
        return self.feature_slots.shape[1]

    @property
    def n_classes(self) -> int:
        return self.class_slots.shape[1]

    @property
    def n_placements(self) -> int:
        return self.feature_slots.shape[0]

    @override
    def save(self, path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)
        self.model.save(path / "model")
        torch.save(
            {
                "context_features": self.context_features,
                "context_labels": self.context_labels,
                "feature_slots": self.feature_slots,
                "class_slots": self.class_slots,
                "unmasker": asdict(self.unmasker),
            },
            path / "method.pt",
        )

    @classmethod
    @override
    def load(cls, path: Path, device: torch.device) -> Self:
        checkpoint = torch.load(
            path / "method.pt", map_location=device, weights_only=True
        )
        return cls(
            L2MModel.load(path / "model", device),
            checkpoint["context_features"],
            checkpoint["context_labels"],
            feature_slots=checkpoint["feature_slots"],
            class_slots=checkpoint["class_slots"],
            unmasker=UnmaskerConfig(**checkpoint["unmasker"]),
        )

    def _scatter_features(self, values: torch.Tensor) -> torch.Tensor:
        """(rows, d) values into (placements, rows, D) slots, 0 elsewhere."""
        slots = values.new_zeros(
            (self.n_placements, values.shape[0], self.model.n_features)
        )
        index = self.feature_slots.unsqueeze(1).expand(-1, values.shape[0], -1)
        return slots.scatter(
            -1, index, values.unsqueeze(0).expand(self.n_placements, -1, -1)
        )

    def padded_batch(
        self, masked_features: MaskedFeatures, feature_mask: FeatureMask
    ) -> UpstreamBatch:
        """One task per placement: the context set, then the queries."""
        if (
            masked_features.ndim != 2
            or masked_features.shape[1] != self.n_features
        ):
            msg = (
                f"masked_features shape {masked_features.shape} must be "
                f"a matrix with {self.n_features} features"
            )
            raise ValueError(msg)
        if feature_mask.shape != masked_features.shape:
            msg = (
                f"feature_mask shape {feature_mask.shape} must match "
                f"masked_features shape {masked_features.shape}"
            )
            raise ValueError(msg)
        mean = self.context_features.mean(dim=0)
        std = self.context_features.std(dim=0) + _STD_EPSILON
        context_labels = self.context_labels.new_zeros(
            (
                self.n_placements,
                len(self.context_labels),
                self.model.n_classes,
            )
        ).scatter(
            -1,
            self.class_slots.unsqueeze(1).expand(
                -1, len(self.context_labels), -1
            ),
            self.context_labels.unsqueeze(0).expand(self.n_placements, -1, -1),
        )
        context_labels = self.model.upstream_labels(context_labels)
        query_mask = feature_mask.to(masked_features.dtype)
        return {
            "xc": self._scatter_features((self.context_features - mean) / std),
            "yc": context_labels,
            "rc": self._scatter_features(
                torch.ones_like(self.context_features)
            ),
            "xt": self._scatter_features((masked_features - mean) / std),
            "yt": context_labels.new_zeros(
                (
                    self.n_placements,
                    len(masked_features),
                    context_labels.shape[-1],
                )
            ),
            # The dataset's features can be acquired, the padding cannot.
            "rt": self._scatter_features(torch.ones_like(query_mask)),
            "maskt": self._scatter_features(query_mask),
        }

    @property
    @override
    def has_builtin_classifier(self) -> bool:
        return True

    @property
    @override
    def output_kind(self) -> ClassifierOutputKind:
        return "logits"

    @override
    @on_method_device
    def predict(
        self,
        masked_features: MaskedFeatures,
        feature_mask: FeatureMask,
        label: Label | None = None,
        feature_shape: torch.Size | None = None,
    ) -> torch.Tensor:
        """Log of the class probabilities, averaged over the placements."""
        with torch.no_grad():
            logits = self.model(
                self.padded_batch(masked_features, feature_mask)
            )
            index = self.class_slots.unsqueeze(1).expand(
                -1, logits.shape[1], -1
            )
            probabilities = (
                logits.float().softmax(dim=-1).gather(-1, index).mean(dim=0)
            )
        return probabilities.clamp_min(_MIN_PROBABILITY).log()

    @override
    @on_method_device
    def act(
        self,
        masked_features: MaskedFeatures,
        feature_mask: FeatureMask,
        selection_mask: SelectionMask | None = None,
        label: Label | None = None,
        feature_shape: torch.Size | None = None,
    ) -> AFAAction:
        with torch.no_grad():
            slot_logits = self.model.ltm.select_action(
                self.padded_batch(masked_features, feature_mask)
            )
            index = self.feature_slots.unsqueeze(1).expand(
                -1, slot_logits.shape[1], -1
            )
            logits = slot_logits.float().gather(-1, index).mean(dim=0)
        performed = feature_mask if selection_mask is None else selection_mask
        if performed.shape != logits.shape:
            msg = (
                f"selection_mask shape {performed.shape} does not "
                f"match policy logits shape {logits.shape}"
            )
            raise ValueError(msg)
        if performed.bool().all(dim=-1).any():
            msg = (
                "L2M selections are exhausted for at least one query "
                "instance; use a hard budget below the number of selections"
            )
            raise ValueError(msg)
        return (
            logits.masked_fill(performed.bool(), -torch.inf).argmax(
                dim=-1, keepdim=True
            )
            + 1
        )


def _check_slots(
    feature_slots: FeatureSlots, class_slots: ClassSlots, model: L2MModel
) -> None:
    for name, slots, n_slots in (
        ("feature_slots", feature_slots, model.n_features),
        ("class_slots", class_slots, model.n_classes),
    ):
        if slots.ndim != 2 or len(slots) < 1:
            msg = f"{name} shape {tuple(slots.shape)} must be (placements, n)"
            raise ValueError(msg)
        if len(feature_slots) != len(class_slots):
            msg = (
                f"feature_slots has {len(feature_slots)} placements, "
                f"class_slots {len(class_slots)}"
            )
            raise ValueError(msg)
        in_range = bool(((slots >= 0) & (slots < n_slots)).all())
        distinct = all(
            len(torch.unique(row)) == len(row) for row in slots.unbind()
        )
        if not (in_range and distinct):
            msg = (
                f"{name} must hold distinct slots below {n_slots} per "
                f"placement; got {slots.tolist()}"
            )
            raise ValueError(msg)
