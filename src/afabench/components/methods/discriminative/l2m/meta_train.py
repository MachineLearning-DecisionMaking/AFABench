"""
`l2m_meta` training stage: the dataset adapter, with no fitting.

The pretrained model already holds both phases (`meta_pretrain.py`). This
stage checks that the dataset fits the model's feature and class slots,
draws the context set from the validation split with the contract seed, as
the other L2M variants do, draws the placements of the dataset's features
and classes into the slots (`meta_afa_method.draw_placements`), and
packages them with the model as an `L2MMetaAFAMethod`.
"""

import logging
from collections.abc import Callable

from afabench.components.methods.discriminative.l2m.afa_methods import (
    require_direct_unmasker,
)
from afabench.components.methods.discriminative.l2m.meta_afa_method import (
    L2MMetaAFAMethod,
    check_dataset_fits,
    draw_placements,
)
from afabench.components.methods.discriminative.l2m.meta_config import (
    L2MMetaTrainingConfig,
)
from afabench.components.methods.discriminative.l2m.models import (
    L2MModel,
)
from afabench.components.methods.discriminative.l2m.train import (
    draw_context_set,
)
from afabench.fit.inputs import FitInputs

log = logging.getLogger(__name__)


def train_l2m_meta(
    cfg: L2MMetaTrainingConfig,
    metric_logger: Callable[[dict[str, float]], None] | None = None,
    *,
    inputs: FitInputs,
) -> L2MMetaAFAMethod:
    del metric_logger  # nothing is fitted
    require_direct_unmasker(cfg.unmasker)
    train_dataset = inputs.train_dataset()
    n_features = train_dataset.feature_shape.numel()
    n_classes = train_dataset.label_shape.numel()
    model = inputs.pretrained_model(L2MModel)
    check_dataset_fits(model, n_features=n_features, n_classes=n_classes)
    _check_hard_budget(cfg, inputs)
    validation = inputs.val_dataset()
    if len(validation) < 2:
        msg = (
            f"The validation split has {len(validation)} instances; the "
            f"context set needs at least 2"
        )
        raise ValueError(msg)
    context_features, context_labels = draw_context_set(
        validation.get_all_data(),
        n_features=n_features,
        context_set_size=cfg.context_set_size,
        seed=cfg.seed,
    )
    feature_slots, class_slots = draw_placements(
        model,
        n_features=n_features,
        n_classes=n_classes,
        placement=cfg.placement,
        n_placements=cfg.n_placements,
        seed=cfg.seed,
    )
    log.info(
        "L2M meta: %d features into %d slots, %d classes into %d, %d "
        "placement(s), %d context instances",
        n_features,
        model.n_features,
        n_classes,
        model.n_classes,
        len(feature_slots),
        len(context_features),
    )
    return L2MMetaAFAMethod(
        model.cpu().eval(),
        context_features,
        context_labels,
        feature_slots=feature_slots,
        class_slots=class_slots,
        unmasker=cfg.unmasker,
    )


def _check_hard_budget(cfg: L2MMetaTrainingConfig, inputs: FitInputs) -> None:
    n_selections = inputs.unmasker().get_n_selections(
        inputs.train_dataset().feature_shape
    )
    # L2M has no stop action, so the budget must leave a selection for
    # every act call of the hard-budget setting.
    if cfg.hard_budget is None or not 0 < cfg.hard_budget < n_selections:
        msg = (
            f"hard_budget={cfg.hard_budget} must be between 1 and "
            f"the number of selections minus one ({n_selections - 1})"
        )
        raise ValueError(msg)
