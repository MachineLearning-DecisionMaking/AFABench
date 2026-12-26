import logging
import math
from collections.abc import Callable, Iterator
from copy import deepcopy
from pathlib import Path
from typing import Any, Self, override

import numpy as np
import torch
from torch import nn, optim
from torch.utils.data import DataLoader
from torchrl.modules import MLP

from afabench.components.methods.discriminative.common.models import (
    ConvNet,
    Predictor,
    ResNet18Backbone,
    resnet18,
    resnet50,
)
from afabench.components.methods.discriminative.common.utils import (
    ConcreteSelector,
    MaskLayer,
    MaskLayer2d,
    get_entropy,
    ind_to_onehot,
    patch_soft_to_feature_soft,
    restore_parameters,
    sample_gumbel,
)
from afabench.components.methods.rl.common.custom_types import (
    AFAFeatureRestorationFn,
)
from afabench.components.unmaskers import (
    CubeNMUnmasker,
    DirectUnmasker,
    GroupedFeatureUnmasker,
)
from afabench.core.types import (
    AFAAction,
    AFAInitializer,
    AFAMethod,
    AFAUnmasker,
    FeatureMask,
    Label,
    MaskedFeatures,
    SelectionMask,
)
from afabench.missing_values.stepwise import restore_acquired_features
from afabench.training.tensor_batches import TensorBatchDataset

log = logging.getLogger(__name__)


def _apply_model_mask(
    mask_layer: MaskLayer | MaskLayer2d,
    features: torch.Tensor,
    feature_mask: torch.Tensor,
) -> torch.Tensor:
    if isinstance(mask_layer, MaskLayer2d) and features.dim() == 4:
        return features * feature_mask
    return mask_layer(features, feature_mask)


def _append_flat_mask(
    masked_features: torch.Tensor, feature_mask: torch.Tensor
) -> torch.Tensor:
    if masked_features.dim() > 2:
        masked_features = masked_features.flatten(start_dim=1)
        feature_mask = feature_mask.flatten(start_dim=1)
    return torch.cat([masked_features, feature_mask], dim=1)


def _unpack_training_batch(
    batch: list[torch.Tensor] | tuple[torch.Tensor, ...],
    *,
    unmasker: AFAUnmasker,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return values, labels, factual support, and selectable support."""
    features, labels = batch[:2]
    features = features.to(device)
    labels = labels.to(device)
    if len(batch) == 4:
        source_availability = batch[2].to(device).bool()
        feature_availability = batch[3].to(device).bool()
    else:
        source_availability = torch.ones_like(features, dtype=torch.bool)
        feature_availability = source_availability
    selection_availability = (
        unmasker.feature_availability_to_selection_availability(
            feature_availability
        )
    )
    return features, labels, source_availability, selection_availability


def _initial_training_masks(
    *,
    features: torch.Tensor,
    labels: torch.Tensor,
    feature_shape: torch.Size,
    initializer: AFAInitializer,
    selection_availability: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    initial_features = initializer.initialize(
        features=features,
        label=labels,
        feature_shape=feature_shape,
    ).to(features.device)
    # Materialized restricted views contain zeros outside support. Their
    # unavailable actions begin as already exhausted in selection space.
    selection_mask = (~selection_availability).to(dtype=features.dtype)
    return initial_features.to(dtype=features.dtype), selection_mask


def _unmask_available_rows(
    *,
    unmasker: AFAUnmasker,
    masked_features: torch.Tensor,
    feature_mask: torch.Tensor,
    features: torch.Tensor,
    selection: torch.Tensor,
    selection_mask: torch.Tensor,
    has_available: torch.Tensor,
    feature_shape: torch.Size,
    feature_selection_ids: torch.Tensor | None,
) -> torch.Tensor:
    if feature_selection_ids is None:
        new_feature_mask = unmasker.unmask(
            masked_features=masked_features,
            feature_mask=feature_mask.bool(),
            features=features,
            afa_selection=selection,
            selection_mask=selection_mask,
            feature_shape=feature_shape,
        )
        available = has_available.reshape((-1,) + (1,) * len(feature_shape))
        new_feature_mask = torch.where(
            available, new_feature_mask, feature_mask.bool()
        )
        return new_feature_mask.to(dtype=feature_mask.dtype)

    flat_feature_mask = feature_mask.flatten(start_dim=1).bool()
    selected_features = selection.reshape(-1, 1) == feature_selection_ids
    selected_features &= has_available.reshape(-1, 1)
    new_feature_mask = flat_feature_mask | selected_features
    new_feature_mask = new_feature_mask.reshape_as(feature_mask)
    return new_feature_mask.to(dtype=feature_mask.dtype)


def _preload_tabular_loader(
    loader: DataLoader[Any],
    *,
    unmasker: AFAUnmasker,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Move a tabular TensorBatchDataset onto `device` once to avoid CPU DataLoader churn."""
    dataset = loader.dataset
    if not isinstance(dataset, TensorBatchDataset):
        return None
    tensors = dataset.tensors
    if tensors[0].dim() != 2:
        return None
    features = tensors[0].to(device)
    raw_labels = tensors[1].to(device)
    labels = (
        raw_labels.argmax(dim=-1).long()
        if raw_labels.ndim >= 2
        else raw_labels.long()
    )
    if len(tensors) == 4:
        source_availability = tensors[2].to(device).bool()
        feature_availability = tensors[3].to(device).bool()
    else:
        source_availability = torch.ones_like(features, dtype=torch.bool)
        feature_availability = source_availability
    selection_availability = (
        unmasker.feature_availability_to_selection_availability(
            feature_availability
        )
    )
    return features, labels, source_availability, selection_availability


def _iter_training_batches(
    loader: DataLoader[Any],
    preloaded: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
    | None,
    *,
    unmasker: AFAUnmasker,
    device: torch.device,
    shuffle: bool,
    batch_size: int,
    drop_last: bool,
) -> Iterator[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Yield `(x, y_indices, source_avail, selection_avail)` on `device`."""
    if preloaded is not None:
        tx, ty, tsrc, tsel = preloaded
        n = tx.shape[0]
        limit = (n // batch_size) * batch_size if drop_last else n
        perm = torch.randperm(n, device=device) if shuffle else None
        for start in range(0, limit, batch_size):
            if perm is not None:
                idx = perm[start : start + batch_size]
                yield tx[idx], ty[idx], tsrc[idx], tsel[idx]
            else:
                sl = slice(start, start + batch_size)
                yield tx[sl], ty[sl], tsrc[sl], tsel[sl]
        return

    for batch in loader:
        x, y_batch, src_avail, sel_avail = _unpack_training_batch(
            batch, unmasker=unmasker, device=device
        )
        y = (
            y_batch.argmax(dim=-1).long()
            if y_batch.ndim >= 2
            else y_batch.long()
        )
        yield x, y, src_avail, sel_avail


def _feature_selection_ids(
    unmasker: AFAUnmasker,
    feature_shape: torch.Size,
    device: torch.device,
) -> torch.Tensor | None:
    if isinstance(unmasker, DirectUnmasker):
        return torch.arange(feature_shape.numel(), device=device)
    if isinstance(unmasker, CubeNMUnmasker):
        return torch.cat(
            [
                torch.zeros(
                    unmasker.n_contexts,
                    dtype=torch.long,
                    device=device,
                ),
                torch.arange(
                    1,
                    feature_shape.numel() - unmasker.n_contexts + 1,
                    device=device,
                ),
            ]
        )
    if isinstance(unmasker, GroupedFeatureUnmasker):
        return unmasker.group_ids.to(device)
    return None


class GreedyDynamicSelection(nn.Module):
    """
    Greedy adaptive feature selection.

    Args:
      selector:
      predictor:
      mask_layer:
      selector_layer:

    """

    def __init__(
        self,
        selector: nn.Module,
        predictor: nn.Module,
        mask_layer: MaskLayer | MaskLayer2d,
        initializer: AFAInitializer,
        unmasker: AFAUnmasker,
    ) -> None:
        super().__init__()

        # Set up models and mask layer.
        self.selector: nn.Module = selector
        self.predictor: nn.Module = predictor
        self.mask_layer: MaskLayer | MaskLayer2d = mask_layer

        # Set up selector layer.
        self.selector_layer: nn.Module = ConcreteSelector()

        self.initializer: AFAInitializer = initializer
        self.unmasker: AFAUnmasker = unmasker

    def _to_class_indices(self, y: torch.Tensor) -> torch.Tensor:
        if y.ndim >= 2:
            return y.argmax(dim=-1).long()
        return y.long()

    def fit(  # noqa: PLR0915, PLR0912, C901
        self,
        train_loader: DataLoader[Any],
        val_loader: DataLoader[Any],
        lr: float,
        nepochs: int,
        max_features: int,
        loss_fn: nn.Module,
        val_loss_fn: nn.Module | None = None,
        val_loss_mode: str | None = None,
        factor: float = 0.2,
        patience: int = 2,
        min_lr: float = 1e-5,
        early_stopping_epochs: int | None = None,
        start_temp: float = 1.0,
        end_temp: float = 0.1,
        temp_steps: int = 5,
        argmax: bool = False,  # noqa: FBT002
        verbose: bool = True,  # noqa: FBT002
        feature_costs: torch.Tensor | None = None,
        metric_logger: Callable[[dict[str, float]], None] | None = None,
        metric_prefix: str = "gdfs",
    ) -> None:
        """Train model to perform greedy adaptive feature selection."""
        # Verify arguments.
        if val_loss_fn is None:
            val_loss_fn = loss_fn
            val_loss_mode = "min"
        elif val_loss_mode is None:
            msg = "must specify val_loss_mode (min or max) when validation_loss_fn is specified"
            raise ValueError(msg)
        if early_stopping_epochs is None:
            early_stopping_epochs = patience + 1

        # Set up models.
        selector = self.selector
        predictor = self.predictor
        mask_layer = self.mask_layer
        selector_layer = self.selector_layer
        initializer = self.initializer
        unmasker = self.unmasker
        device = next(predictor.parameters()).device
        val_loss_fn.to(device)

        # Determine mask size.
        if mask_layer.mask_size is not None:
            mask_size = int(mask_layer.mask_size)
        else:
            x = next(iter(val_loader))[0]
            mask_size = x.shape[1:].numel()

        x0 = next(iter(val_loader))[0]
        x0 = x0.to(device)
        feature_shape = torch.Size(list(x0.shape[1:]))
        feature_selection_ids = _feature_selection_ids(
            unmasker, feature_shape, device
        )

        if feature_costs is None:
            if len(feature_shape) == 3:
                C, H, W = feature_shape
                feature_costs = torch.ones((C, H, W), device="cpu")
            else:
                feature_costs = torch.ones(mask_size, device="cpu")
        elif isinstance(feature_costs, np.ndarray):
            feature_costs = torch.tensor(feature_costs, device="cpu")
        selection_costs = unmasker.get_selection_costs(feature_costs).to(
            device
        )
        log_cost = torch.log(selection_costs)

        # Preload tabular TensorBatchDatasets onto device once so epochs slice
        # directly on GPU instead of streaming through a CPU DataLoader.
        train_preloaded = _preload_tabular_loader(
            train_loader, unmasker=unmasker, device=device
        )
        val_preloaded = _preload_tabular_loader(
            val_loader, unmasker=unmasker, device=device
        )
        train_bs = train_loader.batch_size or 128
        train_drop_last = bool(getattr(train_loader, "drop_last", False))
        is_direct_tabular = (
            isinstance(unmasker, DirectUnmasker) and len(feature_shape) == 1
        )
        selector_gamma = getattr(selector_layer, "gamma", 0.2)
        grouped_tabular = isinstance(
            unmasker, (CubeNMUnmasker, GroupedFeatureUnmasker)
        )

        def _gdfs_step_unmask(
            m_feat: torch.Tensor,
            m_sel: torch.Tensor,
            sel_idx: torch.Tensor,
            has_available: torch.Tensor,
            x: torch.Tensor,
            x_masked: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            m_sel = m_sel.scatter(1, sel_idx, 1.0)
            if is_direct_tabular:
                m_feat = m_feat.scatter(
                    1,
                    sel_idx,
                    torch.where(
                        has_available.unsqueeze(1),
                        1.0,
                        m_feat.gather(1, sel_idx),
                    ),
                )
            else:
                m_feat = _unmask_available_rows(
                    unmasker=unmasker,
                    masked_features=x_masked,
                    feature_mask=m_feat,
                    features=x,
                    selection=sel_idx,
                    selection_mask=m_sel,
                    has_available=has_available,
                    feature_shape=feature_shape,
                    feature_selection_ids=feature_selection_ids,
                ).to(dtype=x.dtype)
            return m_feat, m_sel

        def _gdfs_episode_loss(
            x: torch.Tensor,
            y: torch.Tensor,
            m_feat: torch.Tensor,
            m_sel: torch.Tensor,
            temp_t: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            batch_backward = x.dim() == 2
            step_losses: list[torch.Tensor] = []
            loss_sum = torch.zeros((), device=x.device, dtype=x.dtype)
            for _ in range(max_features):
                x_masked = _apply_model_mask(mask_layer, x, m_feat)
                logits = selector(x_masked).flatten(1)
                logits_cost = logits - log_cost - 1e6 * m_sel
                has_available = (~m_sel.bool()).any(dim=1)

                soft = selector_layer(
                    logits_cost, temp_t
                ) * has_available.unsqueeze(1)
                if x.dim() == 4:
                    soft_feat = patch_soft_to_feature_soft(soft, x)
                elif grouped_tabular:
                    assert feature_selection_ids is not None
                    soft_feat = soft[:, feature_selection_ids]
                else:
                    soft_feat = soft
                m_soft_feat = torch.maximum(m_feat, soft_feat)

                x_masked_soft = _apply_model_mask(mask_layer, x, m_soft_feat)
                loss = loss_fn(predictor(x_masked_soft), y)
                if batch_backward:
                    step_losses.append(loss)
                else:
                    (loss / max_features).backward()
                loss_sum = loss_sum + loss.detach()

                with torch.no_grad():
                    sel_idx = (
                        logits_cost / selector_gamma
                        + sample_gumbel(logits_cost)
                    ).argmax(dim=1, keepdim=True)
                    m_feat, m_sel = _gdfs_step_unmask(
                        m_feat, m_sel, sel_idx, has_available, x, x_masked_soft
                    )

            if batch_backward:
                stacked = torch.stack(step_losses)
                return stacked.mean(), stacked.detach().sum()
            return loss_sum, loss_sum

        run_episode: Any = _gdfs_episode_loss
        if (
            train_preloaded is not None
            and device.type == "cuda"
            and len(train_loader) >= 4
        ):
            run_episode = torch.compile(_gdfs_episode_loss)

        # For tracking best models with zero temperature.
        best_val = None
        best_zerotemp_selector = None
        best_zerotemp_predictor = None

        # Train separately with each temperature.
        total_epochs = 0
        for temp in np.geomspace(start_temp, end_temp, temp_steps):
            temp_t = torch.tensor(temp, device=device, dtype=x0.dtype)
            if verbose:
                log.info(
                    "%s temperature start | temperature=%.4g",
                    metric_prefix,
                    temp,
                )

            # Set up optimizer and lr scheduler.
            opt = optim.Adam(
                list(predictor.parameters()) + list(selector.parameters()),
                lr=lr,
            )
            scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                opt,
                mode=val_loss_mode,  # pyright: ignore[reportArgumentType]
                factor=factor,
                patience=patience,
                min_lr=min_lr,
            )

            # For tracking best models and early stopping.
            best_selector = deepcopy(selector)
            best_predictor = deepcopy(predictor)
            num_bad_epochs = 0
            epoch = 0

            for epoch in range(nepochs):
                selector.train()
                predictor.train()
                loss_dtype = (
                    torch.float32 if device.type == "mps" else torch.float64
                )
                epoch_train_loss = torch.zeros(
                    (), device=device, dtype=loss_dtype
                )
                n_train_batches = 0

                for x, y, _src, sel_avail in _iter_training_batches(
                    train_loader,
                    train_preloaded,
                    unmasker=unmasker,
                    device=device,
                    shuffle=True,
                    batch_size=train_bs,
                    drop_last=train_drop_last,
                ):
                    m_feat, m_sel = _initial_training_masks(
                        features=x,
                        labels=y,
                        feature_shape=feature_shape,
                        initializer=initializer,
                        selection_availability=sel_avail,
                    )
                    selector.zero_grad(set_to_none=True)
                    predictor.zero_grad(set_to_none=True)
                    loss_mean, loss_sum = run_episode(
                        x, y, m_feat, m_sel, temp_t
                    )
                    if x.dim() == 2:
                        loss_mean.backward()
                    epoch_train_loss += loss_sum.to(dtype=loss_dtype)
                    opt.step()
                    n_train_batches += 1

                avg_train = epoch_train_loss.item() / (
                    max(n_train_batches, 1) * max_features
                )

                # Calculate validation loss.
                selector.eval()
                predictor.eval()
                with torch.no_grad():
                    pred_list = []
                    hard_pred_list = []
                    label_list = []

                    for x, y, _src, sel_avail in _iter_training_batches(
                        val_loader,
                        val_preloaded,
                        unmasker=unmasker,
                        device=device,
                        shuffle=False,
                        batch_size=4096,
                        drop_last=False,
                    ):
                        m_feat, m_sel = _initial_training_masks(
                            features=x,
                            labels=y,
                            feature_shape=feature_shape,
                            initializer=initializer,
                            selection_availability=sel_avail,
                        )
                        hard_x_masked = _apply_model_mask(
                            mask_layer, x, m_feat
                        )

                        for _ in range(max_features):
                            logits = selector(hard_x_masked).flatten(1)
                            logits_cost = logits - log_cost - 1e6 * m_sel
                            has_available = (~m_sel.bool()).any(dim=1)

                            soft = selector_layer(
                                logits_cost, temp, deterministic=argmax
                            ) * has_available.unsqueeze(1)
                            if x.dim() == 4:
                                soft_feat = patch_soft_to_feature_soft(soft, x)
                            elif grouped_tabular:
                                assert feature_selection_ids is not None
                                soft_feat = soft[:, feature_selection_ids]
                            else:
                                soft_feat = soft
                            m_soft_feat = torch.maximum(m_feat, soft_feat)
                            sel_idx = torch.argmax(soft, dim=1, keepdim=True)
                            m_feat, m_sel = _gdfs_step_unmask(
                                m_feat,
                                m_sel,
                                sel_idx,
                                has_available,
                                x,
                                hard_x_masked,
                            )

                            x_masked = _apply_model_mask(
                                mask_layer, x, m_soft_feat
                            )
                            pred = predictor(x_masked)

                            hard_x_masked = _apply_model_mask(
                                mask_layer, x, m_feat
                            )
                            hard_pred = predictor(hard_x_masked)

                            pred_list.append(pred)
                            hard_pred_list.append(hard_pred)
                            label_list.append(y)

                    # Calculate mean loss.
                    pred = torch.cat(pred_list, 0)
                    hard_pred = torch.cat(hard_pred_list, 0)
                    y = torch.cat(label_list, 0)
                    val_loss = val_loss_fn(pred, y)
                    val_hard_loss = val_loss_fn(hard_pred, y)

                if verbose:
                    log.info(
                        "%s epoch %d/%d | total_epoch=%d | "
                        "temperature=%.4g | train_loss=%.4f | "
                        "val_loss=%.4f | hard_val_loss=%.4f",
                        metric_prefix,
                        epoch + 1,
                        nepochs,
                        epoch + 1 + total_epochs,
                        temp,
                        avg_train,
                        val_loss.item(),
                        val_hard_loss.item(),
                    )

                if metric_logger is not None:
                    metric_logger(
                        {
                            f"{metric_prefix}/epoch": float(
                                epoch + 1 + total_epochs
                            ),
                            f"{metric_prefix}/temperature": float(temp),
                            f"{metric_prefix}/train_loss": float(avg_train),
                            f"{metric_prefix}/val_loss": float(
                                val_loss.mean().item()
                            ),
                            f"{metric_prefix}/val_hard_loss": float(
                                val_hard_loss.mean().item()
                            ),
                        }
                    )

                # Update scheduler.
                scheduler.step(val_loss)

                # Check if best model.
                if val_loss == scheduler.best:
                    best_selector = deepcopy(selector)
                    best_predictor = deepcopy(predictor)
                    num_bad_epochs = 0
                else:
                    num_bad_epochs += 1

                # Check if best model with zero temperature.
                if (
                    (best_val is None)
                    or (val_loss_mode == "min" and val_hard_loss < best_val)
                    or (val_loss_mode == "max" and val_hard_loss > best_val)
                ):
                    best_val = val_hard_loss
                    best_zerotemp_selector = deepcopy(selector)
                    best_zerotemp_predictor = deepcopy(predictor)

                # Early stopping.
                if num_bad_epochs > early_stopping_epochs:
                    break

            # Update total epoch count.
            if verbose:
                log.info(
                    "%s temperature complete | temperature=%.4g | epochs=%d",
                    metric_prefix,
                    temp,
                    epoch + 1,
                )
            total_epochs += epoch + 1

            # Copy parameters from best model.
            restore_parameters(selector, best_selector)
            restore_parameters(predictor, best_predictor)

        # Copy parameters from best model with zero temperature.
        assert best_zerotemp_selector is not None
        assert best_zerotemp_predictor is not None
        restore_parameters(selector, best_zerotemp_selector)
        restore_parameters(predictor, best_zerotemp_predictor)


class GDFSAFAMethod(AFAMethod):
    def __init__(
        self,
        selector: nn.Module,
        predictor: nn.Module,
        device: torch.device,
        lambda_threshold: float | None = None,
        selection_costs: torch.Tensor | None = None,
        selector_hidden_layers: list[int] | None = None,
        predictor_hidden_layers: list[int] | None = None,
        dropout: float = 0.3,
        modality: str | None = "tabular",
        n_patches: int | None = None,
        d_in: int | None = None,
        d_out: int | None = None,
        n_selections: int | None = None,
        backbone_type: str = "resnet50",
    ):
        super().__init__()

        # Set up models and mask layer.
        self.selector: nn.Module = selector
        self.predictor: nn.Module = predictor
        self._device: torch.device = device
        if lambda_threshold is None:
            self.lambda_threshold: float = -math.inf
        else:
            self.lambda_threshold = lambda_threshold
        self._selection_costs: torch.Tensor | None = selection_costs
        self.selector_hidden_layers: list[int] = selector_hidden_layers or [
            128,
            128,
        ]
        self.predictor_hidden_layers: list[int] = predictor_hidden_layers or [
            128,
            128,
        ]
        self.dropout: float = dropout
        self.modality: str | None = modality
        # for image selection
        self.n_patches: int | None = n_patches
        self.d_in: int | None = d_in
        self.d_out: int | None = d_out
        self.n_selections: int | None = n_selections
        self.image_size: int | None = None
        self.patch_size: int | None = None
        self.mask_width: int | None = None
        self.backbone_type: str = backbone_type

    def _flat_mask_to_patch_mask(
        self, feature_mask: torch.Tensor
    ) -> torch.Tensor:
        assert feature_mask.dim() == 4
        B, C, H, W = feature_mask.shape
        ps = self.patch_size
        assert ps is not None
        ph = H // ps
        pw = W // ps
        fm = feature_mask.view(B, C, ph, ps, pw, ps)
        patch_revealed = fm.any(dim=(1, 3, 5))
        return patch_revealed.reshape(B, ph * pw)

    @override
    def predict(
        self,
        masked_features: MaskedFeatures,
        feature_mask: FeatureMask,
        label: Label | None = None,
        feature_shape: torch.Size | None = None,
    ) -> Label:
        if self.modality == "tabular":
            x_masked = _append_flat_mask(masked_features, feature_mask)
            pred = self.predictor(x_masked)
        else:
            pred = self.predictor(masked_features)
        return pred.softmax(dim=-1)

    @override
    def act(
        self,
        masked_features: MaskedFeatures,
        feature_mask: FeatureMask,
        selection_mask: SelectionMask | None = None,
        label: Label | None = None,
        feature_shape: torch.Size | None = None,
    ) -> AFAAction:
        with torch.no_grad():
            if self.modality == "tabular":
                x_masked_pred = _append_flat_mask(
                    masked_features, feature_mask
                )
                pred = self.predictor(x_masked_pred)
            else:
                pred = self.predictor(masked_features)

            entropy = get_entropy(pred)
            stop_mask = entropy < self.lambda_threshold

        if self.modality == "tabular":
            x_masked = _append_flat_mask(masked_features, feature_mask)
            logits = self.selector(x_masked).flatten(1)
            # TODO: currently assume that if we use CubeNMUnmasker, then we
            # have a non-None selection mask
            if selection_mask is not None:
                assert logits.shape == selection_mask.shape, (
                    f"selection_mask shape {selection_mask.shape} incompatible with logits {logits.shape}"
                )
                logits = logits - 1e6 * selection_mask.float()
            else:
                assert logits.shape == feature_mask.shape, (
                    f"feature_mask shape {feature_mask.shape} incompatible with logits {logits.shape}"
                )
                logits = logits - 1e6 * feature_mask
        else:
            logits = self.selector(masked_features)
            assert logits.dim() == 2, (
                f"Selector must return [B, N], got {logits.shape}"
            )
            patch_mask = self._flat_mask_to_patch_mask(feature_mask).float()
            logits = logits - 1e6 * patch_mask

        if self._selection_costs is not None:
            costs = self._selection_costs.to(self._device)
            costs = torch.clamp(costs, min=1e-12)
            scores = logits / costs.unsqueeze(0)
        else:
            scores = logits
        best_scores, best_idx = scores.max(dim=1)

        # stop_mask = best_scores < lam
        # all masked
        stop_mask = stop_mask | (best_scores < -1e5)

        selections = (best_idx + 1).to(dtype=torch.long).unsqueeze(-1)
        stop_mask = stop_mask.unsqueeze(-1)
        # 0 = stop
        selections = selections.masked_fill(stop_mask, 0)
        return selections

    @classmethod
    @override
    def load(cls, path: Path, device: torch.device) -> Self:
        checkpoint = torch.load(
            path / "model.pt", weights_only=False, map_location=device
        )
        arch = checkpoint["architecture"]
        lambda_threshold = checkpoint.get("lambda_threshold", None)
        selection_costs = checkpoint.get("selection_costs", None)
        feature_costs = checkpoint.get("feature_costs", None)
        if selection_costs is not None:
            selection_costs = selection_costs.to(device)
        elif feature_costs is not None:
            selection_costs = feature_costs.to(device)
        # tabular
        if arch["type"] == "mlp":
            d_in = arch["d_in"]
            d_out = arch["d_out"]
            n_selections = arch.get("n_selections", None)
            if n_selections is None:
                n_selections = d_in
            selector_hidden_layers = arch["selector_hidden_layers"]
            predictor_hidden_layers = arch["predictor_hidden_layers"]
            dropout = arch["dropout"]
            predictor = MLP(
                in_features=d_in * 2,
                out_features=d_out,
                num_cells=predictor_hidden_layers,
                activation_class=nn.ReLU,
                dropout=dropout,
            )
            selector = MLP(
                in_features=d_in * 2,
                out_features=n_selections,
                num_cells=selector_hidden_layers,
                activation_class=nn.ReLU,
                dropout=dropout,
            )

            model = cls(
                selector=selector,
                predictor=predictor,
                device=device,
                lambda_threshold=lambda_threshold,
                selection_costs=selection_costs,
                selector_hidden_layers=selector_hidden_layers,
                predictor_hidden_layers=predictor_hidden_layers,
                dropout=dropout,
                modality="tabular",
                d_in=d_in,
                d_out=d_out,
                n_selections=n_selections,
            )
            model.selector.load_state_dict(checkpoint["selector_state_dict"])
            model.predictor.load_state_dict(checkpoint["predictor_state_dict"])
            model.selector.eval()
            model.predictor.eval()
            return model.to(device)

        if arch["type"] in ("resnet18", "resnet50"):
            d_out = arch["d_out"]
            if arch["type"] == "resnet18":
                base = resnet18(pretrained=False)
            else:
                base = resnet50(pretrained=False)
            backbone_net, expansion = ResNet18Backbone(base)
            predictor = Predictor(backbone_net, expansion, d_out)
            selector = ConvNet(backbone_net, expansion, 0.5)

            model = cls(
                selector=selector,
                predictor=predictor,
                device=device,
                lambda_threshold=lambda_threshold,
                selection_costs=selection_costs,
                modality="image",
                n_patches=int(arch["mask_width"]) ** 2,
                d_out=d_out,
                backbone_type=str(arch["type"]),
            )

            model.mask_width = int(arch["mask_width"])
            model.patch_size = int(arch["patch_size"])
            model.image_size = int(arch["image_size"])

            model.selector.load_state_dict(checkpoint["selector_state_dict"])
            model.predictor.load_state_dict(checkpoint["predictor_state_dict"])
            model.selector.eval()
            model.predictor.eval()
            return model.to(device)
        msg = "Unrecognized checkpoint format"
        raise ValueError(msg)

    @override
    def save(self, path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)
        if self.modality == "tabular":
            arch = {
                "type": "mlp",
                "d_in": self.d_in,
                "d_out": self.d_out,
                "n_selections": self.n_selections,
                "selector_hidden_layers": self.selector_hidden_layers,
                "predictor_hidden_layers": self.predictor_hidden_layers,
                "dropout": self.dropout,
                "model_type": "tabular",
            }
        else:
            backbone_type = self.backbone_type
            arch = {
                "type": backbone_type,
                "backbone": backbone_type,
                "image_size": getattr(self, "image_size", 224),
                "patch_size": getattr(self, "patch_size", 16),
                "mask_width": getattr(self, "mask_width", 14),
                "d_out": self.d_out,
                "model_type": "image",
            }
        payload = {
            "selector_state_dict": self.selector.state_dict(),
            "predictor_state_dict": self.predictor.state_dict(),
            "architecture": arch,
            "lambda_threshold": float(self.lambda_threshold),
            "selection_costs": self._selection_costs.detach().cpu()
            if self._selection_costs is not None
            else None,
        }
        torch.save(payload, Path(path) / "model.pt")

    @override
    def to(self, device: torch.device) -> Self:
        self.selector = self.selector.to(device)
        self.predictor = self.predictor.to(device)
        self._device = device
        return self

    @property
    @override
    def device(self) -> torch.device:
        return self._device

    @property
    @override
    def has_builtin_classifier(self) -> bool:
        return True

    @property
    @override
    def cost_param(self) -> float | None:
        return float(self.lambda_threshold)

    @override
    def set_cost_param(self, cost_param: float) -> None:
        self.lambda_threshold = cost_param


class CMIEstimator(nn.Module):
    """Greedy CMI estimation module."""

    def __init__(
        self,
        value_network: nn.Module,
        predictor: nn.Module,
        mask_layer: MaskLayer | MaskLayer2d,
        initializer: AFAInitializer,
        unmasker: AFAUnmasker,
    ):
        super().__init__()

        # Save network modules.
        self.value_network: nn.Module = value_network
        self.predictor: nn.Module = predictor
        self.mask_layer: MaskLayer | MaskLayer2d = mask_layer
        self.initializer: AFAInitializer = initializer
        self.unmasker: AFAUnmasker = unmasker

    def _to_class_indices(self, y: torch.Tensor) -> torch.Tensor:
        if y.ndim >= 2:
            return y.argmax(dim=-1).long()
        return y.long()

    def fit(  # noqa: PLR0915, PLR0912, C901
        self,
        train_loader: DataLoader[tuple[torch.Tensor, torch.Tensor]],
        val_loader: DataLoader[tuple[torch.Tensor, torch.Tensor]],
        lr: float,
        nepochs: int,
        max_features: int,
        eps: float,
        loss_fn: nn.Module,
        val_loss_fn: nn.Module | None,
        val_loss_mode: str | None,
        factor: float = 0.2,
        patience: int = 2,
        min_lr: float = 1e-6,
        early_stopping_epochs: int | None = None,
        eps_decay: float = 0.2,
        eps_steps: int = 1,
        feature_costs: torch.Tensor | None = None,
        cmi_scaling: str = "bounded",
        verbose: bool = True,  # noqa: FBT002
        metric_logger: Callable[[dict[str, float]], None] | None = None,
        metric_prefix: str = "cmi_estimator",
        train_feature_restoration_fn: AFAFeatureRestorationFn | None = None,
        val_feature_restoration_fn: AFAFeatureRestorationFn | None = None,
    ) -> None:
        if val_loss_fn is None:
            val_loss_fn = loss_fn
            val_loss_mode = "min"
        elif val_loss_mode is None:
            msg = "must specify val_loss_mode (min or max) when validation_loss_fn is specified"
            raise ValueError(msg)
        if early_stopping_epochs is None:
            early_stopping_epochs = patience + 1
        value_network: nn.Module = self.value_network
        predictor: nn.Module = self.predictor
        mask_layer: MaskLayer | MaskLayer2d = self.mask_layer
        initializer: AFAInitializer = self.initializer
        unmasker: AFAUnmasker = self.unmasker

        device = next(predictor.parameters()).device
        val_loss_fn = val_loss_fn.to(device)
        value_network = value_network.to(device)

        if mask_layer.mask_size is not None:
            mask_size = int(mask_layer.mask_size)
        else:
            x = next(iter(val_loader))[0]
            mask_size = x.shape[1:].numel()

        x0 = next(iter(val_loader))[0]
        x0 = x0.to(device)
        feature_shape = torch.Size(list(x0.shape[1:]))
        feature_selection_ids = _feature_selection_ids(
            unmasker, feature_shape, device
        )

        if feature_costs is None:
            if len(feature_shape) == 3:
                C, H, W = feature_shape
                feature_costs = torch.ones((C, H, W), device="cpu")
            else:
                feature_costs = torch.ones(mask_size, device="cpu")
        elif isinstance(feature_costs, np.ndarray):
            feature_costs = torch.tensor(feature_costs).to("cpu")
        selection_costs = unmasker.get_selection_costs(feature_costs).to(
            device
        )
        selection_costs = torch.clamp(selection_costs, min=1e-12)

        n_selections = unmasker.get_n_selections(feature_shape)
        opt = optim.Adam(
            nn.ModuleList([value_network, predictor]).parameters(),
            lr=lr,
        )
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            opt,
            mode=val_loss_mode,  # pyright: ignore[reportArgumentType]
            factor=factor,
            patience=patience,
            min_lr=min_lr,
        )

        train_preloaded = _preload_tabular_loader(
            train_loader, unmasker=unmasker, device=device
        )
        val_preloaded = _preload_tabular_loader(
            val_loader, unmasker=unmasker, device=device
        )
        train_bs = train_loader.batch_size or 128
        train_drop_last = bool(getattr(train_loader, "drop_last", False))
        is_direct_tabular = (
            isinstance(unmasker, DirectUnmasker) and len(feature_shape) == 1
        )

        def _dime_episode_loss(
            x: torch.Tensor,
            y: torch.Tensor,
            m_feat: torch.Tensor,
            m_sel: torch.Tensor,
            source_availability: torch.Tensor,
            eps_t: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            value_network_loss_total = torch.zeros((), device=x.device)
            step_losses: list[torch.Tensor] = []

            x_masked = _apply_model_mask(mask_layer, x, m_feat)
            pred_without_next_feature = predictor(x_masked)
            loss_without_next_feature = loss_fn(pred_without_next_feature, y)
            pred_loss = loss_without_next_feature.mean()
            pred_loss_total = pred_loss.detach()

            step_losses.append(pred_loss)
            pred_without_next_feature = pred_without_next_feature.detach()
            loss_without_next_feature = loss_without_next_feature.detach()

            for _ in range(max_features):
                x_masked = _apply_model_mask(mask_layer, x, m_feat)
                if cmi_scaling == "bounded":
                    entropy = get_entropy(pred_without_next_feature).unsqueeze(
                        1
                    )
                    pred_cmi = value_network(x_masked).sigmoid() * entropy
                elif cmi_scaling == "positive":
                    pred_cmi = torch.nn.functional.softplus(
                        value_network(x_masked)
                    )
                else:
                    pred_cmi = value_network(x_masked)

                with torch.no_grad():
                    available = ~m_sel.bool()
                    has_available = available.any(dim=1)
                    has_available_col = has_available.unsqueeze(1)
                    scores = (pred_cmi / selection_costs).masked_fill(
                        ~available, -torch.inf
                    )
                    best = torch.argmax(scores, dim=1)
                    random_scores = torch.rand_like(pred_cmi).masked_fill(
                        ~available, -1.0
                    )
                    random = torch.argmax(random_scores, dim=1)
                    exploit = (torch.rand(len(x), device=x.device) > eps_t).to(
                        dtype=torch.long
                    )
                    actions = exploit * best + (1 - exploit) * random
                    afa_selection = actions.unsqueeze(1)
                    m_sel = m_sel.scatter(
                        1,
                        afa_selection,
                        torch.where(
                            has_available_col,
                            1.0,
                            m_sel.gather(1, afa_selection),
                        ),
                    )
                    previous_feature_mask = m_feat
                    if is_direct_tabular:
                        m_feat = m_feat.scatter(
                            1,
                            afa_selection,
                            torch.where(
                                has_available_col,
                                1.0,
                                m_feat.gather(1, afa_selection),
                            ),
                        )
                    else:
                        m_feat = _unmask_available_rows(
                            unmasker=unmasker,
                            masked_features=x_masked,
                            feature_mask=m_feat,
                            features=x,
                            selection=afa_selection,
                            selection_mask=m_sel,
                            has_available=has_available,
                            feature_shape=feature_shape,
                            feature_selection_ids=feature_selection_ids,
                        )
                    x = restore_acquired_features(
                        x,
                        previous_feature_mask.bool(),
                        m_feat.bool(),
                        source_availability,
                        train_feature_restoration_fn,
                    )

                x_masked = _apply_model_mask(self.mask_layer, x, m_feat)
                pred_with_next_feature = predictor(x_masked)
                loss_with_next_feature = loss_fn(pred_with_next_feature, y)

                delta = (
                    loss_without_next_feature - loss_with_next_feature.detach()
                )
                squared_error = torch.square(
                    pred_cmi.gather(1, afa_selection).squeeze(1) - delta
                )
                squared_error *= has_available
                value_network_loss = squared_error.sum() / (
                    has_available.sum().clamp_min(1)
                )

                step_losses.append(
                    value_network_loss + loss_with_next_feature.mean()
                )
                value_network_loss_total = (
                    value_network_loss_total + value_network_loss.detach()
                )
                pred_loss_total = (
                    pred_loss_total + loss_with_next_feature.mean().detach()
                )
                loss_without_next_feature = loss_with_next_feature.detach()
                pred_without_next_feature = pred_with_next_feature.detach()

            return (
                torch.stack(step_losses).mean(),
                value_network_loss_total / max_features,
                pred_loss_total / (max_features + 1),
            )

        run_dime_episode: Any = _dime_episode_loss
        if (
            train_preloaded is not None
            and train_feature_restoration_fn is None
            and device.type == "cuda"
            and len(train_loader) >= 4
        ):
            run_dime_episode = torch.compile(_dime_episode_loss)

        # For tracking best models and early stopping.
        best_value_network = deepcopy(value_network)
        best_predictor = deepcopy(predictor)
        num_bad_epochs = 0
        num_epsilon_steps = 0

        for epoch in range(nepochs):
            # Switch models to training mode.
            value_network.train()
            predictor.train()
            value_losses = []
            pred_losses = []
            eps_t = torch.tensor(eps, device=device)

            for (
                batch_x,
                y,
                source_availability,
                batch_sel_avail,
            ) in _iter_training_batches(
                train_loader,
                train_preloaded,
                unmasker=unmasker,
                device=device,
                shuffle=True,
                batch_size=train_bs,
                drop_last=train_drop_last,
            ):
                x = batch_x
                selection_availability = (
                    torch.ones_like(batch_sel_avail)
                    if train_feature_restoration_fn is not None
                    else batch_sel_avail
                )

                m_feat, m_sel = _initial_training_masks(
                    features=x,
                    labels=y,
                    feature_shape=feature_shape,
                    initializer=initializer,
                    selection_availability=selection_availability,
                )
                x = restore_acquired_features(
                    x,
                    torch.zeros_like(m_feat, dtype=torch.bool),
                    m_feat.bool(),
                    source_availability,
                    train_feature_restoration_fn,
                )

                opt.zero_grad(set_to_none=True)
                loss_mean, v_loss, p_loss = run_dime_episode(
                    x, y, m_feat, m_sel, source_availability, eps_t
                )
                loss_mean.backward()
                opt.step()

                value_losses.append(v_loss)
                pred_losses.append(p_loss)

            train_value_loss = torch.stack(value_losses).mean()
            train_pred_loss = torch.stack(pred_losses).mean()

            # Calculate validation loss.
            value_network.eval()
            predictor.eval()
            val_preds = [[] for _ in range(max_features + 1)]
            val_targets = []

            with torch.no_grad():
                for (
                    val_x,
                    y,
                    source_availability,
                    val_sel_avail,
                ) in _iter_training_batches(
                    val_loader,
                    val_preloaded,
                    unmasker=unmasker,
                    device=device,
                    shuffle=False,
                    batch_size=4096,
                    drop_last=False,
                ):
                    x = val_x
                    selection_availability = (
                        torch.ones_like(val_sel_avail)
                        if val_feature_restoration_fn is not None
                        else val_sel_avail
                    )

                    # Setup.
                    m_feat, m_sel = _initial_training_masks(
                        features=x,
                        labels=y,
                        feature_shape=feature_shape,
                        initializer=initializer,
                        selection_availability=selection_availability,
                    )
                    x = restore_acquired_features(
                        x,
                        torch.zeros_like(m_feat, dtype=torch.bool),
                        m_feat.bool(),
                        source_availability,
                        val_feature_restoration_fn,
                    )
                    x_masked = _apply_model_mask(self.mask_layer, x, m_feat)
                    pred = predictor(x_masked)
                    val_preds[0].append(pred)

                    for i in range(1, max_features + 1):
                        # Estimate CMI using value network.
                        x_masked = _apply_model_mask(mask_layer, x, m_feat)
                        if cmi_scaling == "bounded":
                            entropy = get_entropy(pred).unsqueeze(1)
                            pred_cmi = (
                                value_network(x_masked).sigmoid() * entropy
                            )
                        elif cmi_scaling == "positive":
                            pred_cmi = torch.nn.functional.softplus(
                                value_network(x_masked)
                            )
                        else:
                            pred_cmi = value_network(x_masked)

                        # Select next feature, ensure no repeats.
                        pred_cmi -= 1e6 * m_sel
                        has_available = (~m_sel.bool()).any(dim=1)
                        best_feature_index = torch.argmax(
                            pred_cmi / selection_costs, dim=1
                        )
                        performed = ind_to_onehot(
                            best_feature_index,
                            n_selections,
                        )
                        performed *= has_available.unsqueeze(1)
                        m_sel = torch.max(
                            m_sel,
                            performed,
                        )
                        afa_selection = best_feature_index.to(torch.long)
                        afa_selection = afa_selection.unsqueeze(1)
                        previous_feature_mask = m_feat
                        m_feat = _unmask_available_rows(
                            unmasker=unmasker,
                            masked_features=x_masked,
                            feature_mask=m_feat,
                            features=x,
                            selection=afa_selection,
                            selection_mask=m_sel,
                            has_available=has_available,
                            feature_shape=feature_shape,
                            feature_selection_ids=feature_selection_ids,
                        )
                        x = restore_acquired_features(
                            x,
                            previous_feature_mask.bool(),
                            m_feat.bool(),
                            source_availability,
                            val_feature_restoration_fn,
                        )

                        # Make prediction.
                        x_masked = _apply_model_mask(
                            self.mask_layer, x, m_feat
                        )
                        pred = self.predictor(x_masked)
                        val_preds[i].append(pred)

                    val_targets.append(y)

                # Calculate mean loss.
                y_val = torch.cat(val_targets)
                preds_cat = [torch.cat(p) for p in val_preds]
                val_pred_losses = [loss_fn(p, y_val).mean() for p in preds_cat]
                val_scores = [val_loss_fn(p, y_val) for p in preds_cat]
                val_loss_mean = torch.stack(val_pred_losses).mean()
                val_perf_mean = torch.stack(val_scores).mean()
                val_loss_final = val_pred_losses[-1]
                val_perf_final = val_scores[-1]

            # log_payload = {
            #     "cmi_estimator/train_loss": total_loss / (max_features + 1),
            # }
            # if user_supplied_val_metric:
            #     log_payload["cmi_estimator/val_accuracy"] = val_perf_mean
            # else:
            #     log_payload["cmi_estimator/val_loss"] = val_loss_mean
            # wandb.log(
            #     {
            #         "cmi_estimator/train_loss": total_loss
            #         / (max_features + 1),
            #         "cmi_estimator/val_loss": val_loss_mean,
            #         "cmi_estimator/val_accuracy": val_perf_mean,
            #     }
            # )
            # wandb.log(log_payload)

            # Log scalar progress; per-instance validation values remain in the
            # metric artifacts rather than flooding the console.
            if verbose:
                log.info(
                    "DIME epoch %d/%d | train_cmi_loss=%.4f | "
                    "train_prediction_loss=%.4f | val_loss=%.4f | "
                    "final_val_loss=%.4f | epsilon=%.2e",
                    epoch + 1,
                    nepochs,
                    train_value_loss.item(),
                    train_pred_loss.item(),
                    val_loss_mean.item(),
                    val_loss_final.item(),
                    eps,
                )

            if metric_logger is not None:
                metric_logger(
                    {
                        f"{metric_prefix}/epoch": float(epoch + 1),
                        f"{metric_prefix}/train_value_loss": float(
                            train_value_loss.item()
                        ),
                        f"{metric_prefix}/train_predictor_loss": float(
                            train_pred_loss.item()
                        ),
                        f"{metric_prefix}/val_loss_mean": float(
                            val_loss_mean.mean().item()
                        ),
                        f"{metric_prefix}/val_perf_mean": float(
                            val_perf_mean.mean().item()
                        ),
                        f"{metric_prefix}/val_loss_final": float(
                            val_loss_final.mean().item()
                        ),
                        f"{metric_prefix}/val_perf_final": float(
                            val_perf_final.mean().item()
                        ),
                        f"{metric_prefix}/epsilon": float(eps),
                    }
                )

            # Update scheduler.
            scheduler.step(val_perf_mean)

            # Check if best model.
            if val_perf_mean == scheduler.best:
                best_value_network = deepcopy(value_network)
                best_predictor = deepcopy(predictor)
                num_bad_epochs = 0
            else:
                num_bad_epochs += 1

            # Decay epsilon.
            if num_bad_epochs > early_stopping_epochs:
                eps = eps * eps_decay
                num_bad_epochs = 0
                num_epsilon_steps += 1
                log.info(
                    "DIME epsilon decay %d/%d | epsilon=%.2e",
                    num_epsilon_steps,
                    eps_steps,
                    eps,
                )

                # Early stopping.
                if num_epsilon_steps >= eps_steps:
                    break

                # Reset optimizer learning rate. Could fully reset optimizer and scheduler, but this is simpler.
                for g in opt.param_groups:
                    g["lr"] = lr

        # Copy parameters from best model.
        restore_parameters(value_network, best_value_network)
        restore_parameters(predictor, best_predictor)


class DIMEAFAMethod(AFAMethod):
    def __init__(
        self,
        value_network: nn.Module,
        predictor: nn.Module,
        device: torch.device,
        lambda_threshold: float | None = None,
        selection_costs: torch.Tensor | None = None,
        value_network_hidden_layers: list[int] | None = None,
        predictor_hidden_layers: list[int] | None = None,
        dropout: float = 0.3,
        modality: str | None = "tabular",
        n_patches: int | None = None,
        d_in: int | None = None,
        d_out: int | None = None,
        n_selections: int | None = None,
        backbone_type: str = "resnet50",
    ):
        super().__init__()

        # Save network modules.
        self.value_network: nn.Module = value_network
        self.predictor: nn.Module = predictor
        self._device: torch.device = device
        if lambda_threshold is None:
            self.lambda_threshold: float = -math.inf
        else:
            self.lambda_threshold = lambda_threshold
        self._selection_costs: torch.Tensor | None = selection_costs
        self.value_network_hidden_layers: list[int] = (
            value_network_hidden_layers or [128, 128]
        )
        self.predictor_hidden_layers: list[int] = predictor_hidden_layers or [
            128,
            128,
        ]
        self.dropout: float = dropout
        self.modality: str | None = modality
        self.n_patches: int | None = n_patches
        self.d_in: int | None = d_in
        self.d_out: int | None = d_out
        self.n_selections: int | None = n_selections
        self.image_size: int | None = None
        self.patch_size: int | None = None
        self.mask_width: int | None = None
        self.backbone_type: str = backbone_type

    def _flat_mask_to_patch_mask(
        self, feature_mask: torch.Tensor
    ) -> torch.Tensor:
        # need to check, ph, pw, which comes first?
        assert feature_mask.dim() == 4
        B, C, H, W = feature_mask.shape
        ps = self.patch_size
        assert ps is not None
        ph = H // ps
        pw = W // ps
        fm = feature_mask.view(B, C, ph, ps, pw, ps)
        patch_revealed = fm.any(dim=(1, 3, 5))
        return patch_revealed.reshape(B, ph * pw)

    @override
    def predict(
        self,
        masked_features: MaskedFeatures,
        feature_mask: FeatureMask,
        label: Label | None = None,
        feature_shape: torch.Size | None = None,
    ) -> Label:
        if self.modality == "tabular":
            x_masked = _append_flat_mask(masked_features, feature_mask)
            pred = self.predictor(x_masked)
        else:
            pred = self.predictor(masked_features)
        return pred.softmax(dim=-1)

    @override
    def act(
        self,
        masked_features: MaskedFeatures,
        feature_mask: FeatureMask,
        selection_mask: SelectionMask | None = None,
        label: Label | None = None,
        feature_shape: torch.Size | None = None,
    ) -> AFAAction:
        if self.modality == "tabular":
            x_masked = _append_flat_mask(masked_features, feature_mask)
            # pred = self.predict(masked_features, feature_mask)
            pred = self.predictor(x_masked)
            entropy = get_entropy(pred).unsqueeze(1)
            pred_cmi = self.value_network(x_masked).sigmoid() * entropy
            if selection_mask is not None:
                assert pred_cmi.shape == selection_mask.shape, (
                    f"selection_mask shape {selection_mask.shape} incompatible with pred_cmi {pred_cmi.shape}"
                )
                pred_cmi -= 1e6 * selection_mask.float()
            else:
                assert pred_cmi.shape == feature_mask.shape, (
                    f"feature_mask shape {feature_mask.shape} incompatible with pred_cmi {pred_cmi.shape}"
                )
                pred_cmi -= 1e6 * feature_mask
        else:
            pred = self.predictor(masked_features)
            entropy = get_entropy(pred).unsqueeze(1)
            pred_cmi = self.value_network(masked_features).sigmoid() * entropy
            patch_mask = self._flat_mask_to_patch_mask(feature_mask).float()
            pred_cmi = pred_cmi - 1e6 * patch_mask

        if self._selection_costs is not None:
            costs = self._selection_costs.to(self._device)
            costs = torch.clamp(costs, min=1e-12)
            scores = pred_cmi / costs.unsqueeze(0)
        else:
            scores = pred_cmi
        best_scores, best_idx = scores.max(dim=1)
        lam = self.lambda_threshold
        stop_mask = best_scores < lam
        stop_mask = stop_mask | (best_scores < -1e5)

        selections = (best_idx + 1).to(dtype=torch.long).unsqueeze(-1)
        stop_mask = stop_mask.unsqueeze(-1)
        selections = selections.masked_fill(stop_mask, 0)
        return selections

    @classmethod
    @override
    def load(cls, path: Path, device: torch.device) -> Self:
        checkpoint = torch.load(
            path / "model.pt", weights_only=False, map_location=device
        )
        arch = checkpoint["architecture"]
        lambda_threshold = checkpoint.get("lambda_threshold", None)
        selection_costs = checkpoint.get("selection_costs", None)
        feature_costs = checkpoint.get("feature_costs", None)
        if selection_costs is not None:
            selection_costs = selection_costs.to(device)
        elif feature_costs is not None:
            selection_costs = feature_costs.to(device)
        if arch["type"] == "mlp":
            d_in = arch["d_in"]
            d_out = arch["d_out"]
            n_selections = arch.get("n_selections", None)
            if n_selections is None:
                n_selections = d_in
            value_network_hidden_layers = arch["value_network_hidden_layers"]
            predictor_hidden_layers = arch["predictor_hidden_layers"]
            dropout = arch["dropout"]
            predictor = MLP(
                in_features=d_in * 2,
                out_features=d_out,
                num_cells=predictor_hidden_layers,
                activation_class=nn.ReLU,
                dropout=dropout,
            )
            value_network = MLP(
                in_features=d_in * 2,
                out_features=n_selections,
                num_cells=value_network_hidden_layers,
                activation_class=nn.ReLU,
                dropout=dropout,
            )

            model = cls(
                value_network=value_network,
                predictor=predictor,
                device=device,
                lambda_threshold=lambda_threshold,
                selection_costs=selection_costs,
                value_network_hidden_layers=value_network_hidden_layers,
                predictor_hidden_layers=predictor_hidden_layers,
                dropout=dropout,
                modality="tabular",
                d_in=d_in,
                d_out=d_out,
                n_selections=n_selections,
            )
            model.value_network.load_state_dict(
                checkpoint["value_network_state_dict"]
            )
            model.predictor.load_state_dict(checkpoint["predictor_state_dict"])
            model.value_network.eval()
            model.predictor.eval()
            return model.to(device)

        if arch["type"] in ("resnet18", "resnet50"):
            d_out = arch["d_out"]
            if arch["type"] == "resnet18":
                base = resnet18(pretrained=False)
            else:
                base = resnet50(pretrained=False)
            backbone_net, expansion = ResNet18Backbone(base)
            predictor = Predictor(backbone_net, expansion, d_out)
            value_network = ConvNet(backbone_net, expansion, 0.5)

            model = cls(
                value_network=value_network,
                predictor=predictor,
                device=device,
                lambda_threshold=lambda_threshold,
                selection_costs=selection_costs,
                modality="image",
                n_patches=int(arch["mask_width"]) ** 2,
                d_out=d_out,
                backbone_type=str(arch["type"]),
            )
            model.mask_width = int(arch["mask_width"])
            model.patch_size = int(arch["patch_size"])
            model.image_size = int(arch["image_size"])

            model.value_network.load_state_dict(
                checkpoint["value_network_state_dict"]
            )
            model.predictor.load_state_dict(checkpoint["predictor_state_dict"])
            model.value_network.eval()
            model.predictor.eval()
            return model.to(device)
        msg = "Unrecognized checkpoint format"
        raise ValueError(msg)

    @override
    def save(self, path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)
        if self.modality == "tabular":
            arch = {
                "type": "mlp",
                "d_in": self.d_in,
                "d_out": self.d_out,
                "n_selections": self.n_selections,
                "value_network_hidden_layers": self.value_network_hidden_layers,
                "predictor_hidden_layers": self.predictor_hidden_layers,
                "dropout": self.dropout,
                "model_type": "tabular",
            }
        else:
            backbone_type = self.backbone_type
            arch = {
                "type": backbone_type,
                "backbone": backbone_type,
                "image_size": getattr(self, "image_size", 224),
                "patch_size": getattr(self, "patch_size", 16),
                "mask_width": getattr(self, "mask_width", 14),
                "d_out": self.d_out,
                "model_type": "image",
            }
        payload = {
            "value_network_state_dict": self.value_network.state_dict(),
            "predictor_state_dict": self.predictor.state_dict(),
            "architecture": arch,
            "lambda_threshold": float(self.lambda_threshold),
            "selection_costs": self._selection_costs.detach().cpu()
            if self._selection_costs is not None
            else None,
        }
        torch.save(payload, Path(path) / "model.pt")

    @override
    def to(self, device: torch.device) -> Self:
        self.value_network = self.value_network.to(device)
        self.predictor = self.predictor.to(device)
        self._device = device
        return self

    @property
    @override
    def device(self) -> torch.device:
        return self._device

    @property
    @override
    def has_builtin_classifier(self) -> bool:
        return True

    @property
    @override
    def cost_param(self) -> float | None:
        return float(self.lambda_threshold)

    @override
    def set_cost_param(self, cost_param: float) -> None:
        self.lambda_threshold = cost_param
