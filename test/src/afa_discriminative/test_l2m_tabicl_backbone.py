"""Behavioral checks for the separate-backbone experimental hybrid."""

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
import torch
from tabicl._model.tabicl import TabICL
from tabicl._sklearn.preprocessing import (
    PreprocessingPipeline,
    TransformToNumerical,
)

from afabench.components.methods.discriminative.l2m.models import (
    L2MModel,
)
from afabench.components.methods.discriminative.l2m_tabicl.predictor import (
    FrozenTabICLPredictor,
)
from afabench.components.methods.discriminative.l2m_tabicl_backbone.afa_methods import (
    L2MTabICLBackboneAFAMethod,
)
from afabench.components.methods.discriminative.l2m_tabicl_backbone.numerical import (
    NumericalTransform,
)
from afabench.components.methods.discriminative.l2m_tabicl_backbone.objective import (
    optimizer_for,
    prefix_logits,
    safe_batch,
    select,
    trajectory_objective,
)
from afabench.components.methods.discriminative.l2m_tabicl_backbone.train import (
    gradient_norm,
)
from afabench.components.unmaskers.config import UnmaskerConfig
from afabench.core.bundle_system.bundle import load_bundle, save_bundle
from afabench.testing.provenance import placeholder_provenance


@pytest.fixture(autouse=True)
def single_thread() -> Iterator[None]:
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    torch.manual_seed(19)
    yield
    torch.set_num_threads(threads)


def small_model(features: int = 3, classes: int = 2) -> L2MModel:
    return L2MModel.build(
        features,
        classes,
        model_dim=8,
        embedding_depth=1,
        prediction_depth=1,
        n_layers=1,
        n_heads=2,
        feedforward_dim=16,
        dropout=0.0,
    )


def write_tabicl(path: Path, classes: int = 2) -> None:
    config = {
        "max_classes": classes,
        "embed_dim": 8,
        "col_num_blocks": 1,
        "col_nhead": 2,
        "col_num_inds": 4,
        "col_feature_group": False,
        "col_target_aware": True,
        "col_ssmax": "none",
        "row_num_blocks": 1,
        "row_nhead": 2,
        "row_num_cls": 2,
        "icl_num_blocks": 1,
        "icl_nhead": 2,
        "icl_ssmax": "none",
        "dropout": 0.0,
        "zero_init": False,
    }
    model = TabICL(**config)
    torch.save({"config": config, "state_dict": model.state_dict()}, path)


@pytest.fixture
def predictor(tmp_path: Path) -> FrozenTabICLPredictor:
    path = tmp_path / "tabicl.pt"
    write_tabicl(path)
    return FrozenTabICLPredictor(path)


def batch() -> dict[str, torch.Tensor]:
    return {
        "xc": torch.randn(1, 4, 3),
        "yc": torch.tensor([[[0.0], [1.0], [0.0], [1.0]]]),
        "rc": torch.ones(1, 4, 3),
        "xt": torch.tensor([[[1.0, -2.0, 3.0], [-3.0, 2.0, -1.0]]]),
        "yt": torch.tensor([[[1.0], [0.0]]]),
        "rt": torch.ones(1, 2, 3),
        "maskt": torch.zeros(1, 2, 3),
    }


def test_torch_preprocessing_matches_installed_package_and_has_input_gradient() -> (
    None
):
    context = torch.randn(12, 3)
    context[2, 1] = torch.nan
    transform = NumericalTransform(context)
    numerical = TransformToNumerical()
    values = numerical.fit_transform(context.numpy())
    pipeline = PreprocessingPipeline(normalization_method="none").fit(values)
    query = torch.tensor([[2.0, -1.0, 0.5]], requires_grad=True)
    expected = pipeline.transform(numerical.transform(query.detach().numpy()))
    np.testing.assert_allclose(
        transform(query).detach().numpy(), expected, atol=1e-6
    )
    transform(query).sum().backward()
    assert torch.isfinite(query.grad).all()
    assert query.grad.abs().sum() > 0


def test_selection_reveals_original_feature_and_blocks_exhausted_rows() -> (
    None
):
    logits = torch.tensor(
        [[[0.0, 100.0, 1.0], [100.0, 0.0, 1.0]]], requires_grad=True
    )
    available = torch.tensor([[[0.0, 1.0, 0.0], [0.0, 0.0, 0.0]]])
    chosen = select(logits, available, 1.0)
    assert torch.equal(chosen, available)
    values = torch.tensor([[5.0, 9.0, -3.0]])
    transform = NumericalTransform(torch.randn(8, 3))
    revealed = transform.reveal(values, chosen[0, :1])
    expected = transform(
        torch.stack([transform.fill[0], values[0, 1], transform.fill[2]])[None]
    )
    torch.testing.assert_close(revealed, expected)


def test_loss_connects_tabicl_inputs_selection_policy_and_backbone(
    predictor: FrozenTabICLPredictor,
) -> None:
    model = small_model()
    optimizer = optimizer_for(model, policy_lr=1e-3, backbone_lr=1e-3)
    data = batch()
    scores = model.ltm.select_action(data, autoreg=True)
    chosen = select(scores, data["rt"], 1.0)
    chosen.retain_grad()
    inputs: list[torch.Tensor] = []

    def capture(
        _module: torch.nn.Module, args: tuple[torch.Tensor, ...]
    ) -> None:
        args[0].retain_grad()
        inputs.append(args[0])

    handle = predictor.model.register_forward_pre_hook(capture)
    logits = prefix_logits(
        predictor, data, chosen, task=0, query=0, n_classes=2
    )
    handle.remove()
    loss = torch.nn.functional.cross_entropy(logits[None], torch.tensor([1]))
    loss.backward()
    assert chosen.grad is not None
    assert chosen.grad.abs().sum() > 0
    assert inputs[0].grad is not None
    assert inputs[0].grad.abs().sum() > 0
    assert torch.isfinite(chosen.grad).all()
    assert torch.isfinite(inputs[0].grad).all()
    assert gradient_norm(list(model.ltm.selector.parameters())) > 0
    assert gradient_norm(list(model.ltm.embedder.parameters())) > 0
    assert gradient_norm(list(model.ltm.encoder.parameters())) > 0
    before = {k: v.clone() for k, v in model.state_dict().items()}
    frozen = {k: v.clone() for k, v in predictor.state_dict().items()}
    optimizer.step()
    for prefix in ("ltm.selector.", "ltm.embedder.", "ltm.encoder."):
        assert any(
            not torch.equal(before[k], v)
            for k, v in model.state_dict().items()
            if k.startswith(prefix)
        )
    assert all(
        torch.equal(before[k], v)
        for k, v in model.state_dict().items()
        if k.startswith("ltm.predictor.")
    )
    assert all(p.grad is None for p in model.ltm.predictor.parameters())
    assert all(
        p.grad is None and not p.requires_grad for p in predictor.parameters()
    )
    assert all(
        torch.equal(frozen[k], v) for k, v in predictor.state_dict().items()
    )


def test_current_future_labels_and_unavailable_values_cannot_leak(
    predictor: FrozenTabICLPredictor,
) -> None:
    model = small_model().eval()
    data = batch()
    data["rc"][0, 0, 1] = 0
    data["rt"][0, :, 2] = 0
    changed = {k: v.clone() for k, v in data.items()}
    changed["xc"][0, 0, 1] = torch.nan
    changed["xt"][0, :, 2] = torch.nan
    changed["yt"] = 1 - data["yt"]
    original, changed = safe_batch(data), safe_batch(changed)
    # Query zero may not read any query label; its own prediction uses
    # only its revealed data and the original labeled context.
    a = model.ltm.select_action(original, autoreg=True)[:, 0]
    b = model.ltm.select_action(changed, autoreg=True)[:, 0]
    torch.testing.assert_close(a, b)
    mask = torch.tensor([[[1.0, 0.0, 0.0], [0.0, 0.0, 0.0]]])
    first = prefix_logits(
        predictor, original, mask, task=0, query=0, n_classes=2
    )
    second = prefix_logits(
        predictor, changed, mask, task=0, query=0, n_classes=2
    )
    torch.testing.assert_close(first, second)
    # A hidden but acquirable value is excluded before acquisition too.
    changed["xt"][0, 0, 1] = 1e6
    torch.testing.assert_close(
        first,
        prefix_logits(predictor, changed, mask, task=0, query=0, n_classes=2),
    )
    # Query one is allowed to use query zero's label.
    second_query = prefix_logits(
        predictor, original, mask, task=0, query=1, n_classes=2
    )
    changed["xt"] = original["xt"].clone()
    assert not torch.allclose(
        second_query,
        prefix_logits(predictor, changed, mask, task=0, query=1, n_classes=2),
    )


def test_trajectory_counts_only_valid_states_and_handles_zero(
    predictor: FrozenTabICLPredictor,
) -> None:
    model = small_model()
    data = batch()
    data["rt"] = torch.tensor([[[0.0, 0.0, 0.0], [0.0, 1.0, 0.0]]])
    result = trajectory_objective(model, predictor, data, temperature=1.0)
    assert result.valid_states == 1
    assert torch.equal(result.final_mask, data["rt"])
    expected = prefix_logits(
        predictor, safe_batch(data), data["rt"], task=0, query=1, n_classes=2
    )
    torch.testing.assert_close(
        result.loss,
        torch.nn.functional.cross_entropy(expected[None], torch.tensor([0])),
    )
    data["rt"].zero_()
    result = trajectory_objective(model, predictor, data, temperature=1.0)
    assert result.valid_states == 0
    assert result.loss == 0
    assert torch.isfinite(result.loss)


def test_random_trajectory_does_not_retain_policy_trial(
    predictor: FrozenTabICLPredictor, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = small_model()
    data = batch()
    observed: list[torch.Tensor] = []

    def policy(state: dict[str, torch.Tensor], autoreg: bool) -> torch.Tensor:
        assert autoreg
        observed.append(state["maskt"].clone())
        # The trial chooses feature two, while random scores choose zero.
        return torch.tensor([0.0, 1000.0, 2000.0]).expand_as(state["xt"])

    monkeypatch.setattr(model.ltm, "select_action", policy)
    monkeypatch.setattr(
        torch,
        "rand_like",
        lambda x: torch.tensor([0.9, 0.5, 0.1]).expand_as(x),
    )
    result = trajectory_objective(model, predictor, data, temperature=1.0)
    assert result.valid_states == 6
    assert torch.equal(
        observed[1], torch.tensor([[[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]])
    )


def test_loss_is_mean_over_all_valid_query_states(
    predictor: FrozenTabICLPredictor,
) -> None:
    model = small_model()
    data = batch()
    data["rt"] = torch.tensor([[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]])
    result = trajectory_objective(model, predictor, data, temperature=1.0)
    expected = torch.stack(
        [
            torch.nn.functional.cross_entropy(
                prefix_logits(
                    predictor,
                    safe_batch(data),
                    data["rt"],
                    task=0,
                    query=q,
                    n_classes=2,
                )[None],
                data["yt"][0, q].long(),
            )
            for q in range(2)
        ]
    ).mean()
    assert result.valid_states == 2
    torch.testing.assert_close(result.loss, expected)


@pytest.mark.parametrize("query", [0, 1])
def test_each_query_excludes_its_own_label(
    predictor: FrozenTabICLPredictor,
    query: int,
) -> None:
    model = small_model().eval()
    original = batch()
    changed = {k: v.clone() for k, v in original.items()}
    changed["yt"][:, query:] = 1 - original["yt"][:, query:]
    torch.testing.assert_close(
        model.ltm.select_action(original, autoreg=True)[:, query],
        model.ltm.select_action(changed, autoreg=True)[:, query],
    )
    torch.testing.assert_close(
        prefix_logits(
            predictor,
            original,
            original["maskt"],
            task=0,
            query=query,
            n_classes=2,
        ),
        prefix_logits(
            predictor,
            changed,
            changed["maskt"],
            task=0,
            query=query,
            n_classes=2,
        ),
    )


def test_bundle_preserves_actions_predictions_and_ignores_labels(
    tmp_path: Path, predictor: FrozenTabICLPredictor
) -> None:
    method = L2MTabICLBackboneAFAMethod(
        small_model(),
        predictor,
        torch.randn(8, 3),
        torch.eye(2).repeat(4, 1),
        unmasker=UnmaskerConfig("DirectUnmasker", {}),
    )
    x = torch.tensor(
        [[1.0, torch.nan, 3.0], [torch.nan, torch.nan, torch.nan]]
    )
    mask = torch.tensor([[True, False, True], [False, False, False]])
    logits, actions = method.predict(x, mask), method.act(x, mask)
    assert actions[0] == 2
    assert (
        method.act(torch.zeros(1, 3), torch.ones(1, 3, dtype=torch.bool))[0]
        == 0
    )
    torch.testing.assert_close(
        logits, method.predict(x, mask, label=torch.eye(2))
    )
    torch.testing.assert_close(logits[:1], method.predict(x[:1], mask[:1]))
    path = tmp_path / "backbone.bundle"
    save_bundle(method, path, {}, provenance=placeholder_provenance())
    restored = load_bundle(path, device=torch.device("cpu")).obj
    assert isinstance(restored, L2MTabICLBackboneAFAMethod)
    torch.testing.assert_close(restored.predict(x, mask), logits)
    assert torch.equal(restored.act(x, mask), actions)
