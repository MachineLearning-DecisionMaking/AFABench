"""Integrated contracts for the experimental shared TabICL policy branch."""

from copy import deepcopy
from pathlib import Path

import pytest
import torch
from tabicl import TabICLClassifier
from tabicl._model.tabicl import TabICL as InstalledTabICL
from tabicl._sklearn.preprocessing import (
    EnsembleGenerator,
    TransformToNumerical,
)

from afabench.components.methods.discriminative.icl_policy.model import (
    ICLPolicy,
)
from afabench.components.methods.discriminative.icl_policy.preprocessing import (
    OfficialNumericPreprocessor,
)
from afabench.components.methods.discriminative.icl_policy.train import (
    AcquisitionBatch,
    afa_training_step,
    build_masked_table,
    make_optimizer,
    select_feature,
)
from afabench.components.methods.discriminative.icl_policy.upstream.tabicl import (
    TabICL,
)


def _tiny_tabicl() -> TabICL:
    # Real locally vendored layers, reduced width/depth; no download needed.
    return TabICL(
        max_classes=3,
        embed_dim=8,
        col_num_blocks=1,
        col_nhead=2,
        col_num_inds=4,
        row_num_blocks=1,
        row_nhead=2,
        row_num_cls=2,
        icl_num_blocks=1,
        icl_nhead=2,
        dropout=0.0,
        zero_init=False,
    )


def test_classifier_matches_original_and_query_labels_are_not_required() -> (
    None
):
    model = ICLPolicy(
        _tiny_tabicl(),
        n_features=4,
        n_estimators=1,
        softmax_temperature=1.0,
        training_mode="frozen",
    )
    features = torch.randn(1, 5, 4)
    labels = torch.tensor([[0, 1, 2]])
    with torch.no_grad():
        original = InstalledTabICL(**_tiny_config())
        original.load_state_dict(model.tabicl.state_dict(), strict=True)
        encoder = TransformToNumerical()
        context = encoder.fit_transform(features[0, :3].numpy())
        views = EnsembleGenerator(
            classification=True,
            n_estimators=1,
            norm_methods=["none"],
            feat_shuffle_method="none",
            class_shuffle_method="none",
            random_state=17,
        )
        views.fit(context, labels[0].numpy())
        prepared = torch.from_numpy(
            views.transform(
                encoder.transform(features[0, 3:].numpy()), mode="both"
            )["none"][0]
        )
        expected = original(prepared, labels, embed_with_test=False)
        model.eval()
        result = model(
            features,
            labels,
            n_classes=3,
        )
    torch.testing.assert_close(result.class_logits, expected)
    assert result.class_logits.shape == (1, 2, 3)
    assert result.query_representations[0].shape == (1, 2, 16)
    assert result.policy_scores.shape == (1, 2, 4)


def test_policy_update_preserves_frozen_tabicl_and_prepared_input_gradients() -> (
    None
):
    model = ICLPolicy(
        _tiny_tabicl(),
        n_features=4,
        n_estimators=1,
        softmax_temperature=1.0,
        training_mode="frozen",
    )
    before = {k: v.clone() for k, v in model.tabicl.state_dict().items()}
    policy_before = [p.detach().clone() for p in model.policy.parameters()]
    optimizer = torch.optim.SGD(model.policy.parameters(), lr=0.1)
    features = torch.randn(1, 5, 4)
    prepared = (
        OfficialNumericPreprocessor(features[0, :3])
        .transform(features[0])
        .unsqueeze(0)
        .requires_grad_(True)
    )
    states = model.encode_prepared(
        prepared, torch.tensor([[0, 1, 2]]), n_classes=3
    )
    class_logits = model.tabicl.icl_predictor.decoder(states)
    policy_scores = model.policy(states)
    # Connectivity check only: this is NOT an acquisition objective.
    loss = policy_scores.square().mean() + class_logits.square().mean()
    loss.backward()
    assert prepared.grad is not None
    assert torch.isfinite(prepared.grad).all()
    assert all(p.grad is None for p in model.tabicl.parameters())
    assert all(p.grad is not None for p in model.policy.parameters())
    optimizer.step()
    assert any(
        not torch.equal(old, new)
        for old, new in zip(
            policy_before, model.policy.parameters(), strict=True
        )
    )
    for key, value in model.tabicl.state_dict().items():
        torch.testing.assert_close(value, before[key], rtol=0, atol=0)


def test_loads_local_checkpoint_and_rejects_invalid_task(
    tmp_path: Path,
) -> None:
    original = InstalledTabICL(**_tiny_config())
    config = _tiny_config()
    path = tmp_path / "tabicl.ckpt"
    torch.save({"config": config, "state_dict": original.state_dict()}, path)
    model = ICLPolicy.from_checkpoint(
        path,
        n_features=4,
        n_estimators=1,
        softmax_temperature=1.0,
        training_mode="frozen",
    )
    assert type(model.tabicl) is TabICL
    assert not any(p.requires_grad for p in model.tabicl.parameters())
    assert all(p.requires_grad for p in model.policy.parameters())
    for key, value in model.tabicl.state_dict().items():
        torch.testing.assert_close(value, original.state_dict()[key])
    with pytest.raises(ValueError, match="n_classes=4"):
        model(
            torch.randn(1, 5, 4),
            torch.tensor([[0, 1, 2]]),
            n_classes=4,
        )


def _tiny_config() -> dict[str, int | float]:
    return {
        "max_classes": 3,
        "embed_dim": 8,
        "col_num_blocks": 1,
        "col_nhead": 2,
        "col_num_inds": 4,
        "row_num_blocks": 1,
        "row_nhead": 2,
        "row_num_cls": 2,
        "icl_num_blocks": 1,
        "icl_nhead": 2,
        "dropout": 0.0,
        "zero_init": False,
    }


def _acquisition_batch() -> AcquisitionBatch:

    return AcquisitionBatch(
        context_features=torch.tensor(
            [
                [
                    [0.1, 1.0, 2.0, 3.0],
                    [1.2, 2.0, 1.0, 0.0],
                    [2.1, 0.0, 3.0, 1.0],
                ]
            ]
        ),
        context_labels=torch.tensor([[0, 1, 2]]),
        query_features=torch.tensor(
            [[[4.0, 2.0, 0.0, 1.0], [1.0, 3.0, 2.0, 4.0]]]
        ),
        query_labels=torch.tensor([[1, 0]]),
        context_mask=torch.ones(1, 3, 4, dtype=torch.bool),
        query_available=torch.tensor(
            [[[True, True, False, False], [False, False, False, False]]]
        ),
    )


def test_relaxed_reveal_updates_policy_but_not_pretrained_components() -> None:

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(11)
        backbone = _tiny_tabicl()
        model = ICLPolicy(
            backbone,
            n_features=4,
            n_estimators=1,
            softmax_temperature=1.0,
            training_mode="frozen",
        )
        batch = _acquisition_batch()
        frozen = {k: v.clone() for k, v in model.tabicl.state_dict().items()}
        previous = [p.detach().clone() for p in model.policy.parameters()]
        optimizer = torch.optim.Adam(model.policy.parameters(), lr=1e-3)
        result = afa_training_step(
            model, batch, optimizer, n_classes=3, max_steps=4, temperature=1.0
        )
    assert (
        result.scored_states == 2
    )  # Two valid prefixes, exhausted query excluded.
    assert result.optimizer_steps == 1
    assert torch.isfinite(torch.tensor(result.loss))
    assert any(
        not torch.equal(a, b)
        for a, b in zip(previous, model.policy.parameters(), strict=True)
    )
    assert all(p.grad is None for p in model.tabicl.parameters())
    for key, value in model.tabicl.state_dict().items():
        torch.testing.assert_close(value, frozen[key], rtol=0, atol=0)


def test_selection_excludes_invalid_and_handles_exhaustion_with_gradients() -> (
    None
):

    logits = torch.tensor(
        [[[1.0, 2.0, 100.0], [5.0, 6.0, 7.0]]], requires_grad=True
    )
    valid = torch.tensor([[[True, True, False], [False, False, False]]])
    selected = select_feature(logits, valid, 1.0)
    assert selected[0, 0].sum() == 1
    assert selected[0, 0, 2] == 0
    assert selected[0, 1].sum() == 0
    (selected * torch.tensor([1.0, 3.0, 5.0])).sum().backward()
    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()
    assert logits.grad[0, 0, 2] == 0
    assert logits.grad[0, 1].count_nonzero() == 0


def test_exhausted_batch_skips_update_and_scheduler() -> None:

    batch = _acquisition_batch()
    batch.query_available.zero_()
    model = ICLPolicy(
        _tiny_tabicl(),
        n_features=4,
        n_estimators=1,
        softmax_temperature=1.0,
        training_mode="frozen",
    )
    optimizer = torch.optim.Adam(model.policy.parameters())
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1)
    epoch = scheduler.last_epoch
    result = afa_training_step(
        model, batch, optimizer, n_classes=3, max_steps=4, scheduler=scheduler
    )
    assert result.loss == 0
    assert result.scored_states == 0
    assert result.optimizer_steps == 0
    assert scheduler.last_epoch == epoch
    assert not optimizer.state


def test_masked_inputs_hide_values_and_masks_only_restrict_selections() -> (
    None
):

    batch = _acquisition_batch()
    empty = torch.zeros_like(batch.query_features)
    original = build_masked_table(batch, empty)
    batch.query_features.fill_(12345.0)
    torch.testing.assert_close(
        build_masked_table(batch, empty), original, equal_nan=True
    )
    batch.query_features[~batch.query_available] = float("nan")
    assert torch.isnan(build_masked_table(batch, empty)[:, 3:]).all()
    model = ICLPolicy(
        _tiny_tabicl(),
        n_features=4,
        n_estimators=1,
        softmax_temperature=1.0,
        training_mode="frozen",
    )
    representation = torch.ones(1, 2, 16)
    scores = model.policy(representation)
    valid = torch.zeros(1, 2, 4, dtype=torch.bool)
    valid[..., 2] = True
    chosen = select_feature(scores, valid, 1.0)
    assert (chosen[..., 2] == 1).all()
    torch.testing.assert_close(model.policy(representation), scores)


def test_joint_update_changes_both_heads_and_all_backbone_stages() -> None:
    model = ICLPolicy(
        _tiny_tabicl(), n_features=4, n_estimators=1, softmax_temperature=1.0
    )
    optimizer = make_optimizer(model, policy_lr=1e-4, backbone_lr=1e-5)
    assert [g["lr"] for g in optimizer.param_groups] == [1e-4, 1e-5]
    before = {k: v.detach().clone() for k, v in model.state_dict().items()}
    result = afa_training_step(
        model,
        _acquisition_batch(),
        optimizer,
        n_classes=3,
        max_steps=2,
        temperature=1.0,
    )
    assert result.optimizer_steps == 1
    assert all(p.requires_grad for p in model.policy.parameters())
    for prefix in (
        "policy.",
        "tabicl.col_embedder.",
        "tabicl.row_interactor.",
        "tabicl.icl_predictor.tf_icl.",
        "tabicl.icl_predictor.decoder.",
    ):
        assert any(
            not torch.equal(before[k], v)
            for k, v in model.state_dict().items()
            if k.startswith(prefix)
        ), prefix


@pytest.mark.parametrize("n_estimators", [1, 8])
def test_streamed_backward_matches_summed_loss_update(
    monkeypatch: pytest.MonkeyPatch, n_estimators: int
) -> None:
    model = ICLPolicy(
        _tiny_tabicl(),
        n_features=4,
        n_estimators=n_estimators,
        softmax_temperature=1.0,
    )
    reference = deepcopy(model)
    optimizer = make_optimizer(model)
    reference_optimizer = make_optimizer(reference)
    batch = _acquisition_batch()
    torch.manual_seed(71)
    actual = afa_training_step(
        model,
        batch,
        optimizer,
        n_classes=3,
        max_steps=4,
    )
    pending: list[torch.Tensor] = []

    def collect_loss(loss: torch.Tensor) -> None:
        pending.append(loss)

    def sequential_views(
        features: list[torch.Tensor],
        labels: list[torch.Tensor],
        *,
        n_classes: int,
    ) -> list[torch.Tensor]:
        return [
            reference.encode_prepared(
                x.unsqueeze(0), y.unsqueeze(0), n_classes=n_classes
            )
            for x, y in zip(features, labels, strict=True)
        ]

    # Retain the same state losses and differentiate their sum once,
    # reproducing the original high-memory update as the reference.
    with monkeypatch.context() as patch:
        patch.setattr(torch.Tensor, "backward", collect_loss)
        patch.setattr(reference_optimizer, "step", lambda: None)
        patch.setattr(reference, "encode_grouped", sequential_views)
        torch.manual_seed(71)
        expected = afa_training_step(
            reference,
            batch,
            reference_optimizer,
            n_classes=3,
            max_steps=4,
        )
    assert len(pending) == 2
    torch.stack(pending).sum().backward()
    reference_optimizer.step()
    assert actual.loss == pytest.approx(expected.loss, rel=1e-5)
    assert actual.scored_states == expected.scored_states
    assert actual.optimizer_steps == expected.optimizer_steps == 1
    for a, b in zip(model.parameters(), reference.parameters(), strict=True):
        torch.testing.assert_close(a, b, rtol=2e-4, atol=2e-6)
        if a.grad is not None:
            torch.testing.assert_close(a.grad, b.grad, rtol=2e-4, atol=2e-6)


def test_joint_step_rejects_an_optimizer_missing_pretrained_parameters() -> (
    None
):
    model = ICLPolicy(
        _tiny_tabicl(), n_features=4, n_estimators=1, softmax_temperature=1.0
    )
    optimizer = torch.optim.Adam(model.policy.parameters())
    with pytest.raises(ValueError, match="every trainable parameter"):
        afa_training_step(
            model, _acquisition_batch(), optimizer, n_classes=3, max_steps=1
        )


def test_both_heads_receive_the_same_tensor_without_mask_concatenation() -> (
    None
):
    model = ICLPolicy(
        _tiny_tabicl(), n_features=4, n_estimators=1, softmax_temperature=1.0
    )
    captured: list[torch.Tensor] = []

    def capture(
        _module: torch.nn.Module, inputs: tuple[torch.Tensor, ...]
    ) -> None:
        assert len(inputs) == 1
        captured.append(inputs[0])

    decoder_hook = (
        model.tabicl.icl_predictor.decoder.register_forward_pre_hook(capture)
    )
    policy_hook = model.policy.register_forward_pre_hook(capture)
    try:
        model(torch.randn(1, 5, 4), torch.tensor([[0, 1, 2]]), n_classes=3)
    finally:
        decoder_hook.remove()
        policy_hook.remove()
    assert len(captured) == 2
    assert captured[0] is captured[1]
    assert captured[0].shape == (1, 2, 16)


def test_joint_mode_preserves_upstream_fixed_parameter_flags() -> None:
    backbone = _tiny_tabicl()
    flags = {name: p.requires_grad for name, p in backbone.named_parameters()}
    model = ICLPolicy(
        backbone, n_features=4, n_estimators=1, softmax_temperature=1.0
    )
    assert {
        name: p.requires_grad for name, p in model.tabicl.named_parameters()
    } == flags
    assert any(not flag for flag in flags.values())


@pytest.mark.parametrize("members", [1, 8])
def test_numeric_missing_predictions_match_official_classifier(
    tmp_path: Path,
    members: int,
) -> None:
    checkpoint = tmp_path / "tiny.ckpt"
    original = _tiny_tabicl()
    torch.save(
        {"config": _tiny_config(), "state_dict": original.state_dict()},
        checkpoint,
    )
    model = ICLPolicy.from_checkpoint(
        checkpoint,
        n_features=4,
        n_estimators=members,
        softmax_temperature=1.0 if members == 1 else 0.9,
        training_mode="frozen",
    )
    # Includes a completely missing context column and a constant column.
    x = torch.tensor(
        [
            [1.0, float("nan"), 2.0, 0.0],
            [2.0, float("nan"), 2.0, 1.0],
            [3.0, float("nan"), 2.0, 2.0],
        ]
    )
    q = torch.tensor(
        [
            [float("nan"), 4.0, 2.0, 3.0],
            [1000.0, float("nan"), 2.0, float("nan")],
        ]
    )
    y = torch.tensor([0, 1, 2])
    official = TabICLClassifier(
        n_estimators=members,
        norm_methods=["none"] if members == 1 else None,
        feat_shuffle_method="none" if members == 1 else "latin",
        class_shuffle_method="none" if members == 1 else "shift",
        model_path=checkpoint,
        allow_auto_download=False,
        device="cpu",
        use_amp=False,
        use_fa3=False,
        offload_mode=False,
        softmax_temperature=1.0 if members == 1 else 0.9,
        random_state=17,
    )
    official.fit(x.numpy(), y.numpy())
    expected = torch.from_numpy(official.predict_proba(q.numpy()))
    with torch.no_grad():
        logits = model.classify(
            torch.cat((x, q)).unsqueeze(0), y.unsqueeze(0), n_classes=3
        )
    torch.testing.assert_close(
        logits.softmax(-1)[0], expected, rtol=1e-5, atol=1e-6
    )


@pytest.mark.parametrize("constant_feature", [False, True])
@pytest.mark.parametrize("members", [1, 8])
def test_relaxed_reveal_matches_raw_hard_reveal_and_preserves_gradient(
    constant_feature: bool,
    members: int,
) -> None:
    model = ICLPolicy(
        _tiny_tabicl(),
        n_features=4,
        n_estimators=members,
        softmax_temperature=1.0 if members == 1 else 0.9,
        training_mode="frozen",
    )
    batch = _acquisition_batch()
    if constant_feature:
        batch.context_features[:, :, 1] = 1.0
        batch.query_features[:, :, 1] = 1.0
    masked = build_masked_table(batch, torch.zeros_like(batch.query_features))
    scores = torch.tensor(
        [[[1.0, 2.0, -10.0, -10.0], [0.0, 0.0, 0.0, 0.0]]], requires_grad=True
    )
    selection = select_feature(scores, batch.query_available, 1.0)
    candidate = torch.where(
        batch.query_available, batch.query_features, torch.nan
    )
    result = model.classify_reveal(
        masked, batch.context_labels, candidate, selection, n_classes=3
    )
    actual_reveal = build_masked_table(batch, selection.detach())
    with torch.no_grad():
        expected = model.classify(
            actual_reveal, batch.context_labels, n_classes=3
        )
    torch.testing.assert_close(result, expected, rtol=1e-5, atol=1e-6)
    result[0, 0, 0].backward()
    assert scores.grad is not None
    assert torch.isfinite(scores.grad).all()
    assert scores.grad[0, 0, :2].abs().sum() > 0


def test_ensemble_batches_allow_different_view_counts() -> None:
    backbone = _tiny_tabicl()
    model = ICLPolicy(backbone, n_features=4, n_estimators=8)
    features = torch.randn(2, 5, 4)
    features[0, :3] = 1.0
    labels = torch.tensor([[0, 1, 0], [0, 1, 0]])
    output = model(features, labels, n_classes=2)
    assert output.class_logits.shape == (2, 2, 2)
    assert output.policy_scores.shape == (2, 2, 4)
    assert (
        output.query_representations[0].shape[0]
        < output.query_representations[1].shape[0]
    )


def test_ensemble_training_updates_policy_and_backbone() -> None:
    model = ICLPolicy(_tiny_tabicl(), n_features=4, n_estimators=8)
    optimizer = make_optimizer(model)
    before = {k: v.detach().clone() for k, v in model.state_dict().items()}
    result = afa_training_step(
        model,
        _acquisition_batch(),
        optimizer,
        n_classes=3,
        max_steps=1,
        temperature=1.0,
    )
    assert result.optimizer_steps == 1
    for prefix in ("policy.", "tabicl."):
        assert any(
            not torch.equal(before[k], v)
            for k, v in model.state_dict().items()
            if k.startswith(prefix)
        )


def test_policy_view_scores_are_mapped_back_before_averaging() -> None:
    model = ICLPolicy(_tiny_tabicl(), n_features=4, n_estimators=8)
    # A diagnostic head that always favors the first VIEW position.
    layer = torch.nn.Linear(16, 4)
    with torch.no_grad():
        layer.weight.zero_()
        layer.bias.copy_(torch.tensor([1.0, 0.0, 0.0, 0.0]))
    model.policy.network = torch.nn.Sequential(layer)
    features = torch.randn(1, 5, 4)
    labels = torch.tensor([[0, 1, 2]])
    encoder = TransformToNumerical()
    context = encoder.fit_transform(features[0, :3].numpy())
    reference = EnsembleGenerator(
        classification=True, n_estimators=8, random_state=17
    )
    reference.fit(context, labels[0].numpy())
    first_positions = [
        int(order[0])
        for orders in reference.feature_shuffles_.values()
        for order in orders
    ]
    expected = torch.bincount(
        torch.tensor(first_positions), minlength=4
    ).float() / len(first_positions)
    output = model(features, labels, n_classes=3)
    torch.testing.assert_close(output.policy_scores[0], expected.expand(2, 4))
    assert not torch.equal(expected, torch.tensor([1.0, 0.0, 0.0, 0.0]))
