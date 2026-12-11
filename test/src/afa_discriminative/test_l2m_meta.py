"""The `l2m_meta` variant: padding adapter, class masking and its steps."""

from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from afabench.components.initializers.config import InitializerConfig
from afabench.components.methods.discriminative.l2m.class_masking import (
    ABSENT_CLASS_LOGIT,
    mask_absent_class_logits,
)
from afabench.components.methods.discriminative.l2m.config import (
    L2MArchitectureConfig,
    TabICLPriorType,
)
from afabench.components.methods.discriminative.l2m.meta_afa_method import (
    L2MMetaAFAMethod,
    check_dataset_fits,
    draw_placements,
)
from afabench.components.methods.discriminative.l2m.meta_config import (
    L2MMetaPretrainingConfig,
    L2MMetaStageConfig,
    L2MMetaTrainingConfig,
    LRSchedule,
    Placement,
)
from afabench.components.methods.discriminative.l2m.meta_diagnostics import (
    acquisition_headroom,
    slot_labels,
    weighted_summary,
)
from afabench.components.methods.discriminative.l2m.meta_pretrain import (
    pretrain_l2m_meta,
)
from afabench.components.methods.discriminative.l2m.meta_steps import (
    MicroStep,
    predictor_training_step,
)
from afabench.components.methods.discriminative.l2m.meta_train import (
    train_l2m_meta,
)
from afabench.components.methods.discriminative.l2m.models import (
    L2MModel,
    label_dim,
)
from afabench.components.methods.discriminative.l2m.resource_monitor import (
    ResourceMonitor,
)
from afabench.components.methods.discriminative.l2m.tabicl_task_sampler import (
    TabICLTaskSampler,
)
from afabench.components.methods.discriminative.l2m.upstream.utils import (
    ConcreteSelector,
)
from afabench.components.methods.discriminative.l2m.upstream_fit import (
    UpstreamAccelerator,
)
from afabench.components.unmaskers.config import UnmaskerConfig
from afabench.core.bundle_system.bundle import load_bundle, save_bundle
from afabench.datasets import CubeDataset
from afabench.fit.inputs import load_inputs
from afabench.testing.provenance import placeholder_provenance

# Model slots, smaller than the real 45 and 8 to keep the tests fast.
WIDTH = 12
CLASS_SLOTS = 4
CPU = torch.device("cpu")
DIRECT = UnmaskerConfig("DirectUnmasker", {})


@pytest.fixture(autouse=True)
def _single_thread() -> Iterator[None]:
    n_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(n_threads)


def _model(width: int = WIDTH, n_class_slots: int = CLASS_SLOTS) -> L2MModel:
    torch.manual_seed(3)
    return L2MModel.build(
        width,
        n_class_slots,
        model_dim=8,
        embedding_depth=1,
        prediction_depth=1,
        n_layers=1,
        n_heads=2,
        feedforward_dim=16,
        dropout=0.0,
        mask_absent_classes=True,
    )


def _method(
    *,
    n_features: int = 3,
    n_classes: int = 2,
    placement: Placement = Placement.fixed,
    n_placements: int = 1,
) -> L2MMetaAFAMethod:
    model = _model()
    generator = torch.Generator().manual_seed(0)
    feature_slots, class_slots = draw_placements(
        model,
        n_features=n_features,
        n_classes=n_classes,
        placement=placement,
        n_placements=n_placements,
        seed=5,
    )
    return L2MMetaAFAMethod(
        model,
        torch.randn(6, n_features, generator=generator),
        torch.eye(n_classes)[torch.arange(6) % n_classes],
        feature_slots=feature_slots,
        class_slots=class_slots,
        unmasker=DIRECT,
    )


def _queries(n_features: int = 3) -> tuple[torch.Tensor, torch.Tensor]:
    features = torch.randn(4, n_features, generator=torch.Generator())
    mask = torch.zeros(4, n_features, dtype=torch.bool)
    mask[0, 1] = True
    return features * mask, mask


@pytest.mark.parametrize(
    ("placement", "n_placements"),
    [(Placement.fixed, 1), (Placement.average, 3)],
)
def test_padding_puts_every_feature_and_class_into_its_slot(
    placement: Placement, n_placements: int
) -> None:
    method = _method(placement=placement, n_placements=n_placements)
    features, mask = _queries()

    batch = method.padded_batch(features, mask)

    assert batch["xt"].shape == (n_placements, 4, WIDTH)
    for p in range(n_placements):
        slots = method.feature_slots[p]
        padding = torch.ones(WIDTH, dtype=torch.bool)
        padding[slots] = False
        # The dataset's feature i is in slot feature_slots[p, i].
        assert torch.equal(batch["maskt"][p][:, slots], mask.float())
        assert torch.all(batch["rt"][p][:, slots] == 1)
        assert torch.all(batch["rc"][p][:, slots] == 1)
        # Padded slots are not recorded, not acquirable, and hold 0.
        for key in ("rt", "rc", "maskt", "xt", "xc"):
            assert torch.all(batch[key][p][:, padding] == 0), key
        # Class c of the context set is in slot class_slots[p, c].
        labels = method.context_labels.argmax(dim=-1)
        assert torch.equal(
            batch["yc"][p].argmax(dim=-1), method.class_slots[p][labels]
        )


def _prefer_slots(model: L2MModel, slot_logits: torch.Tensor) -> None:
    """Make the policy's logits `slot_logits` for every input."""
    last = model.ltm.selector[-1]
    with torch.no_grad():
        last.weight.zero_()
        last.bias.copy_(slot_logits)


@pytest.mark.parametrize(
    ("placement", "n_placements"),
    [(Placement.fixed, 1), (Placement.average, 3)],
)
def test_actions_map_slots_back_and_never_choose_padding(
    placement: Placement, n_placements: int
) -> None:
    method = _method(placement=placement, n_placements=n_placements)
    features, mask = _queries()
    # Padded slots score highest; of the dataset's slots, the one of
    # feature 2 in every placement.
    slot_logits = torch.full((WIDTH,), 100.0)
    slot_logits[method.feature_slots.flatten()] = 0.0
    slot_logits[method.feature_slots[:, 2]] = 1.0
    _prefer_slots(method.model, slot_logits)

    actions = method.act(features, mask)

    assert torch.equal(actions, torch.full((4, 1), 3))
    # With feature 2 already acquired the policy falls back to the other
    # dataset features, never to padding.
    mask[:, 2] = True
    actions = method.act(features * mask, mask)
    assert set(actions.flatten().tolist()) <= {1, 2}


def test_predictions_cover_the_dataset_classes_only() -> None:
    method = _method(n_classes=3, placement=Placement.average, n_placements=2)
    features, mask = _queries()

    probabilities = method.predict(features, mask).softmax(dim=-1)

    assert probabilities.shape == (4, 3)
    assert torch.allclose(probabilities.sum(dim=-1), torch.ones(4))


def test_the_method_survives_its_bundle(tmp_path: Path) -> None:
    method = _method(placement=Placement.average, n_placements=2)
    features, mask = _queries()
    save_bundle(
        method,
        tmp_path / "method.bundle",
        metadata={},
        provenance=placeholder_provenance(),
    )

    restored = load_bundle(tmp_path / "method.bundle", device=CPU).obj

    assert isinstance(restored, L2MMetaAFAMethod)
    assert torch.equal(restored.feature_slots, method.feature_slots)
    assert torch.equal(
        restored.predict(features, mask), method.predict(features, mask)
    )


@pytest.mark.parametrize(
    ("n_features", "n_classes"),
    [(WIDTH + 1, 2), (3, CLASS_SLOTS + 1)],
)
def test_datasets_wider_than_the_model_are_rejected(
    n_features: int, n_classes: int
) -> None:
    with pytest.raises(ValueError, match="slots"):
        check_dataset_fits(
            _model(), n_features=n_features, n_classes=n_classes
        )


def test_absent_classes_are_masked_but_never_the_true_one() -> None:
    logits = torch.zeros(1, 2, 3)
    context_labels = torch.tensor([[[1.0, 0, 0], [1.0, 0, 0]]])
    query_labels = torch.tensor([[[0.0, 1, 0], [1.0, 0, 0]]])

    by_context = mask_absent_class_logits(logits, context_labels)
    keeping_truth = mask_absent_class_logits(
        logits, context_labels, query_labels
    )

    assert torch.all(by_context[..., 1:] == ABSENT_CLASS_LOGIT)
    assert torch.all(by_context[..., 0] == 0)
    # Query 0's true class 1 is absent from the context but kept.
    assert keeping_truth[0, 0].tolist() == [0.0, 0.0, ABSENT_CLASS_LOGIT]
    assert keeping_truth[0, 1].tolist() == [0.0] + [ABSENT_CLASS_LOGIT] * 2


def test_masked_model_gives_absent_classes_no_probability() -> None:
    model = _model()
    batch = _method(n_classes=2).padded_batch(*_queries())

    probabilities = model(batch).softmax(dim=-1)
    losses = model.ltm(
        {**batch, "yt": torch.eye(CLASS_SLOTS)[[3, 0, 0, 0]].unsqueeze(0)},
        reduce_ll=False,
    )["loss"]

    assert torch.all(probabilities[..., 2:] < 1e-6)
    # Query 0's true class (slot 3) is absent from the context: finite.
    assert torch.isfinite(losses).all()


def _sampler(*, scatter: bool) -> TabICLTaskSampler:
    return TabICLTaskSampler(
        n_features=WIDTH,
        n_classes=CLASS_SLOTS,
        label_dim=label_dim(CLASS_SLOTS),
        prior_type=TabICLPriorType.prior_bag,
        fixed_n_features=False,
        fixed_n_classes=False,
        scatter_features=scatter,
        scatter_classes=scatter,
    )


@pytest.mark.parametrize("scatter", [False, True])
def test_variable_tasks_are_padded_to_the_model_slots(scatter: bool) -> None:
    sampler = _sampler(scatter=scatter)

    batch = sampler.sample(
        batch_size=6, num_ctx=20, max_num_points=60, seed=1, num_observed=WIDTH
    )

    assert batch["x"].shape == (6, 60, WIDTH)
    assert batch["y"].shape == (6, 60, CLASS_SLOTS)
    recorded = batch["r"]
    # A column is real for every row of a task or for none.
    assert torch.equal(recorded, recorded[:, :1].expand_as(recorded))
    assert torch.all(batch["x"][recorded == 0] == 0)
    assert torch.all(recorded.sum(dim=-1) >= 1)
    if not scatter:
        # Real features fill the first columns.
        n_real = recorded[:, 0].sum(dim=-1).long()
        for task, n in enumerate(n_real.tolist()):
            assert torch.all(recorded[task, :, :n] == 1)
    assert torch.equal(batch["y"].sum(dim=-1), torch.ones(6, 60))
    # Seeded tasks are reproducible.
    again = sampler.sample(
        batch_size=6, num_ctx=20, max_num_points=60, seed=1, num_observed=WIDTH
    )
    assert torch.equal(again["x"], batch["x"])
    assert torch.equal(again["y"], batch["y"])


def test_scattering_varies_the_columns_between_tasks() -> None:
    batch = _sampler(scatter=True).sample(
        batch_size=8, num_ctx=20, max_num_points=60, seed=2, num_observed=WIDTH
    )

    columns = {tuple(task[0].tolist()) for task in batch["r"]}
    first_columns = {
        tuple((torch.arange(WIDTH) < int(task[0].sum())).float().tolist())
        for task in batch["r"]
    }
    assert columns != first_columns


def _gradients_of_one_step(*, backward_per_level: bool) -> list[torch.Tensor]:
    sampler = _sampler(scatter=True)
    batch = sampler.sample(
        batch_size=2, num_ctx=10, max_num_points=30, seed=4, num_observed=WIDTH
    )
    model = _model()
    # A zero learning rate keeps the parameters, so the gradients compare.
    optimizer = torch.optim.SGD(model.parameters(), lr=0.0)
    torch.manual_seed(7)
    predictor_training_step(
        model.ltm,
        sampler,
        batch,
        optimizer,
        None,
        UpstreamAccelerator(CPU, mixed_precision=False),
        ConcreteSelector(),
        n_features=WIDTH,
        micro_step=MicroStep(),
        max_grad_norm=None,
        levels_per_step=None,
        backward_per_level=backward_per_level,
    )
    return [
        parameter.grad.clone()
        for parameter in model.parameters()
        if parameter.grad is not None
    ]


def test_backward_per_level_matches_one_backward_pass() -> None:
    single = _gradients_of_one_step(backward_per_level=False)
    per_level = _gradients_of_one_step(backward_per_level=True)

    assert len(single) == len(per_level) > 0
    for first, second in zip(single, per_level, strict=True):
        assert torch.allclose(first, second, rtol=1e-5, atol=1e-7)


def _step(
    model: L2MModel,
    optimizer: torch.optim.Optimizer,
    sampler: TabICLTaskSampler,
    batch: dict[str, torch.Tensor],
    micro_step: MicroStep,
) -> None:
    predictor_training_step(
        model.ltm,
        sampler,
        batch,
        optimizer,
        None,
        UpstreamAccelerator(CPU, mixed_precision=False),
        ConcreteSelector(),
        n_features=WIDTH,
        micro_step=micro_step,
        max_grad_norm=None,
        levels_per_step=None,
        backward_per_level=False,
    )


def _flat_gradient(model: L2MModel) -> torch.Tensor:
    return torch.cat(
        [
            parameter.grad.flatten()
            for parameter in model.parameters()
            if parameter.grad is not None
        ]
    )


def test_accumulated_micro_batches_give_their_mean_gradient() -> None:
    sampler = _sampler(scatter=True)
    first_batch, second_batch = (
        sampler.sample(
            batch_size=2,
            num_ctx=10,
            max_num_points=30,
            seed=seed,
            num_observed=WIDTH,
        )
        for seed in (4, 5)
    )
    # A zero learning rate keeps the parameters between the micro-steps.
    accumulating = _model()
    optimizer = torch.optim.SGD(accumulating.parameters(), lr=0.0)
    torch.manual_seed(7)
    _step(accumulating, optimizer, sampler, first_batch, MicroStep(count=2))
    _step(
        accumulating,
        optimizer,
        sampler,
        second_batch,
        MicroStep(index=1, count=2),
    )
    # The same two batches, one optimizer step each, with the same random
    # acquisitions.
    single = []
    models = [_model(), _model()]
    torch.manual_seed(7)
    for model, batch in zip(models, (first_batch, second_batch), strict=True):
        _step(
            model,
            torch.optim.SGD(model.parameters(), lr=0.0),
            sampler,
            batch,
            MicroStep(),
        )
        single.append(_flat_gradient(model))

    assert torch.allclose(
        _flat_gradient(accumulating),
        (single[0] + single[1]) / 2,
        rtol=1e-5,
        atol=1e-7,
    )


def _save(obj: object, path: Path) -> str:
    save_bundle(obj, path, metadata={}, provenance=placeholder_provenance())
    return str(path)


def _contract(tmp_path: Path, train_dataset: CubeDataset) -> dict[str, object]:
    return {
        "train_dataset_bundle_path": _save(
            train_dataset, tmp_path / "train.bundle"
        ),
        "val_dataset_bundle_path": _save(
            CubeDataset(n_samples=32, seed=1), tmp_path / "val.bundle"
        ),
        "classifier_bundle_path": "unused.bundle",
        "save_path": str(tmp_path / "script_owned.bundle"),
        "initializer": InitializerConfig(
            "RandomInitializer", {"num_initial_features": 0}
        ),
        "unmasker": DIRECT,
        "dataset_key": "cube",
        "device": "cpu",
        "seed": 0,
    }


def _pretraining_config(
    tmp_path: Path, train_dataset: CubeDataset
) -> L2MMetaPretrainingConfig:
    return L2MMetaPretrainingConfig(
        **_contract(tmp_path, train_dataset),  # pyright: ignore[reportArgumentType]
        input_width=24,
        n_class_slots=8,
        mask_absent_classes=True,
        architecture=L2MArchitectureConfig(
            model_dim=8,
            embedding_depth=1,
            prediction_depth=1,
            n_layers=1,
            n_heads=2,
            feedforward_dim=16,
            dropout=0.0,
        ),
        prior_type=TabICLPriorType.prior_bag,
        fixed_n_features=False,
        fixed_n_classes=False,
        scatter_features=True,
        scatter_classes=True,
        task_workers=0,
        batch_size=2,
        grad_accum_steps=2,
        n_context_min=5,
        n_context_max=20,
        n_context_log_uniform=True,
        validation_n_context=10,
        n_validation_tasks=2,
        mixed_precision=False,
        max_grad_norm=1.0,
        sequence_length=40,
        n_steps=2,
        lr=1e-3,
        lr_schedule=LRSchedule.cosine,
        warmup_steps=1,
        checkpoint_interval=1,
        levels_per_step=3,
        backward_per_level=True,
        curriculum=None,
        stage_checkpoint_dir=None,
        policy_sequence_length=40,
        policy_n_steps=2,
        policy_lr=1e-3,
        backbone_lr=1e-4,
        policy_lr_schedule=LRSchedule.constant,
        policy_warmup_steps=0,
        temperature=0.1,
        policy_checkpoint_interval=1,
        policy_select_autoreg=False,
        policy_freeze_classifier=False,
    )


def test_pretraining_does_not_depend_on_the_dataset(tmp_path: Path) -> None:
    models = []
    for name, dataset in [
        ("cube", CubeDataset(n_samples=96, seed=0)),
        ("other", CubeDataset(n_samples=40, seed=9)),
    ]:
        (tmp_path / name).mkdir()
        cfg = _pretraining_config(tmp_path / name, dataset)
        models.append(pretrain_l2m_meta(cfg, inputs=load_inputs(cfg)))

    for first, second in zip(
        models[0].state_dict().values(),
        models[1].state_dict().values(),
        strict=True,
    ):
        assert torch.equal(first, second)


def test_curriculum_stages_write_their_checkpoints(tmp_path: Path) -> None:
    cfg = replace(
        _pretraining_config(tmp_path, CubeDataset(n_samples=96, seed=0)),
        curriculum=[
            L2MMetaStageConfig(n_steps=1, sequence_length=40),
            L2MMetaStageConfig(
                n_steps=2,
                sequence_length_min=30,
                sequence_length_max=50,
                log_uniform=True,
                freeze_embedder=True,
            ),
        ],
        stage_checkpoint_dir=str(tmp_path / "stages"),
        policy_n_steps=0,
    )
    metrics: list[dict[str, float]] = []

    model = pretrain_l2m_meta(cfg, metrics.append)

    assert sorted(path.name for path in (tmp_path / "stages").iterdir()) == [
        "best_model_stage0.pt",
        "best_model_stage1.pt",
        "last_model_stage0.pt",
        "last_model_stage1.pt",
    ]
    # The frozen embedder of stage 1 kept stage 0's last weights.
    stage0 = torch.load(tmp_path / "stages" / "last_model_stage0.pt")
    for name, value in model.ltm.embedder.state_dict().items():
        assert torch.equal(value, stage0["state_dict"][f"embedder.{name}"])
    stages = [m["l2m_meta_classifier/stage"] for m in metrics]
    assert stages == [0.0, 1.0, 1.0]


def test_training_pads_the_dataset_without_fitting(tmp_path: Path) -> None:
    pretrained = _model(width=24, n_class_slots=8)
    cfg = L2MMetaTrainingConfig(
        **_contract(tmp_path, CubeDataset(n_samples=96, seed=0)),  # pyright: ignore[reportArgumentType]
        method_name="l2m_meta",
        pretrained_model_bundle_path=_save(
            pretrained, tmp_path / "pretrained.bundle"
        ),
        hard_budget=5,
        soft_budget_param=None,
        context_set_size=16,
        placement=Placement.average,
        n_placements=2,
    )

    method = train_l2m_meta(cfg, inputs=load_inputs(cfg))

    assert method.feature_slots.shape == (2, 20)
    assert method.class_slots.shape == (2, 8)
    assert method.context_features.shape == (16, 20)
    for trained, original in zip(
        method.model.parameters(), pretrained.parameters(), strict=True
    ):
        assert torch.equal(trained, original)
    actions = method.act(
        torch.zeros(3, 20), torch.zeros(3, 20, dtype=torch.bool)
    )
    assert torch.all((actions >= 1) & (actions <= 20))


def test_training_rejects_a_dataset_wider_than_the_model(
    tmp_path: Path,
) -> None:
    cfg = L2MMetaTrainingConfig(
        **_contract(tmp_path, CubeDataset(n_samples=96, seed=0)),  # pyright: ignore[reportArgumentType]
        method_name="l2m_meta",
        pretrained_model_bundle_path=_save(
            _model(width=12, n_class_slots=8), tmp_path / "pretrained.bundle"
        ),
        hard_budget=5,
        soft_budget_param=None,
        context_set_size=16,
        placement=Placement.fixed,
        n_placements=1,
    )

    with pytest.raises(ValueError, match="20 features"):
        train_l2m_meta(cfg, inputs=load_inputs(cfg))


def test_the_resource_monitor_reports_cpu_and_no_gpu_on_a_cpu_fit() -> None:
    # A long period: the test takes the samples, not the thread.
    monitor = ResourceMonitor(CPU, period=3600.0)

    with monitor:
        # Busy work, so that the process uses some CPU time.
        torch.randn(256, 256) @ torch.randn(256, 256)
        monitor.sample()
        summary = monitor.interval_summary()

    assert "gpu_util" not in summary
    assert "gpu_mem_gb" not in summary
    assert 0.0 <= summary["cpu_util"] <= 100.0 * monitor.n_cpus
    assert "no GPU" in monitor.describe()
    # The summary resets: nothing was sampled since.
    assert monitor.interval_summary() == {}


def test_pretraining_logs_resource_usage_after_its_other_fields(
    tmp_path: Path,
) -> None:
    cfg = replace(
        _pretraining_config(tmp_path, CubeDataset(n_samples=96, seed=0)),
        policy_n_steps=0,
    )
    metrics: list[dict[str, float]] = []

    pretrain_l2m_meta(cfg, metrics.append)

    for line in metrics:
        names = list(line)
        assert names[0] == "l2m_meta_classifier/step"
        assert "l2m_meta_classifier/gpu_util" not in names
        # Resource fields, where sampled, come after every training field.
        resource = [n for n in names if n.endswith(("_util", "_mem_gb"))]
        assert names[len(names) - len(resource) :] == resource


def test_headroom_puts_the_hindsight_best_at_or_below_every_choice() -> None:
    sampler = _sampler(scatter=True)
    batch = sampler.sample(
        batch_size=3, num_ctx=20, max_num_points=50, seed=3, num_observed=WIDTH
    )
    model = _model()

    rows = acquisition_headroom(
        model, batch, slot_labels(batch, model.label_dim), levels=(0, 2, 99)
    )

    # Level 99 exceeds every task's features, so it has no row.
    assert [row.level for row in rows] == [0, 2]
    for row in rows:
        assert row.n_queries > 0
        assert row.nll_oracle <= row.nll_random + 1e-6
        assert row.nll_oracle <= row.nll_policy + 1e-6
        assert row.accuracy_oracle >= row.accuracy_random
        assert 0.0 <= row.policy_rank <= 1.0
        assert row.true_class_absent == 0.0  # the prior keeps them present
    summary = weighted_summary(rows)
    assert summary["n_queries"] == sum(row.n_queries for row in rows)


def test_zero_phase_one_steps_need_a_model_to_start_from(
    tmp_path: Path,
) -> None:
    cfg = _pretraining_config(tmp_path, CubeDataset(n_samples=96, seed=0))

    with pytest.raises(ValueError, match="n_steps=0"):
        replace(cfg, n_steps=0)
    assert replace(cfg, n_steps=0, init_from="model.bundle").skips_classifier


def _state(module: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().clone() for k, v in module.state_dict().items()}


@pytest.mark.parametrize("train_encoder", [False, True])
def test_policy_only_training_starts_from_a_saved_model(
    tmp_path: Path, train_encoder: bool
) -> None:
    dataset = CubeDataset(n_samples=96, seed=0)
    base = replace(_pretraining_config(tmp_path, dataset), policy_n_steps=0)
    saved = pretrain_l2m_meta(base)
    bundle = _save(saved, tmp_path / "phase1.bundle")
    cfg = replace(
        base,
        n_steps=0,
        init_from=bundle,
        policy_n_steps=2,
        policy_freeze_classifier=True,
        policy_train_encoder=train_encoder,
        policy_levels_per_step=3,
        max_grad_norm=None,
        policy_lr=1e-2,
        backbone_lr=1e-2,
    )
    metrics: list[dict[str, float]] = []

    trained = pretrain_l2m_meta(cfg, metrics.append)

    # Phase 1 was skipped: only policy lines, each with its random baseline.
    assert all("l2m_meta_policy/val_loss_random" in line for line in metrics)
    assert not any("l2m_meta_classifier/step" in line for line in metrics)
    unchanged = (
        ["predictor"]
        if train_encoder
        else [
            "predictor",
            "embedder",
            "encoder",
        ]
    )
    for name in unchanged:
        before = _state(getattr(saved.ltm, name))
        for key, value in _state(getattr(trained.ltm, name)).items():
            assert torch.equal(value, before[key]), name
    if train_encoder:
        assert not torch.equal(
            trained.ltm.encoder.layers[0].linear1.weight,
            saved.ltm.encoder.layers[0].linear1.weight,
        )
    # The policy head was drawn anew, not loaded, and has trained.
    assert not torch.equal(
        trained.ltm.selector[-1].weight, saved.ltm.selector[-1].weight
    )


def test_a_model_with_another_config_cannot_be_loaded(tmp_path: Path) -> None:
    other = _save(_model(width=12, n_class_slots=8), tmp_path / "other.bundle")
    cfg = replace(
        _pretraining_config(tmp_path, CubeDataset(n_samples=96, seed=0)),
        n_steps=0,
        init_from=other,
    )

    with pytest.raises(ValueError, match="model config"):
        pretrain_l2m_meta(cfg)
