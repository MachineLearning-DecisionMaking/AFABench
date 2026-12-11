"""Run a bounded CPU check with real bundles and pretrained TabICLv2."""

import json
import time
from pathlib import Path

import torch
import typer

from afabench.components.initializers.config import InitializerConfig
from afabench.components.methods.discriminative.l2m.config import (
    L2MArchitectureConfig,
    L2MPretrainingConfig,
)
from afabench.components.methods.discriminative.l2m.models import (
    L2MModel,
)
from afabench.components.methods.discriminative.l2m.pretrain import (
    pretrain_l2m,
)
from afabench.components.methods.discriminative.l2m.upstream_fit import (
    draw_pretraining_pool,
    make_sampler,
)
from afabench.components.methods.discriminative.l2m_tabicl.predictor import (
    FrozenTabICLPredictor,
)
from afabench.components.methods.discriminative.l2m_tabicl_backbone.afa_methods import (
    L2MTabICLBackboneAFAMethod,
)
from afabench.components.methods.discriminative.l2m_tabicl_backbone.config import (
    BackboneTrainingConfig,
)
from afabench.components.methods.discriminative.l2m_tabicl_backbone.objective import (
    optimizer_for,
    prefix_logits,
    safe_batch,
    select,
)
from afabench.components.methods.discriminative.l2m_tabicl_backbone.train import (
    gradient_norm,
    train_backbone,
)
from afabench.components.unmaskers.config import UnmaskerConfig
from afabench.core.bundle_system.bundle import load_bundle
from afabench.fit.inputs import load_inputs
from afabench.fit.run import fit_run, save_result


def main(
    train_bundle: Path,
    val_bundle: Path,
    classifier_bundle: Path,
    tabicl_checkpoint: Path,
    output_dir: Path,
    dataset_key: str = "miniboone_subset",
) -> None:
    output_dir.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    started = time.monotonic()
    common = {
        "train_dataset_bundle_path": str(train_bundle),
        "val_dataset_bundle_path": str(val_bundle),
        "classifier_bundle_path": str(classifier_bundle),
        "initializer": InitializerConfig("ZeroInitializer", {}),
        "unmasker": UnmaskerConfig("DirectUnmasker", {}),
        "dataset_key": dataset_key,
        "device": "cpu",
        "seed": 17,
        "smoke_test": True,
        "use_wandb": False,
    }
    pretraining = L2MPretrainingConfig(
        **common,  # pyright: ignore[reportArgumentType]
        save_path=str(output_dir / "pretrained.bundle"),
        architecture=L2MArchitectureConfig(
            model_dim=256,
            embedding_depth=4,
            prediction_depth=1,
            n_layers=6,
            n_heads=4,
            feedforward_dim=512,
            dropout=0.0,
        ),
        batch_size=1,
        sequence_length=51,
        n_steps=1,
        lr=1e-4,
        warmup_steps=0,
        checkpoint_interval=1,
        n_validation_tasks=1,
        pretraining_pool_size=64,
        mixed_precision=False,
    )
    inputs = load_inputs(pretraining)
    with fit_run(pretraining, tags=["backbone_local_check"], inputs=inputs):
        model = pretrain_l2m(pretraining, inputs=inputs)
        save_result(model, pretraining, inputs=inputs)
    sampler = make_sampler(
        draw_pretraining_pool(
            inputs.train_dataset(), size=64, sequence_length=9, seed=17
        ),
        label_dim=model.label_dim,
    )
    torch.manual_seed(23)
    data = safe_batch(
        sampler.sample(
            batch_size=1,
            num_ctx=8,
            max_num_points=9,
            num_observed=model.n_features,
            seed=23,
        )
    )
    report = _gradient_check(model, tabicl_checkpoint, data)
    training = BackboneTrainingConfig(
        **common,  # pyright: ignore[reportArgumentType]
        save_path=str(output_dir / "method.bundle"),
        method_name="l2m_tabicl_backbone",
        pretrained_model_bundle_path=pretraining.save_path,
        tabicl_checkpoint_path=str(tabicl_checkpoint),
        hard_budget=3,
        soft_budget_param=None,
        batch_size=1,
        sequence_length=51,
        n_steps=1,
        checkpoint_interval=1,
        n_validation_tasks=1,
        pretraining_pool_size=64,
        context_set_size=8,
    )
    inputs = load_inputs(training)
    with fit_run(training, tags=["backbone_local_check"], inputs=inputs):
        method = train_backbone(training, inputs=inputs)
        save_result(method, training, inputs=inputs)
    restored = load_bundle(
        Path(training.save_path), device=torch.device("cpu")
    ).obj
    if not isinstance(restored, L2MTabICLBackboneAFAMethod):
        msg = "loaded bundle is not a hybrid method"
        raise TypeError(msg)
    features, _ = inputs.val_dataset().get_all_data()
    # Context is a seeded validation draw. Use disjoint validation rows
    # for this execution check; no test split is opened.
    chosen = torch.randperm(
        len(features), generator=torch.Generator().manual_seed(17)
    )
    x = features[chosen[8:10]].reshape(2, -1)
    mask = torch.zeros_like(x, dtype=torch.bool)
    for _ in range(3):
        actions = method.act(x, mask)
        if not torch.equal(actions, restored.act(x, mask)):
            msg = "reloaded actions differ"
            raise AssertionError(msg)
        mask.scatter_(1, actions - 1, True)
        torch.testing.assert_close(
            method.predict(x, mask), restored.predict(x, mask)
        )
    report["bundle_roundtrip"] = True
    report["hybrid_training"] = method.training_record
    report["elapsed_seconds"] = time.monotonic() - started
    (output_dir / "validation.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


def _gradient_check(
    model: L2MModel,
    tabicl_checkpoint: Path,
    data: dict[str, torch.Tensor],
) -> dict[str, object]:
    predictor = FrozenTabICLPredictor(tabicl_checkpoint)
    optimizer = optimizer_for(model, policy_lr=1e-4, backbone_lr=1e-5)
    original = {k: v.clone() for k, v in model.state_dict().items()}
    frozen = {k: v.clone() for k, v in predictor.state_dict().items()}
    selection = select(
        model.ltm.select_action(data, autoreg=True), data["rt"], 1.0
    )
    selection.retain_grad()
    numerical_inputs: list[torch.Tensor] = []

    def capture(
        _module: torch.nn.Module, args: tuple[torch.Tensor, ...]
    ) -> None:
        args[0].retain_grad()
        numerical_inputs.append(args[0])

    handle = predictor.model.register_forward_pre_hook(capture)
    logits = prefix_logits(
        predictor, data, selection, task=0, query=0, n_classes=model.n_classes
    )
    handle.remove()
    target = data["yt"][0, 0]
    target = target[0].long() if model.label_dim == 1 else target.argmax(-1)
    loss = torch.nn.functional.cross_entropy(logits[None], target.reshape(1))
    loss.backward()
    assert numerical_inputs[0].grad is not None
    assert selection.grad is not None
    report: dict[str, object] = {
        "purpose": "execution and gradient connectivity, not performance",
        "l2m_pretraining_updates": 1,
        "controlled_loss": float(loss.detach()),
        "tabicl_input_gradient_norm": float(numerical_inputs[0].grad.norm()),
        "selection_gradient_norm": float(selection.grad.norm()),
        "policy_gradient_norm": gradient_norm(
            list(model.ltm.selector.parameters())
        ),
        "embedder_gradient_norm": gradient_norm(
            list(model.ltm.embedder.parameters())
        ),
        "transformer_gradient_norm": gradient_norm(
            list(model.ltm.encoder.parameters())
        ),
    }
    for name, value in report.items():
        if name.endswith("gradient_norm") and (
            not isinstance(value, int | float) or not 0 < value < float("inf")
        ):
            msg = f"{name}={value} must be finite and nonzero"
            raise AssertionError(msg)
    optimizer.step()
    for prefix in ("ltm.selector.", "ltm.embedder.", "ltm.encoder."):
        if not any(
            not torch.equal(original[k], v)
            for k, v in model.state_dict().items()
            if k.startswith(prefix)
        ):
            msg = f"{prefix} did not update"
            raise AssertionError(msg)
    report["tabicl_unchanged"] = all(
        torch.equal(frozen[k], v) for k, v in predictor.state_dict().items()
    )
    report["l2m_prediction_head_unchanged"] = all(
        torch.equal(original[k], v)
        for k, v in model.state_dict().items()
        if k.startswith("ltm.predictor.")
    )
    if (
        not report["tabicl_unchanged"]
        or not report["l2m_prediction_head_unchanged"]
    ):
        msg = "frozen or unused parameters changed"
        raise AssertionError(msg)
    return report


if __name__ == "__main__":
    typer.run(main)
