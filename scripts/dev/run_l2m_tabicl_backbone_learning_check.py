"""
Run a small, fixed MiniBooNE learning experiment on validation data.

Training uses real train features with the official synthetic BNN labels.
Select the policy on synthetic validation loss; reserve real validation
queries and additional synthetic tasks for a descriptive comparison.
"""

import hashlib
import json
import logging
import time
from dataclasses import asdict
from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd
import torch
import typer
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

from afabench.components.initializers.config import InitializerConfig
from afabench.components.methods.discriminative.l2m.config import (
    L2MArchitectureConfig,
    L2MPretrainingConfig,
)
from afabench.components.methods.discriminative.l2m.pretrain import (
    pretrain_l2m,
)
from afabench.components.methods.discriminative.l2m.train import (
    draw_context_set,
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
    trajectory_objective,
)
from afabench.components.methods.discriminative.l2m_tabicl_backbone.train import (
    _initialize_model,
    train_backbone,
)
from afabench.components.unmaskers.config import UnmaskerConfig
from afabench.fit.inputs import load_inputs
from afabench.fit.run import fit_run, save_result

mpl.use("Agg")
import matplotlib.pyplot as plt

log = logging.getLogger(__name__)


def main(
    input_dir: Path,
    output_dir: Path,
    pretraining_steps: int = 200,
    policy_steps: int = 200,
) -> None:
    if pretraining_steps < 1 or policy_steps < 1:
        msg = "pretraining_steps and policy_steps must be positive"
        raise ValueError(msg)
    output_dir.mkdir(parents=True, exist_ok=False)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    torch.set_num_threads(1)
    started = time.monotonic()
    common = {
        "train_dataset_bundle_path": str(
            input_dir / "datasets/0/train.bundle"
        ),
        "val_dataset_bundle_path": str(input_dir / "datasets/0/val.bundle"),
        "classifier_bundle_path": str(input_dir / "classifier.bundle"),
        "initializer": InitializerConfig("ZeroInitializer", {}),
        "unmasker": UnmaskerConfig("DirectUnmasker", {}),
        "dataset_key": "miniboone_subset",
        "device": "cpu",
        "seed": 17,
        "smoke_test": False,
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
        sequence_length=64,
        n_steps=pretraining_steps,
        lr=1e-4,
        warmup_steps=min(20, pretraining_steps - 1),
        checkpoint_interval=25,
        n_validation_tasks=8,
        pretraining_pool_size=512,
        mixed_precision=False,
    )
    pretraining_history: list[dict[str, float]] = []
    inputs = load_inputs(pretraining)
    with fit_run(pretraining, tags=["local_learning_check"], inputs=inputs):
        model = pretrain_l2m(
            pretraining,
            metric_logger=pretraining_history.append,
            inputs=inputs,
        )
        save_result(model, pretraining, inputs=inputs)
    pd.DataFrame(pretraining_history).to_csv(
        output_dir / "pretraining.csv", index=False
    )
    cfg = BackboneTrainingConfig(
        **common,  # pyright: ignore[reportArgumentType]
        save_path=str(output_dir / "method.bundle"),
        method_name="l2m_tabicl_backbone",
        pretrained_model_bundle_path=pretraining.save_path,
        tabicl_checkpoint_path=str(input_dir / "tabicl.ckpt"),
        hard_budget=3,
        soft_budget_param=None,
        n_steps=policy_steps,
        sequence_length=51,
        batch_size=1,
        checkpoint_interval=25,
        n_validation_tasks=8,
        pretraining_pool_size=512,
        context_set_size=96,
    )
    (output_dir / "config.json").write_text(
        json.dumps(
            {
                "pretraining": asdict(pretraining),
                "policy_training": asdict(cfg),
                "real_validation_queries": 128,
                "random_seeds": list(range(5)),
                "heldout_synthetic_tasks": 16,
            },
            indent=2,
        )
    )
    initial = _initial_method(cfg)
    initial.model.save(output_dir / "initial_l2m")
    inputs = load_inputs(cfg)

    def record(metrics: dict[str, float]) -> None:
        with (output_dir / "training.jsonl").open("a") as stream:
            stream.write(json.dumps(metrics) + "\n")
        if int(metrics["step"]) % 10 == 0:
            log.info("Policy progress %s", metrics)

    with fit_run(cfg, tags=["local_learning_check"], inputs=inputs):
        trained = train_backbone(cfg, inputs=inputs, metric_logger=record)
        save_result(trained, cfg, inputs=inputs)
    frozen_equal = all(
        torch.equal(a, b)
        for a, b in zip(
            initial.predictor.parameters(),
            trained.predictor.parameters(),
            strict=True,
        )
    )
    assert frozen_equal
    assert torch.equal(initial.context_features, trained.context_features)
    assert torch.equal(initial.context_labels, trained.context_labels)
    summary = _compare(initial, trained, cfg, output_dir)
    summary.update(
        {
            "elapsed_seconds": time.monotonic() - started,
            "tabicl_unchanged": frozen_equal,
            "policy_updates": policy_steps,
            "pretraining_updates": pretraining_steps,
            "interpretation": "single-seed exploratory validation; not final benchmark evidence",
        }
    )
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    _plot(output_dir)
    print(json.dumps(summary, indent=2))


def _initial_method(cfg: BackboneTrainingConfig) -> L2MTabICLBackboneAFAMethod:
    torch.manual_seed(cfg.seed)
    inputs = load_inputs(cfg)
    model = _initialize_model(cfg, inputs, torch.device("cpu"))
    context, labels = draw_context_set(
        inputs.val_dataset().get_all_data(),
        n_features=model.n_features,
        context_set_size=cfg.context_set_size,
        seed=cfg.seed,
    )
    return L2MTabICLBackboneAFAMethod(
        model.eval(),
        FrozenTabICLPredictor(Path(cfg.tabicl_checkpoint_path)),
        context,
        labels,
        unmasker=cfg.unmasker,
    )


def _probabilities(
    method: L2MTabICLBackboneAFAMethod,
    x: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    return torch.cat(
        [
            method.predict(
                x[start : start + 32], mask[start : start + 32]
            ).softmax(-1)
            for start in range(0, len(x), 32)
        ]
    )


def _acquire(
    method: L2MTabICLBackboneAFAMethod,
    x: torch.Tensor,
    *,
    random_seed: int | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    mask = torch.zeros_like(x, dtype=torch.bool)
    probabilities = [_probabilities(method, x, mask)]
    actions: list[torch.Tensor] = []
    generator = torch.Generator().manual_seed(random_seed or 0)
    for _ in range(3):
        if random_seed is None:
            selected = method.act(x, mask) - 1
        else:
            selected = (
                torch.rand(x.shape, generator=generator)
                .masked_fill(mask, -1)
                .argmax(-1, keepdim=True)
            )
        assert not mask.gather(1, selected).any()
        mask.scatter_(1, selected, True)
        actions.append(selected[:, 0])
        probabilities.append(_probabilities(method, x, mask))
    return torch.stack(probabilities, 1), torch.stack(actions, 1)


def _metrics(
    probabilities: torch.Tensor, labels: torch.Tensor
) -> dict[str, float]:
    p = probabilities.double().clamp_min(1e-12)
    prediction = p.argmax(-1)
    return {
        "accuracy": float((prediction == labels).double().mean()),
        "balanced_accuracy": float(
            balanced_accuracy_score(labels.numpy(), prediction.numpy())
        ),
        "auroc": float(roc_auc_score(labels.numpy(), p[:, 1].numpy())),
        "nll": float(-p[torch.arange(len(labels)), labels].log().mean()),
    }


def _compare(
    initial: L2MTabICLBackboneAFAMethod,
    trained: L2MTabICLBackboneAFAMethod,
    cfg: BackboneTrainingConfig,
    output_dir: Path,
) -> dict[str, object]:
    data, labels = load_inputs(cfg).val_dataset().get_all_data()
    indices = torch.randperm(
        len(data), generator=torch.Generator().manual_seed(cfg.seed)
    )
    queries = indices[cfg.context_set_size : cfg.context_set_size + 128]
    assert len(queries) == 128
    assert not torch.isin(queries, indices[: cfg.context_set_size]).any()
    x, y = data[queries], labels[queries].argmax(-1)
    np.savez(
        output_dir / "validation_membership.npz",
        context_indices=indices[: cfg.context_set_size].numpy(),
        query_indices=queries.numpy(),
        labels=y.numpy(),
    )
    records: list[dict[str, object]] = []
    predictions: dict[str, torch.Tensor] = {}
    conditions: list[tuple[str, L2MTabICLBackboneAFAMethod, int | None]] = [
        ("initial", initial, None),
        ("trained", trained, None),
    ]
    conditions.extend(("random", initial, seed) for seed in range(5))
    for strategy, method, seed in conditions:
        log.info(
            "Evaluate %s seed=%s on 128 real validation queries",
            strategy,
            seed,
        )
        p, actions = _acquire(method, x, random_seed=seed)
        if seed is None:
            predictions[strategy] = p
        np.savez(
            output_dir / f"{strategy}-{seed}.npz",
            probabilities=p.numpy(),
            selections=actions.numpy(),
            query_indices=queries.numpy(),
            labels=y.numpy(),
        )
        records.extend(
            {
                "strategy": strategy,
                "seed": seed,
                "budget": budget,
                **_metrics(p[:, budget], y),
            }
            for budget in range(4)
        )
    full = _probabilities(initial, x, torch.ones_like(x, dtype=torch.bool))
    pd.DataFrame(records).to_csv(output_dir / "metrics.csv", index=False)
    heldout = _heldout(initial, trained, cfg)
    pd.DataFrame(heldout).to_csv(
        output_dir / "heldout_synthetic.csv", index=False
    )
    paired = _paired_summary(
        predictions["initial"][:, 3], predictions["trained"][:, 3], y
    )
    with Path(cfg.tabicl_checkpoint_path).open("rb") as stream:
        checkpoint_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    return {
        "real_validation_budget3": pd.DataFrame(records)
        .query("budget == 3")
        .to_dict(orient="records"),
        "full_feature_reference": _metrics(full, y),
        "paired_budget3": paired,
        "heldout_synthetic_mean_nll": pd.DataFrame(heldout)
        .groupby("strategy")
        .loss.mean()
        .to_dict(),
        "training_history": trained.training_record,
        "tabicl_sha256": checkpoint_hash,
        "test_split_opened": False,
        "real_validation_positive_count": int(y.sum()),
    }


def _heldout(
    initial: L2MTabICLBackboneAFAMethod,
    trained: L2MTabICLBackboneAFAMethod,
    cfg: BackboneTrainingConfig,
) -> list[dict[str, object]]:
    pool = draw_pretraining_pool(
        load_inputs(cfg).train_dataset(),
        size=cfg.pretraining_pool_size,
        sequence_length=51,
        seed=cfg.seed,
    )
    sampler = make_sampler(pool, label_dim=initial.model.label_dim)
    result: list[dict[str, object]] = []
    for index in range(16):
        batch = sampler.sample(
            batch_size=1,
            max_num_points=51,
            num_observed=initial.model.n_features,
            seed=cfg.seed + 200000 + index,
        )
        for strategy, method in (("initial", initial), ("trained", trained)):
            with torch.no_grad():
                objective = trajectory_objective(
                    method.model.eval(),
                    method.predictor,
                    batch,
                    temperature=cfg.temperature,
                    validation_seed=cfg.seed + 300000 + index,
                )
            result.append(
                {
                    "task": index,
                    "strategy": strategy,
                    "loss": float(objective.loss),
                    "valid_states": objective.valid_states,
                }
            )
    return result


def _paired_summary(
    initial: torch.Tensor, trained: torch.Tensor, labels: torch.Tensor
) -> dict[str, object]:
    rows = torch.arange(len(labels))
    delta = (
        -trained[rows, labels].clamp_min(1e-12).log()
        + initial[rows, labels].clamp_min(1e-12).log()
    ).numpy()
    rng = np.random.default_rng(17)
    bootstrap = delta[
        rng.integers(0, len(delta), size=(2000, len(delta)))
    ].mean(1)
    return {
        "nll_change_trained_minus_initial": float(delta.mean()),
        "paired_query_bootstrap_95pct": np.quantile(
            bootstrap, [0.025, 0.975]
        ).tolist(),
        "note": "conditional on one trained policy and context; excludes training/context uncertainty",
    }


def _plot(output_dir: Path) -> None:
    history = pd.read_json(output_dir / "training.jsonl", lines=True)
    history.to_csv(output_dir / "training.csv", index=False)
    metrics = pd.read_csv(output_dir / "metrics.csv")
    figure, axes = plt.subplots(1, 3, figsize=(14, 4), constrained_layout=True)
    axes[0].plot(
        history.step,
        history.training_loss,
        alpha=0.25,
        label="Sampled training loss",
    )
    axes[0].plot(
        history.step,
        history.training_loss.rolling(20, min_periods=1).mean(),
        label="Training mean (20 updates)",
    )
    validation = history.dropna(subset=["validation_loss"])
    axes[0].plot(
        validation.step,
        validation.validation_loss,
        "o-",
        label="Fixed synthetic validation",
    )
    axes[0].set(
        xlabel="Policy updates", ylabel="NLL", title="Training monitor"
    )
    for ax, metric in zip(axes[1:], ("nll", "auroc"), strict=True):
        for strategy in ("initial", "trained", "random"):
            values = metrics[metrics.strategy == strategy].groupby("budget")[
                metric
            ]
            ax.plot(values.mean().index, values.mean(), "o-", label=strategy)
            if strategy == "random":
                ax.fill_between(
                    values.mean().index,
                    values.mean() - values.std(),
                    values.mean() + values.std(),
                    alpha=0.15,
                )
        ax.set(
            xlabel="Acquired features",
            ylabel=metric.upper(),
            title="128 real validation queries",
            xticks=range(4),
        )
    for ax in axes:
        ax.legend(fontsize=8)
        ax.grid(alpha=0.2)
    figure.savefig(output_dir / "learning-check.png", dpi=160)
    figure.savefig(output_dir / "learning-check.svg")
    plt.close(figure)


if __name__ == "__main__":
    typer.run(main)
