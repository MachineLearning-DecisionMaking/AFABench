"""
How much one acquisition can gain for an l2m_meta model, and its policy.

`afabench.components.methods.discriminative.l2m.meta_diagnostics` says what
is compared. Two sources of tasks:

    # Tasks from the prior the model was pretrained on (settings read from
    # the bundle's metadata)
    python scripts/misc/l2m_meta_policy_headroom.py prior \
        --model output/production/pretrained_models/initializer-cold/l2m_meta/dataset-cube+realization_index-0/pretrain_seed-0/model.bundle \
        --device cuda --out headroom_prior.json

    # A benchmark dataset: a trained l2m_meta method (its context set and
    # first placement) on the queries of a dataset split
    python scripts/misc/l2m_meta_policy_headroom.py dataset \
        --method <trained_methods/.../method.bundle> \
        --split output/production/datasets/cube/0/test.bundle \
        --device cuda --out headroom_cube.json

Prints one row per acquisition level and a weighted summary, and writes
both as JSON with `--out`.
"""

import json
from pathlib import Path
from typing import Annotated

import torch
import typer

from afabench.components.methods.discriminative.l2m.config import (
    TabICLPriorType,
)
from afabench.components.methods.discriminative.l2m.meta_afa_method import (
    L2MMetaAFAMethod,
)
from afabench.components.methods.discriminative.l2m.meta_diagnostics import (
    DEFAULT_LEVELS,
    HeadroomRow,
    acquisition_headroom,
    slot_labels,
    weighted_summary,
)
from afabench.components.methods.discriminative.l2m.models import (
    L2MModel,
    label_dim,
)
from afabench.components.methods.discriminative.l2m.tabicl_task_sampler import (
    TabICLTaskSampler,
)
from afabench.core.bundle_system.bundle import load_bundle
from afabench.core.types import AFADataset

app = typer.Typer(add_completion=False)

Levels = Annotated[
    list[int] | None,
    typer.Option(help="Acquisition levels to score; repeat the option."),
]
Device = Annotated[str, typer.Option(help="cpu or cuda.")]
Seed = Annotated[int, typer.Option(help="Seed of tasks and random orders.")]
Out = Annotated[Path | None, typer.Option(help="JSON file for the result.")]


def _report(
    rows: list[HeadroomRow], out: Path | None, source: dict[str, object]
) -> None:
    columns = [
        "level",
        "n_queries",
        "nll_current",
        "nll_random",
        "nll_policy",
        "nll_oracle",
        "accuracy_random",
        "accuracy_policy",
        "accuracy_oracle",
        "policy_is_oracle",
        "policy_rank",
        "true_class_absent",
    ]
    typer.echo("  ".join(f"{name:>16}" for name in columns))
    for row in rows:
        values = row.as_dict()
        typer.echo("  ".join(f"{values[name]:>16.4g}" for name in columns))
    summary = weighted_summary(rows)
    typer.echo(
        "summary: " + ", ".join(f"{k} {v:.4g}" for k, v in summary.items())
    )
    if out is not None:
        out.write_text(
            json.dumps(
                {
                    "source": source,
                    "levels": [row.as_dict() for row in rows],
                    "summary": summary,
                },
                indent=2,
            )
        )
        typer.echo(f"wrote {out}")


@app.command()
def prior(
    model: Annotated[Path, typer.Option(help="l2m_meta model.bundle.")],
    device: Device = "cpu",
    n_tasks: Annotated[int, typer.Option(help="Prior tasks.")] = 64,
    rows: Annotated[int, typer.Option(help="Instances per task.")] = 512,
    n_context: Annotated[int, typer.Option(help="Context instances.")] = 50,
    levels: Levels = None,
    seed: Seed = 0,
    out: Out = None,
) -> None:
    """Score acquisitions on tasks from the model's pretraining prior."""
    loaded = load_bundle(model, expect=L2MModel, device=torch.device(device))
    l2m = loaded.obj
    settings = loaded.manifest.metadata.get("method_config", {})
    sampler = TabICLTaskSampler(
        n_features=l2m.n_features,
        n_classes=l2m.n_classes,
        label_dim=label_dim(l2m.n_classes),
        prior_type=TabICLPriorType(settings.get("prior_type", "prior_bag")),
        fixed_n_features=bool(settings.get("fixed_n_features", False)),
        fixed_n_classes=bool(settings.get("fixed_n_classes", False)),
        scatter_features=bool(settings.get("scatter_features", True)),
        scatter_classes=bool(settings.get("scatter_classes", True)),
    )
    batch = sampler.sample(
        batch_size=n_tasks,
        num_ctx=n_context,
        max_num_points=rows,
        num_observed=l2m.n_features,
        seed=seed,
        device=torch.device(device),
    )
    result = acquisition_headroom(
        l2m,
        batch,
        slot_labels(batch, l2m.label_dim),
        levels=tuple(levels or DEFAULT_LEVELS),
        seed=seed,
    )
    _report(
        result,
        out,
        {
            "source": "prior",
            "model": str(model),
            "n_tasks": n_tasks,
            "rows": rows,
            "n_context": n_context,
            "seed": seed,
        },
    )


@app.command()
def dataset(
    method: Annotated[Path, typer.Option(help="l2m_meta method.bundle.")],
    split: Annotated[Path, typer.Option(help="Dataset split bundle.")],
    device: Device = "cpu",
    n_queries: Annotated[int, typer.Option(help="Query instances.")] = 512,
    levels: Levels = None,
    seed: Seed = 0,
    out: Out = None,
) -> None:
    """Score acquisitions on a dataset split with a trained method."""
    afa_method = load_bundle(
        method, expect=L2MMetaAFAMethod, device=torch.device(device)
    ).obj
    features, labels = load_bundle(split, expect=AFADataset).obj.get_all_data()
    generator = torch.Generator().manual_seed(seed)
    chosen = torch.randperm(len(features), generator=generator)[:n_queries]
    features = features.reshape(len(features), -1)[chosen].to(
        afa_method.device
    )
    labels = labels.reshape(len(labels), -1)[chosen].to(afa_method.device)
    batch = afa_method.padded_batch(features, torch.ones_like(features))
    # The first placement only; its class slots give the labels' slots.
    batch = {name: value[:1] for name, value in batch.items()}
    class_slots = afa_method.class_slots[0]
    targets = class_slots[labels.argmax(dim=-1)].unsqueeze(0)
    result = acquisition_headroom(
        afa_method.model,
        batch,
        targets,
        levels=tuple(levels or DEFAULT_LEVELS),
        seed=seed,
    )
    _report(
        result,
        out,
        {
            "source": "dataset",
            "method": str(method),
            "split": str(split),
            "n_queries": len(chosen),
            "seed": seed,
        },
    )


if __name__ == "__main__":
    app()
