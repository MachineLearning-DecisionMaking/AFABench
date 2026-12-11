"""Train, bundle and evaluate the hybrid through the public contracts."""

import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from afabench.components.classifiers import WrappedMaskedMLPClassifier
from afabench.components.classifiers.models import MaskedMLPClassifier
from afabench.components.initializers.zero_initializer import ZeroInitializer
from afabench.components.methods.discriminative.l2m_tabicl_backbone.afa_methods import (
    L2MTabICLBackboneAFAMethod,
)
from afabench.components.unmaskers.direct_unmasker import DirectUnmasker
from afabench.core.bundle_system.bundle import load_bundle, save_bundle
from afabench.core.class_probabilities import as_class_probability_fn
from afabench.datasets import CubeDataset
from afabench.evaluation.eval import eval_afa_method
from afabench.testing.provenance import placeholder_provenance
from test.src.afa_discriminative.test_l2m_tabicl_backbone import (
    small_model,
    write_tabicl,
)

pytestmark = pytest.mark.pipeline
ROOT = Path(__file__).parents[2]


def test_hybrid_training_contract_and_shared_evaluator(tmp_path: Path) -> None:
    torch.set_num_threads(1)
    for name, obj in (
        ("train", CubeDataset(n_samples=96, seed=0)),
        ("val", CubeDataset(n_samples=32, seed=1)),
        ("pretrained", small_model(20, 8)),
        (
            "classifier",
            WrappedMaskedMLPClassifier(
                MaskedMLPClassifier(
                    n_features=20, n_classes=8, num_cells=(8,)
                ),
                device=torch.device("cpu"),
            ),
        ),
    ):
        save_bundle(
            obj,
            tmp_path / f"{name}.bundle",
            {},
            provenance=placeholder_provenance(),
        )
    write_tabicl(tmp_path / "tabicl.pt", classes=8)
    output = tmp_path / "backbone.bundle"
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/train_method/l2m_tabicl_backbone.py"),
            f"train_dataset_bundle_path={tmp_path}/train.bundle",
            f"val_dataset_bundle_path={tmp_path}/val.bundle",
            f"pretrained_model_bundle_path={tmp_path}/pretrained.bundle",
            f"classifier_bundle_path={tmp_path}/classifier.bundle",
            f"save_path={output}",
            f"tabicl_checkpoint_path={tmp_path}/tabicl.pt",
            "initializer=cold",
            "unmasker=direct",
            "dataset_key=cube",
            "method_name=l2m_tabicl_backbone",
            "device=cpu",
            "seed=17",
            "hard_budget=3",
            "soft_budget_param=null",
            "use_wandb=false",
            "smoke_test=true",
            f"hydra.run.dir={tmp_path}/hydra",
            "hydra/launcher=basic",
        ],
        cwd=ROOT,
        env={**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"},
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    method = load_bundle(output, device=torch.device("cpu")).obj
    assert isinstance(method, L2MTabICLBackboneAFAMethod)
    history = method.training_record["history"]
    assert history[-1]["policy_gradient_norm"] > 0
    assert history[-1]["backbone_gradient_norm"] > 0
    # Generated test data are distinct from fit/context data.
    data = CubeDataset(n_samples=2, seed=2)
    table = eval_afa_method(
        afa_action_fn=method.act,
        afa_unmask_fn=DirectUnmasker().unmask,
        n_selection_choices=20,
        afa_initialize_fn=ZeroInitializer().initialize,
        dataset=data,
        builtin_afa_predict_fn=as_class_probability_fn(
            method.predict, output_kind=method.output_kind
        ),
        selection_budget=3,
        batch_size=2,
        device=torch.device("cpu"),
        seed=17,
    )
    assert table.episode_id.nunique() == 2
    assert table.groupby("episode_id").step.max().eq(3).all()
