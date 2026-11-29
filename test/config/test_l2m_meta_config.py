"""The `l2m_meta` settings the pipeline resolves for every dataset."""

from dataclasses import asdict
from pathlib import Path
from typing import cast

import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from afabench.components.methods.discriminative.l2m.config import (
    TabICLPriorType,
)
from afabench.components.methods.discriminative.l2m.meta_config import (
    L2MMetaPretrainingConfig,
    L2MMetaTrainingConfig,
    LRSchedule,
    Placement,
)

CONTRACT = [
    "train_dataset_bundle_path=train.bundle",
    "val_dataset_bundle_path=val.bundle",
    "classifier_bundle_path=classifier.bundle",
    "save_path=out.bundle",
    "initializer=cold",
    "unmasker=direct",
    "device=cpu",
    "seed=0",
]


def _compose(stage: str, dataset: str, overrides: list[str]) -> object:
    config_dir = Path(f"conf/scripts/{stage}/l2m_meta").resolve()
    stage_overrides = (
        []
        if stage == "pretrain_model"
        else [
            "pretrained_model_bundle_path=model.bundle",
            "method_name=l2m_meta",
            "hard_budget=5",
            "soft_budget_param=null",
        ]
    )
    with initialize_config_dir(version_base=None, config_dir=str(config_dir)):
        cfg = compose(
            config_name="config",
            overrides=[
                *CONTRACT,
                *stage_overrides,
                f"dataset_key={dataset}",
                *overrides,
            ],
        )
    return OmegaConf.to_object(cfg)


def test_pretraining_resolves_the_same_values_for_every_dataset() -> None:
    configs = [
        asdict(
            cast(
                "L2MMetaPretrainingConfig",
                _compose("pretrain_model", dataset, []),
            )
        )
        for dataset in ("cube", "metabric", "miniboone_subset", "diabetes")
    ]

    for cfg in configs:
        cfg.pop("dataset_key")
    assert all(cfg == configs[0] for cfg in configs)


def test_pretraining_mirrors_the_thesis_meta_l2m_config() -> None:
    cfg = cast(
        "L2MMetaPretrainingConfig", _compose("pretrain_model", "cube", [])
    )

    assert (cfg.input_width, cfg.n_class_slots) == (45, 8)
    assert cfg.prior_type is TabICLPriorType.prior_bag_plus_tree
    assert not cfg.fixed_n_features
    assert not cfg.fixed_n_classes
    assert cfg.scatter_features
    assert cfg.scatter_classes
    assert cfg.mask_absent_classes
    assert (cfg.batch_size, cfg.grad_accum_steps) == (16, 4)
    assert (cfg.n_context_min, cfg.n_context_max) == (10, 256)
    assert cfg.n_context_log_uniform
    assert cfg.validation_n_context == 50
    assert (cfg.sequence_length, cfg.policy_sequence_length) == (512, 1024)
    assert (cfg.levels_per_step, cfg.backward_per_level) == (8, True)
    assert cfg.max_grad_norm == 1.0
    assert cfg.lr_schedule is LRSchedule.cosine
    assert cfg.policy_lr_schedule is LRSchedule.constant
    assert not cfg.policy_select_autoreg
    architecture = cfg.architecture
    assert (
        architecture.model_dim,
        architecture.n_layers,
        architecture.n_heads,
        architecture.feedforward_dim,
    ) == (256, 6, 4, 1024)
    assert cfg.curriculum is None


def test_a_curriculum_can_be_set_on_the_command_line() -> None:
    cfg = cast(
        "L2MMetaPretrainingConfig",
        _compose(
            "pretrain_model",
            "cube",
            [
                "curriculum=[{n_steps: 10, sequence_length: 512}, "
                "{n_steps: 5, sequence_length_min: 600, "
                "sequence_length_max: 900, freeze_embedder: true}]"
            ],
        ),
    )

    assert cfg.curriculum is not None
    assert [stage.validation_rows for stage in cfg.curriculum] == [512, 600]
    assert cfg.curriculum[1].freeze_embedder


def test_tasks_must_have_rows_beyond_the_largest_context_set() -> None:
    with pytest.raises(ValueError, match="sequence_length=200"):
        _compose("pretrain_model", "cube", ["sequence_length=200"])


def test_training_defaults_to_the_fixed_placement() -> None:
    cfg = cast("L2MMetaTrainingConfig", _compose("train_method", "cube", []))

    assert cfg.placement is Placement.fixed
    assert cfg.n_placements == 1
    assert cfg.context_set_size == 256


def test_several_placements_need_the_average_placement() -> None:
    with pytest.raises(ValueError, match="needs placement=average"):
        _compose("train_method", "cube", ["n_placements=4"])
    cfg = cast(
        "L2MMetaTrainingConfig",
        _compose(
            "train_method", "cube", ["placement=average", "n_placements=4"]
        ),
    )
    assert cfg.n_placements == 4
