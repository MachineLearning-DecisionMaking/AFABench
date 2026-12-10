"""Restart must reproduce uninterrupted optimization and model selection."""

from pathlib import Path
from unittest.mock import Mock

import pytest
import torch

from afabench.components.methods.discriminative.l2m_tabicl import fit
from afabench.components.methods.discriminative.l2m_tabicl.policy import (
    AcquisitionPolicy,
)
from afabench.components.methods.discriminative.l2m_tabicl.predictor import (
    FrozenTabICLPredictor,
)
from afabench.components.methods.discriminative.l2m_tabicl.task import Task


def test_resume_restores_optimizer_rng_and_best_policy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    predictor = Mock(spec=FrozenTabICLPredictor)
    predictor.parameters.return_value = []
    task = Task(
        features=torch.ones(4, 3),
        labels=torch.eye(2).repeat(2, 1),
        feature_mask=torch.ones(4, 3, dtype=torch.bool),
    )

    def loss(
        _predictor: object,
        policy: AcquisitionPolicy,
        _task: object,
        **_kwargs: object,
    ) -> torch.Tensor:
        return policy.network[-1].weight.square().mean()

    def update(
        _predictor: object,
        policy: AcquisitionPolicy,
        optimizer: torch.optim.Optimizer,
        _task: object,
        *,
        generator: torch.Generator,
        **_kwargs: object,
    ) -> float:
        optimizer.zero_grad()
        objective = loss(None, policy, None) * (
            torch.rand((), generator=generator) + torch.rand(())
        )
        objective.backward()
        optimizer.step()
        return float(objective.detach())

    monkeypatch.setattr(fit, "trajectory_loss", loss)
    monkeypatch.setattr(fit, "train_on_task", update)
    torch.manual_seed(42)
    initial = AcquisitionPolicy(3, representation_dim=4)
    parameters = {
        "n_steps": 4,
        "n_validation_tasks": 1,
        "checkpoint_interval": 1,
        "context_set_size": 2,
        "seed": 17,
        "n_training_evaluation_tasks": 1,
        "checkpoint_identity": {"prior": "sha256"},
    }

    def policy_copy() -> AcquisitionPolicy:
        policy = AcquisitionPolicy(3, representation_dim=4)
        policy.load_state_dict(initial.state_dict())
        return policy

    full = policy_copy()
    expected = fit.fit_policy(
        predictor,
        full,
        lambda _seed: task,
        **parameters,
        checkpoint_path=tmp_path / "full.pt",
    )
    assert expected.history[0].training_evaluation_loss is not None
    assert expected.history[-1].mean_training_loss is not None
    initial_state = torch.load(tmp_path / "initial.pt", weights_only=True)
    assert initial_state["step"] == 0
    assert all(
        torch.equal(value, initial.state_dict()[name])
        for name, value in initial_state["policy"].items()
    )
    interrupted = policy_copy()
    checkpoint = tmp_path / "restart.pt"
    ticks = iter([0.0, 1.0])
    monkeypatch.setattr(fit.time, "monotonic", lambda: next(ticks))
    partial = fit.fit_policy(
        predictor,
        interrupted,
        lambda _seed: task,
        **parameters,
        checkpoint_path=checkpoint,
        time_budget_seconds=0.5,
    )
    assert partial.history[-1].step == 1
    monkeypatch.setattr(fit.time, "monotonic", lambda: 0.0)
    state = torch.load(checkpoint, weights_only=True)
    assert state["step"] == 1
    assert state["optimizer"]["state"]
    assert not checkpoint.with_suffix(".pt.tmp").exists()
    resumed = policy_copy()
    actual = fit.fit_policy(
        predictor,
        resumed,
        lambda _seed: task,
        **parameters,
        checkpoint_path=checkpoint,
        resume_path=checkpoint,
    )
    assert actual == expected
    assert all(
        torch.equal(value, full.state_dict()[name])
        for name, value in resumed.state_dict().items()
    )
    full_state = torch.load(tmp_path / "full.pt", weights_only=True)
    resumed_state = torch.load(checkpoint, weights_only=True)
    for key in ("policy", "best_policy"):
        assert all(
            torch.equal(value, resumed_state[key][name])
            for name, value in full_state[key].items()
        )
    for key in ("generator", "torch_rng"):
        assert torch.equal(full_state[key], resumed_state[key])
    with pytest.raises(ValueError, match="settings or input hashes differ"):
        fit.fit_policy(
            predictor,
            policy_copy(),
            lambda _seed: task,
            **{**parameters, "checkpoint_identity": {"prior": "changed"}},
            resume_path=checkpoint,
        )
