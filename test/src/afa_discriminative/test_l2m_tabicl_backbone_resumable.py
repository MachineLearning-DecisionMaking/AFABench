"""Restart the new backbone experiment without losing optimizer or RNG state."""

from pathlib import Path

import pytest
import torch

from afabench.components.methods.discriminative.l2m_tabicl_backbone.resumable import (
    fit_resumable,
)


def _run(
    path: Path, stop_after: int = 100, source: str = "same"
) -> dict[str, object]:
    torch.manual_seed(17)
    model = torch.nn.Linear(2, 1)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=1, gamma=0.9
    )
    count = 0

    def step() -> dict[str, float]:
        nonlocal count
        optimizer.zero_grad(set_to_none=True)
        x = torch.randn(3, 2)
        loss = model(x).square().mean()
        loss.backward()
        optimizer.step()
        scheduler.step()
        count += 1
        return {"training_loss": float(loss.detach())}

    return fit_resumable(
        model,
        optimizer,
        checkpoint=path,
        identity={"source": source},
        target_steps=6,
        interval=2,
        training_step=step,
        validation_loss=lambda: float(model(torch.ones(2, 2)).square().mean()),
        scheduler=scheduler,
        stop_requested=lambda: count >= stop_after,
    )


def test_resume_reproduces_uninterrupted_model_optimizer_and_rng(
    tmp_path: Path,
) -> None:
    expected = _run(tmp_path / "full/latest.pt")
    paused = _run(tmp_path / "resume/latest.pt", stop_after=2)
    assert paused["step"] == 2
    assert not paused["complete"]
    actual = _run(tmp_path / "resume/latest.pt")
    assert actual["complete"]
    assert actual["history"] == expected["history"]
    assert actual["best_step"] == expected["best_step"]
    full = torch.load(tmp_path / "full/latest.pt", weights_only=True)
    resumed = torch.load(tmp_path / "resume/latest.pt", weights_only=True)
    for name in full["policy"]:
        assert torch.equal(full["policy"][name], resumed["policy"][name])
    assert torch.equal(full["torch_rng"], resumed["torch_rng"])
    assert full["scheduler"] == resumed["scheduler"]
    for index in full["optimizer"]["state"]:
        for key, value in full["optimizer"]["state"][index].items():
            assert torch.equal(
                value, resumed["optimizer"]["state"][index][key]
            )


def test_resume_refuses_changed_source_identity(tmp_path: Path) -> None:
    path = tmp_path / "checkpoints/latest.pt"
    _run(path, stop_after=2)
    with pytest.raises(
        ValueError, match="Resume settings or input hashes differ"
    ):
        _run(path, source="changed")
