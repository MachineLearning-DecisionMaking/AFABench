import copy

import torch
from torch import nn

from afabench.components.methods.discriminative.common.trainer import (
    BatchEpisode,
    TrainerSettings,
    TrainingContext,
    apply_model_mask,
)
from afabench.components.methods.discriminative.common.utils import (
    ConcreteSelector,
    MaskLayer,
    make_onehot,
)
from afabench.components.methods.discriminative.gdfs.afa_methods import (
    GDFSTrainingObjective,
)
from afabench.components.unmaskers.direct_unmasker import DirectUnmasker


def test_gdfs_train_episode_matches_per_step_backward() -> None:  # noqa: PLR0915
    torch.manual_seed(0)
    d_in = 8
    d_out = 3
    batch_size = 6
    selections_per_episode = 4

    selector_a = nn.Sequential(
        nn.Linear(2 * d_in, 16), nn.ReLU(), nn.Linear(16, d_in)
    )
    classifier_a = nn.Sequential(
        nn.Linear(2 * d_in, 16), nn.ReLU(), nn.Linear(16, d_out)
    )
    selector_b = copy.deepcopy(selector_a)
    classifier_b = copy.deepcopy(classifier_a)

    mask_layer = MaskLayer(append=True, mask_size=d_in)
    unmasker = DirectUnmasker()
    loss_fn = nn.CrossEntropyLoss()
    settings = TrainerSettings(
        lr=1e-3,
        nepochs=1,
        selections_per_episode=selections_per_episode,
        loss_fn=loss_fn,
        min_lr=1e-5,
        val_loss_fn=loss_fn,
        val_loss_mode="min",
    )
    x = torch.randn(batch_size, d_in)
    y = torch.randint(0, d_out, (batch_size,))
    m_feat = torch.zeros(batch_size, d_in)
    m_sel = torch.zeros(batch_size, d_in)
    episode = BatchEpisode(
        features=x,
        label=y,
        feature_mask=m_feat,
        selection_mask=m_sel,
    )

    context = TrainingContext(
        policy_network=selector_a,
        classifier=classifier_a,
        mask_layer=mask_layer,
        unmasker=unmasker,
        settings=settings,
        device=torch.device("cpu"),
        feature_shape=torch.Size((d_in,)),
        n_selections=d_in,
        mask_size=d_in,
        selection_costs=torch.ones(d_in),
        val_loss_fn=loss_fn,
        val_loss_mode="min",
    )
    objective = GDFSTrainingObjective(
        start_temp=0.5, end_temp=0.5, temp_steps=1
    )
    objective.prepare(context)
    objective.start_round(0)
    objective.start_epoch()
    torch.manual_seed(42)
    objective.train_episode(episode)

    concrete = ConcreteSelector()
    log_cost = torch.zeros(d_in)
    ref_loss_sum = 0.0
    rf, rs = m_feat.clone(), m_sel.clone()
    torch.manual_seed(42)
    for _ in range(selections_per_episode):
        x_masked = apply_model_mask(mask_layer, x, rf)
        logits_cost = selector_b(x_masked).flatten(1) - log_cost
        soft = concrete(logits_cost, 0.5)
        m_soft = torch.maximum(rf, soft)
        pred = classifier_b(apply_model_mask(mask_layer, x, m_soft))
        loss = loss_fn(pred, y)
        (loss / selections_per_episode).backward()
        ref_loss_sum += loss.item()

        dist = concrete(logits_cost - 1e6 * rs, 1e-6)
        sel = torch.argmax(dist, dim=1, keepdim=True).to(torch.long)
        rs = torch.max(rs, make_onehot(dist))
        rf = unmasker.unmask(
            masked_features=x_masked,
            feature_mask=rf.bool(),
            features=x,
            afa_selection=sel,
            selection_mask=rs,
            feature_shape=torch.Size((d_in,)),
        ).to(dtype=x.dtype)

    epoch_train_loss = objective._epoch_train_loss  # noqa: SLF001
    assert epoch_train_loss is not None
    assert torch.isclose(
        epoch_train_loss,
        torch.tensor(ref_loss_sum, dtype=torch.float64),
        atol=1e-6,
    )
    for pa, pb in zip(
        selector_a.parameters(), selector_b.parameters(), strict=True
    ):
        assert pa.grad is not None
        assert pb.grad is not None
        assert torch.allclose(pa.grad, pb.grad, atol=1e-6)
    for pa, pb in zip(
        classifier_a.parameters(), classifier_b.parameters(), strict=True
    ):
        assert pa.grad is not None
        assert pb.grad is not None
        assert torch.allclose(pa.grad, pb.grad, atol=1e-6)
