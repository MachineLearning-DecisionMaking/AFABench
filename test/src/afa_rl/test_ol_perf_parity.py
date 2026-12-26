import copy

import pytest
import torch
from torch import nn
from torchrl.collectors import Collector

from afabench.components.initializers.fixed_random_initializer import (
    FixedRandomInitializer,
)
from afabench.components.methods.rl.common.afa_env import AFAEnv
from afabench.components.methods.rl.common.dataset_utils import (
    get_afa_dataset_fn,
)
from afabench.components.methods.rl.common.reward_functions import (
    get_fixed_reward_reward_fn,
)
from afabench.components.methods.rl.ol.agents import OLAgent
from afabench.components.methods.rl.ol.config import (
    OLAgentConfig,
    OLPQModuleConfig,
)
from afabench.components.methods.rl.ol.models import OLPQModule
from afabench.components.unmaskers.direct_unmasker import DirectUnmasker


@pytest.mark.parametrize("use_feature_mask", [False, True])
def test_ol_confidence_matches_full_forward(*, use_feature_mask: bool) -> None:
    torch.manual_seed(0)
    module = OLPQModule(
        n_features=10,
        n_classes=3,
        n_actions=11,
        cfg=OLPQModuleConfig(
            n_hiddens=[16, 8, 4],
            p_dropout=0.5,
            use_feature_mask=use_feature_mask,
        ),
    )
    module.eval()
    mask = torch.rand(4, 10) < 0.5
    x = torch.randn(4, 10) * mask
    samples = 7

    torch.manual_seed(1)
    logits, _ = module(
        module._repeat_batch(x, samples),  # noqa: SLF001
        module._repeat_batch(mask.float(), samples),  # noqa: SLF001
        mc_dropout=True,
    )
    expected = logits.view(4, samples, -1).softmax(dim=-1).mean(dim=1)

    torch.manual_seed(1)
    actual = module.confidence(x, samples, mask.float())
    assert torch.allclose(actual, expected, atol=1e-6)


def test_ol_forward_p_only_matches_full_forward_and_grads() -> None:
    torch.manual_seed(0)
    mod_a = OLPQModule(
        n_features=6,
        n_classes=3,
        n_actions=7,
        cfg=OLPQModuleConfig(
            n_hiddens=[12, 8], p_dropout=0.2, use_feature_mask=True
        ),
    )
    mod_b = copy.deepcopy(mod_a)
    mask = torch.rand(5, 6) < 0.5
    x = torch.randn(5, 6) * mask
    y = torch.randint(0, 3, (5,))

    torch.manual_seed(7)
    logits_full, _ = mod_a(x, mask.float())
    nn.functional.cross_entropy(logits_full, y).backward()

    torch.manual_seed(7)
    logits_p = mod_b.forward_p_only(x, mask.float())
    nn.functional.cross_entropy(logits_p, y).backward()

    assert torch.allclose(logits_p, logits_full, atol=1e-6)
    for pa, pb in zip(
        mod_a.layers_p.parameters(), mod_b.layers_p.parameters(), strict=True
    ):
        assert pa.grad is not None
        assert pb.grad is not None
        assert torch.allclose(pa.grad, pb.grad, atol=1e-6)


def test_ol_pruned_replay_buffer_matches_full_collector_batch() -> None:
    torch.manual_seed(0)
    d = 5
    n_classes = 3
    features = torch.randn(8, d)
    labels = nn.functional.one_hot(
        torch.randint(0, n_classes, (8,)), n_classes
    )
    env = AFAEnv(
        dataset_fn=get_afa_dataset_fn(features, labels),
        reward_fn=get_fixed_reward_reward_fn(
            reward_for_stop=1.0, reward_otherwise=-0.1
        ),
        device=torch.device("cpu"),
        batch_size=torch.Size((2,)),
        feature_shape=torch.Size((d,)),
        n_selections=d,
        n_classes=n_classes,
        hard_budget=None,
        initialize_fn=FixedRandomInitializer(
            num_initial_features=0
        ).initialize,
        unmask_fn=DirectUnmasker().unmask,
        seed=0,
    )
    pq_a = OLPQModule(
        n_features=d,
        n_classes=n_classes,
        n_actions=d + 1,
        cfg=OLPQModuleConfig(
            n_hiddens=[8], p_dropout=0.0, use_feature_mask=True
        ),
    )
    pq_b = copy.deepcopy(pq_a)
    cfg = OLAgentConfig(
        eps_init=0.0,
        eps_end=0.0,
        eps_annealing_fraction=0.5,
        replay_buffer_batch_size=4,
        replay_buffer_size=32,
        num_epochs=1,
        max_grad_norm=10.0,
        lr=1e-3,
        update_tau=0.01,
        loss_function="l2",
        delay_value=True,
        double_dqn=True,
        gamma=1.0,
        lmbda=0.75,
    )
    agent_a = OLAgent(
        cfg=cfg,
        pq_module=pq_a,
        action_spec=env.action_spec,
        action_mask_key="allowed_action_mask",
        module_device=torch.device("cpu"),
        replay_buffer_device=torch.device("cpu"),
        n_feature_dims=1,
        n_batches=10,
    )
    agent_b = OLAgent(
        cfg=cfg,
        pq_module=pq_b,
        action_spec=env.action_spec,
        action_mask_key="allowed_action_mask",
        module_device=torch.device("cpu"),
        replay_buffer_device=torch.device("cpu"),
        n_feature_dims=1,
        n_batches=10,
    )

    collector = Collector(
        env,
        agent_a.get_exploratory_policy(),
        frames_per_batch=8,
        total_frames=8,
        device=torch.device("cpu"),
    )
    td = next(iter(collector))
    assert td.batch_dims == 2

    torch.manual_seed(99)
    metrics_a = agent_a.process_batch(td.clone())

    torch.manual_seed(99)
    agent_b.replay_buffer.extend(td.clone())
    sampled_b = agent_b.replay_buffer.sample()
    agent_b.optimizer.zero_grad()
    loss_td_b = agent_b.loss_tdmodule(sampled_b)
    loss_td_b["loss"].backward()
    nn.utils.clip_grad_norm_(
        agent_b.loss_tdmodule.parameters(), cfg.max_grad_norm
    )
    agent_b.optimizer.step()
    assert agent_b.target_net_updater is not None
    agent_b.target_net_updater.step()

    assert torch.isclose(
        torch.tensor(metrics_a["loss"]),
        loss_td_b["loss"].detach(),
        atol=1e-6,
    )
    for pa, pb in zip(pq_a.parameters(), pq_b.parameters(), strict=True):
        assert torch.allclose(pa, pb, atol=1e-6)

    sampled_a = agent_a.replay_buffer.sample()
    assert "features" not in sampled_a
    assert "label" not in sampled_a
    assert "performed_action_mask" not in sampled_a
    assert "features" not in sampled_a["next"]
