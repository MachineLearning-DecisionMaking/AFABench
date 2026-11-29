from typing import cast

import hydra
from omegaconf import OmegaConf

from afabench.components.methods.discriminative.l2m.meta_config import (
    L2MMetaPretrainingConfig,
)
from afabench.components.methods.discriminative.l2m.meta_pretrain import (
    pretrain_l2m_meta,
)
from afabench.fit.inputs import load_inputs
from afabench.fit.run import fit_run, save_result
from afabench.fit.smoke_test import limit


@hydra.main(
    version_base=None,
    config_path="../../conf/scripts/pretrain_model/l2m_meta",
    config_name="config",
)
def main(cfg: L2MMetaPretrainingConfig) -> None:
    cfg = cast("L2MMetaPretrainingConfig", OmegaConf.to_object(cfg))
    # Model width is kept, so the smoke test runs the real architecture,
    # on short tasks, small context sets and a few steps of both phases.
    cfg = limit(
        cfg,
        task_workers=0,
        batch_size=2,
        grad_accum_steps=1,
        sequence_length=64,
        policy_sequence_length=64,
        n_context_min=10,
        n_context_max=30,
        validation_n_context=20,
        n_validation_tasks=2,
        n_steps=2,
        policy_n_steps=2,
        checkpoint_interval=1,
        policy_checkpoint_interval=1,
        curriculum=None,
        stage_checkpoint_dir=None,
    )
    inputs = load_inputs(cfg)
    with fit_run(cfg, tags=["l2m", "l2m_meta"], inputs=inputs) as logger:
        result = pretrain_l2m_meta(cfg, metric_logger=logger.log)
        save_result(result, cfg, inputs=inputs)


if __name__ == "__main__":
    main()
