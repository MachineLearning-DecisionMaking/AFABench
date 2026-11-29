from typing import cast

import hydra
from omegaconf import OmegaConf

from afabench.components.methods.discriminative.l2m.meta_config import (
    L2MMetaTrainingConfig,
)
from afabench.components.methods.discriminative.l2m.meta_train import (
    train_l2m_meta,
)
from afabench.fit.inputs import load_inputs
from afabench.fit.run import fit_run, save_result
from afabench.fit.smoke_test import limit


@hydra.main(
    version_base=None,
    config_path="../../conf/scripts/train_method/l2m_meta",
    config_name="config",
)
def main(cfg: L2MMetaTrainingConfig) -> None:
    cfg = cast("L2MMetaTrainingConfig", OmegaConf.to_object(cfg))
    cfg = limit(cfg, context_set_size=8)
    inputs = load_inputs(cfg)
    with fit_run(cfg, tags=["l2m", "l2m_meta"], inputs=inputs):
        result = train_l2m_meta(cfg, inputs=inputs)
        save_result(result, cfg, inputs=inputs)


if __name__ == "__main__":
    main()
