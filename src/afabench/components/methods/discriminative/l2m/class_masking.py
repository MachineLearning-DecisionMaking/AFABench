"""
Masking of the classes a task's context set never shows (`l2m_meta`).

Ported from `LTM.mask_class_logits` of the thesis repository's
`meta-l2m-padding` branch (`src/models/ltm.py`). A model with more class
slots than a task has classes would otherwise spread probability over
slots the task cannot have. With multi-class label columns, the logits of
every class whose context column is all zero are set to `ABSENT_CLASS_LOGIT`:
-1e4 rather than -inf, so that it stays finite in bf16 and a 0/1 point mask
times the loss gives no NaN. Binary label columns (`label_dim` 1) are left
as they are.

The upstream `LTM` computes its training loss inside `forward`, so the
masking needs a subclass, `ClassMaskingLTM`, rather than a wrapper; the
vendored file stays unchanged.
"""

from typing import Any, override

import torch
from jaxtyping import Float
from torch.distributions import Categorical

from afabench.components.methods.discriminative.l2m.upstream.ltm import LTM

type ClassLogits = Float[torch.Tensor, "batch queries label_dim"]
type ContextLabels = Float[torch.Tensor, "batch context label_dim"]
type QueryLabels = Float[torch.Tensor, "batch queries label_dim"]

ABSENT_CLASS_LOGIT = -1e4


def mask_absent_class_logits(
    logits: ClassLogits,
    context_labels: ContextLabels,
    query_labels: QueryLabels | None = None,
) -> ClassLogits:
    """
    Set the logits of classes absent from the context to `ABSENT_CLASS_LOGIT`.

    With `query_labels`, a query's own true class is never masked, so its
    loss stays a proper NLL over the present classes and the true one, as
    the thesis branch's `keep_true_class=True` in `forward`. Without them
    (prediction, which must not read the label) the context alone decides.
    """
    if logits.shape[-1] == 1:
        return logits
    absent = context_labels.sum(dim=1, keepdim=True) == 0
    if query_labels is not None:
        absent = absent & (query_labels == 0)
    return logits.masked_fill(absent, ABSENT_CLASS_LOGIT)


class ClassMaskingLTM(LTM):
    """Upstream `LTM` whose classification outputs mask absent classes."""

    @override
    def forward(
        self,
        batch: dict[str, torch.Tensor],
        reduce_ll: bool = True,
        autoreg: bool = True,
    ) -> dict[str, torch.Tensor]:
        if self.task != "classification" or self.dim_y == 1:
            return super().forward(batch, reduce_ll=reduce_ll, autoreg=autoreg)
        logits = mask_absent_class_logits(
            self.predictor(self.encode(batch, autoreg=autoreg)),
            batch["yc"],
            batch["yt"],
        )
        loss = -Categorical(logits=logits).log_prob(batch["yt"].argmax(dim=-1))
        return {"loss": loss.mean() if reduce_ll else loss.unsqueeze(-1)}

    @override
    def predict(self, batch: dict[str, torch.Tensor]) -> Any:
        if self.task != "classification" or self.dim_y == 1:
            return super().predict(batch)
        query_batch = {**batch, "yt": torch.zeros_like(batch["yt"])}
        dist = Categorical(
            logits=mask_absent_class_logits(
                self.predictor(self.encode(query_batch, autoreg=False)),
                batch["yc"],
            )
        )
        return dist, dist.log_prob(batch["yt"].argmax(dim=-1))
