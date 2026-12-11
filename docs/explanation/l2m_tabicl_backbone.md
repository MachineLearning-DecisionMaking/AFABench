# Experimental L2M backbone with full TabICLv2 acquisition scoring

`l2m_tabicl_backbone` is a new experimental hybrid, not a method established
by either paper. Its implementation lives in
`src/afabench/components/methods/discriminative/l2m_tabicl_backbone/`.
The previous `l2m_tabicl` experiment is separate.

## Architecture

L2M receives masked numerical values, explicit observation masks and
labeled context. Its residual MLP embedder, Transformer and policy head
produce feature scores. The backbone uses the official checkpoint's
architecture; official pretraining defaults are width 256, embedding depth
4, feedforward width 512, six layers, four heads and zero dropout.

The policy draws a straight-through Gumbel-softmax selection. A temporary
reveal updates the numerical query values; full frozen TabICLv2 processes
those values with its own embedding, row interaction, ICL backbone and
classification head. Cross-entropy gradients pass through TabICL inputs
and the temporary reveal into the L2M policy and backbone. The embedding
spaces never interact.

Adam has two parameter groups: policy at `policy_lr=1e-4`, and L2M
embedder plus Transformer at `backbone_lr=1e-5`. TabICL and the L2M
prediction head are excluded. The latter is never called by the hybrid.
The policy is freshly initialized with upstream's normal MLP initialization
unless `policy_checkpoint_path` supplies a selector state dictionary.

For every state on a random acquisition trajectory, the policy's temporary
selection is scored once. A separate random available selection advances
the trajectory. The loss is the sum over valid task/query/state tuples
divided by their count. Exhausted rows contribute neither loss nor count;
an entirely exhausted batch returns zero and skips the optimizer update.
Masked Gumbel-softmax is run only on nonempty action sets. Features remain
in their original column order throughout.

## Autoregressive reference path

L2M uses the vendored `select_action(..., autoreg=True)` attention mask.
For query q, the permitted context consists of the original labeled
context and queries strictly before q, with their labels and all their
retrospectively available recorded features. Its own target placeholder
is zero. Its label and future labels are excluded by the attention mask.

TabICL runs once per scored query, receiving exactly that labeled prefix
and one partially observed query. Preprocessing is fitted separately on
each permitted feature prefix. Neither the current query's label nor any
future query enters this forward call or its preprocessing fit. Targets
are read separately for the cross-entropy loss. Earlier query labels are
intentionally permitted during training; inference uses only the fixed
labeled context and supplies no labels from evaluation queries.

## Differentiable numerical boundary

For each feature, let b be its mean over available prefix measurements
(zero for a completely missing prefix column). Retrospectively unavailable
values are sanitized before arithmetic. The revealed query is
`b + m * (safe_x - b)`, where m includes the straight-through selection.
At its hard forward value, a hidden cell contributes exactly b. Its
surrogate backward derivative is the proposed relaxation, not a derivative
of a discrete acquisition. Missing values in the prefix are mean-imputed.
No observation-indicator columns are appended to TabICL.

`NumericalTransform` fits the installed package's `TransformToNumerical`
and `PreprocessingPipeline(normalization_method="none")` on that prefix.
It copies the fitted statistics into torch buffers and reproduces the
mean imputation, standard scaling, clipping to [-100, 100], and sequential
logarithmic outlier clipping in torch. Query inputs never enter NumPy.
A regression check compares the result with the installed sklearn path
and verifies query-input gradients. Clipping can produce zero derivatives
in saturated regions. Mean imputation does not distinguish an unobserved
measurement from an observed measurement equal to the mean.

The actual local TabICLv2 checkpoint contains `config` and `state_dict`;
it contains no external sklearn preprocessing configuration. Its complete
architecture is reconstructed from `config`, not package defaults. The
single `none` preprocessing view is an explicit experiment choice. This
does not reproduce the default classifier's preprocessing ensemble.

The shared frozen wrapper uses TabICL's training forward path with
`embed_with_test=False`, while all TabICL parameters have
`requires_grad=False`. This executes every model stage, preserves input
gradients, and bypasses inference managers and KV-cache paths. Audited
package paths are `_model/tabicl.py`, `embedding.py`, `interaction.py`,
`learning.py`, `inference.py`, and `_sklearn/preprocessing.py`. The ordinary
inference manager applies `no_grad` and some inference branches detach
representations. They are not used. Zero checkpoint dropout is required;
training mode here chooses an execution path without training the weights.
Inference uses the same numerical/model path inside `torch.no_grad()`.

## Relationship to the sources

The source audit used the supplied `Learning-To-Measure.pdf`,
`tabiclv2.pdf`, `TabIcl.pdf`, and `benchmarkAFA.pdf`, plus the vendored
L2M commit recorded in `l2m_official/upstream/README.md` and the installed
TabICL source pinned by `uv.lock`.

L2M section 4.3, appendix A.6 and algorithms 1-3 motivate the input
representation, autoregressive attention, blocked policy and acquisition
objectives. Section 4.3 describes fixing the predictor during policy
training, while appendix A.7.6 describes jointly updating the backbone and
predictor at a smaller learning rate; the vendored training code follows
joint updates. This hybrid follows the requested trainable backbone and
discards the L2M prediction-head objective entirely.

Explicit departures and initial limits:

1. Full pretrained TabICLv2 replaces L2M's classifier during policy training
   and final prediction. This is the new hybrid design.
2. L2M's prediction head is unused and frozen during hybrid fitting; no
   auxiliary predictor loss is present.
3. The data reveal relaxation and prefix-fitted TabICL preprocessing are
   hybrid choices. TabICLv2 discusses mean imputation in its limitations;
   it does not establish this acquisition training procedure.
4. One fixed feature order and one `none` preprocessing view replace the
   sklearn classifier's normalization/permutation ensemble and temperature
   scaling. Raw model logits are used for cross-entropy and predictions.
5. The official real-feature sampler and synthetic BNN labels are reused
   for both fit stages, including retrospective MAR missingness. It
   normalizes the sampled full task before generating labels/missingness,
   as upstream does. TabICL's additional preprocessing uses only the
   permitted prefix. Real dataset labels are not optimization targets.
6. AFABench's train/validation/test split contract is used: training
   features supply the task prior; validation labels supply the fixed real
   inference context; test data are reserved for final evaluation. Original
   L2M instead draws evaluation context from its test pool.
7. Model selection uses fixed generated BNN validation tasks from the
   training-feature pool, following upstream's task-prior validation idea.
   These tasks are distinct synthetic draws, not a disjoint real-feature
   validation pool. Initial weights are eligible for selection, validation
   trajectories are fixed, and the final update is always validated.
8. Strict unavailable-action exclusion uses negative infinity and explicit
   exhausted-row handling instead of upstream's finite -1e8 penalty and
   unconditional division. Inference returns stop on exhausted rows.
9. Initial support is classification within the TabICL checkpoint's class
   capacity, finite numerical benchmark data, `DirectUnmasker`, cold-start
   training and hard budgets. Training tasks support simulated retrospective
   missingness. The evaluation protocol does not supply an independent
   retrospective-availability mask, so genuinely unavailable benchmark
   measurements are not supported at inference. CUBE-NM feature groups,
   soft budgets, lookahead and categorical preprocessing are not implemented.
10. The correct reference loop makes a full TabICL call per valid
    query/state, retains the accumulated loss graph until backward, and
    fits prefix transforms repeatedly. It is deliberately not a validated
    cluster-scale recipe. No restart checkpoint facility is supplied yet.

Nonzero gradients demonstrate connectivity, not useful acquisition,
calibration, or generalization. Use multiple policy seeds and matching
released dataset realizations for performance comparisons. The Hugging
Face release manifest was inaccessible during implementation; local
MiniBooNE inputs are not claimed to match a particular published release.

Runnable steps: [train and validate the hybrid](../how-to/train_l2m_tabicl_backbone.md).
