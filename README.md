# deeplearn-utils

A small, dependency-light foundation for reproducible deep-learning experiments.

## Reproducibility helpers

`seed_everything` seeds Python and, when installed, NumPy and PyTorch. It returns a `SeedReport` so training code can record which optional backends were available. Pass `deterministic=True` when repeatability is more important than throughput.

```python
from deeplearn_utils import seed_everything

report = seed_everything(42, deterministic=True)
print(report)
```

For a PyTorch `DataLoader`, derive independent streams for workers with `make_worker_init_fn(42)`. The initializer seeds Python, NumPy, and PyTorch consistently when those libraries are installed. Use `derive_seed(42, stream_id)` when you need stable seeds for distributed ranks or other independent consumers. A seeded PyTorch `Generator` is available through `make_generator(42)` when PyTorch is installed.

## Learning-rate scheduling

`warmup_cosine_decay` provides a framework-agnostic learning-rate schedule with linear warmup followed by cosine decay. It returns plain floats and clamps steps after training to the configured minimum:

```python
from deeplearn_utils import warmup_cosine_decay

learning_rate = warmup_cosine_decay(
    step, warmup_steps=500, total_steps=10_000, peak_lr=3e-4, min_lr=1e-6
)
```

## Triangular cyclic learning-rate scheduling

`triangular_cyclic_lr` repeatedly raises the rate from `base_lr` to `max_lr` and lowers it back with a linear triangular waveform. Unlike `one_cycle_lr`, it can run indefinitely for streaming or repeated-epoch training:

```python
from deeplearn_utils import triangular_cyclic_lr

learning_rate = triangular_cyclic_lr(step, cycle_steps=2_000, base_lr=1e-5, max_lr=1e-3)
```

## One-cycle learning-rate scheduling

`one_cycle_lr` raises the learning rate from `base_lr` to `max_lr` and then applies cosine decay to `final_lr`, which is useful for short training runs and super-convergence experiments:

```python
from deeplearn_utils import one_cycle_lr

learning_rate = one_cycle_lr(
    step, total_steps=10_000, base_lr=1e-5, max_lr=3e-4, final_lr=1e-6
)
```

## Dataset splitting

`stratified_kfold` creates reproducible cross-validation folds while preserving class proportions in each validation set:

```python
from deeplearn_utils import stratified_kfold

for train_indices, validation_indices in stratified_kfold(labels, folds=5, seed=42):
    train_model(train_indices, validation_indices)
```


`stratified_split` creates reproducible train and validation indices while preserving class representation. It keeps singleton classes in training rather than creating an unusable validation-only sample:

```python
from deeplearn_utils import stratified_split

train_indices, validation_indices = stratified_split(labels, validation_fraction=0.2, seed=42)
```

`weighted_sample_indices` creates reproducible weighted dataset samples for
imbalanced training. Enable replacement for oversampling minority examples;
disable it when each selected item must be unique:

```python
from deeplearn_utils import weighted_sample_indices

indices = weighted_sample_indices(sample_weights, sample_count=len(labels), seed=42)
```

## Retrieval ranking metrics

`pairwise_hinge_ranking_loss` averages
`max(0, margin - positive_score + negative_score)` over every positive-negative
score pair without materializing the pairs. It computes a scalar Python float;
for differentiable training use the corresponding operation in your framework.
`best_f1_threshold` groups tied scores and returns the largest threshold at a tied
maximum. It uses `score >= threshold` to predict positive. Both take `O(n log n)`
time and `O(n)` memory.

```python
from deeplearn_utils import best_f1_threshold, pairwise_hinge_ranking_loss

scores = [0.9, 0.8, 0.4, 0.1]
labels = [1, 0, 1, 0]
assert abs(pairwise_hinge_ranking_loss(scores, labels) - 0.8) < 1e-12
assert best_f1_threshold(scores, labels) == (0.4, 0.8)
```

For embedding retrieval, `precision_at_k` measures the fraction of top-k results that are relevant, while `ndcg_at_k` rewards relevant results appearing earlier in the ranking. Both complement the existing recall, mean average precision, and mean reciprocal rank helpers:

```python
from deeplearn_utils import ndcg_at_k, precision_at_k

precision = precision_at_k(ranked_ids, relevant_ids, k=10)
ndcg = ndcg_at_k(ranked_ids, relevant_ids, k=10)
```

## Mean intersection-over-union

`mean_iou` reports the unweighted mean intersection-over-union across observed classes, with optional explicit labels for segmentation or validation batches where some classes are absent:

```python
from deeplearn_utils import mean_iou

score = mean_iou(target_labels, predicted_labels, labels=class_ids)
```

## Adaptive and classwise calibration

`adaptive_calibration_error` uses equal-count confidence bins, which is more
stable than fixed-width ECE when model confidences are concentrated. For
multiclass predictions, `classwise_calibration_error` reports one-vs-rest ECE
for each probability column:

```python
from deeplearn_utils import adaptive_calibration_error, classwise_calibration_error

ece = adaptive_calibration_error(correct, confidences, n_bins=10)
per_class = classwise_calibration_error(labels, probability_rows, n_bins=10)
```

## Probability calibration

`brier_score` and `brier_score_batch` measure squared probability error for multiclass predictions. Lower scores indicate better probabilistic forecasts, and soft targets are supported alongside the existing expected calibration error helper:

```python
from deeplearn_utils import brier_score

score = brier_score(target_distribution, predicted_probabilities)
```

## RAdam optimizer

`RAdam` rectifies the adaptive variance estimate during early updates, reducing the need for a warmup workaround while retaining Adam-style momentum:

```python
from deeplearn_utils import RAdam

optimizer = RAdam(learning_rate=1e-3)
parameters = optimizer.step(parameters, gradients)
```

## Lion optimizer

`Lion` uses sign-based momentum updates with decoupled weight decay, providing a compact optimizer option for memory-conscious training:

```python
from deeplearn_utils import Lion

optimizer = Lion(learning_rate=1e-4, weight_decay=1e-2)
parameters = optimizer.step(parameters, gradients)
```

## NAdam optimizer

`NAdam` combines Adam's adaptive second-moment scaling with a bias-corrected Nesterov first-moment direction. It is useful when a training loop benefits from look-ahead momentum without requiring a separate optimizer wrapper:

```python
from deeplearn_utils import NAdam

optimizer = NAdam(learning_rate=1e-3, weight_decay=1e-4)
parameters = optimizer.step(parameters, gradients)
```

## Sharpness-Aware Minimization optimizer

`SAM` performs a first update in a small gradient-aligned neighborhood, then applies the second-pass gradient at the original parameters. This two-step optimizer can reduce sensitivity to sharp minima; `adaptive=True` scales the perturbation by parameter magnitude:

```python
from deeplearn_utils import SAM

optimizer = SAM(learning_rate=1e-2, rho=0.05)
perturbed = optimizer.first_step(parameters, gradients)
second_gradients = loss_and_gradients(perturbed)
parameters = optimizer.second_step(perturbed, second_gradients)
```

## Multi-head attention

`multi_head_attention` splits query/key/value feature dimensions across independent heads, applies the existing stable attention routine, and concatenates each head's output:

```python
from deeplearn_utils import multi_head_attention

output, weights = multi_head_attention(queries, keys, values, heads=4, mask=mask)
```

## Gradient reversal

`gradient_reversal` exposes the backward operation of a gradient-reversal layer: it multiplies gradients by `-coefficient` while leaving the forward representation unchanged. This is useful for domain-adversarial neural networks and framework-backed custom training loops:

```python
from deeplearn_utils import gradient_reversal

reversed_gradients = gradient_reversal(domain_gradients, coefficient=1.0)
```

## Gradient centralization

`centralize_gradients` subtracts the mean from each gradient vector without mutating the input, providing a lightweight optimization-stability step before clipping or applying an optimizer:

```python
from deeplearn_utils import centralize_gradients

gradients = centralize_gradients(gradients)
```

## Multiclass focal loss from logits

`multiclass_focal_loss_with_logits` computes focal loss directly from unnormalized logits using a stable log-sum-exp calculation, avoiding a separate softmax in training code:

```python
from deeplearn_utils import multiclass_focal_loss_with_logits

loss = multiclass_focal_loss_with_logits(labels, logits, gamma=2.0)
```

`balanced_softmax_loss` adjusts the logit normalizer with training-set class counts, which is useful for long-tailed classification without explicitly resampling the batch. The batch variant returns the mean over examples:

```python
from deeplearn_utils import balanced_softmax_loss_batch

loss = balanced_softmax_loss_batch(labels, logits, class_counts=[1200, 240, 30])
```

For an alternative that keeps the ordinary softmax normalization, use
`class_balanced_focal_loss_batch`. It weights each class by its effective sample
count and then applies focal modulation to emphasize difficult examples:

```python
from deeplearn_utils import class_balanced_focal_loss_batch

loss = class_balanced_focal_loss_batch(
    labels, logits, class_counts=[1200, 240, 30], beta=0.9999, gamma=2.0
)
```

## Retrieval hit rate

`hit_rate_at_k` reports the fraction of queries with at least one relevant result in the first `k` positions, which is useful when a search result needs only one successful match:

```python
from deeplearn_utils import hit_rate_at_k

score = hit_rate_at_k(ranked_results, relevant_items, k=10)
```

## Cosine embedding loss

`cosine_embedding_loss` trains paired embeddings with cosine similarity: similar pairs approach one, while dissimilar pairs are penalized only above the configured margin.

```python
from deeplearn_utils import cosine_embedding_loss

loss = cosine_embedding_loss(left_embeddings, right_embeddings, labels, margin=0.2)
```

## Sparse focal loss

`sparse_focal_loss` downweights easy examples with `gamma` and supports scalar class weighting through `alpha`, making it useful for imbalanced classification:

```python
from deeplearn_utils import sparse_focal_loss

loss = sparse_focal_loss(probabilities, target_class, gamma=2.0)
```

## Sparse probability transforms

`gumbel_softmax` samples a differentiable categorical distribution by adding Gumbel noise to logits before temperature-scaled softmax. Use `hard=True` for a one-hot sample and `seed` for reproducible experiments; `gumbel_softmax_batch` applies the same behavior row-wise:

```python
from deeplearn_utils import gumbel_softmax

sample = gumbel_softmax(logits, temperature=0.7, hard=True, seed=42)
```


`sparsemax` projects logits onto the probability simplex and assigns exact zero probability to low-scoring classes, which is useful for sparse attention and interpretable outputs:

```python
from deeplearn_utils import sparsemax

probabilities = sparsemax(logits)
```

## Logit cross-entropy

`categorical_cross_entropy_with_logits` computes soft-target cross-entropy directly from logits using log-sum-exp stabilization, avoiding a separate softmax in training code:

```python
from deeplearn_utils import categorical_cross_entropy_with_logits

loss = categorical_cross_entropy_with_logits(target_distribution, logits)
```

For mini-batch training, `categorical_cross_entropy_with_logits_batch` averages
stable soft-target losses without materializing probabilities. When targets
are integer class IDs, use `sparse_cross_entropy_with_logits_batch` to avoid
one-hot allocation:

```python
from deeplearn_utils import sparse_cross_entropy_with_logits_batch

loss = sparse_cross_entropy_with_logits_batch(logit_rows, class_ids)
```

`binary_focal_loss_with_logits` computes class-balanced focal loss directly from raw logits, avoiding an explicit sigmoid and preserving stability for extreme values. Its batch alias accepts the same labels and logits:

```python
from deeplearn_utils import binary_focal_loss_with_logits

loss = binary_focal_loss_with_logits(labels, logits, gamma=2.0, alpha=0.25)
```

`binary_cross_entropy_with_logits` computes binary cross-entropy from raw logits with the stable softplus identity, avoiding an explicit sigmoid and probability clipping. Use the batch variant for mean loss over binary targets:

```python
from deeplearn_utils import binary_cross_entropy_with_logits_batch

loss = binary_cross_entropy_with_logits_batch(labels, logits)
```

## Label-smoothed cross-entropy from logits

`label_smoothed_cross_entropy_with_logits` combines integer class targets with uniform label smoothing and computes the loss directly from logits using stable `log_softmax`. This avoids constructing a separate target distribution while discouraging overconfident predictions:

```python
from deeplearn_utils import label_smoothed_cross_entropy_with_logits

loss = label_smoothed_cross_entropy_with_logits(logits, target=2, smoothing=0.1)
```

Use `label_smoothed_cross_entropy_with_logits_batch` to average the same objective across a mini-batch.

## Kullback–Leibler divergence

`kl_divergence` measures how far a predicted probability distribution is from a soft target distribution, making it useful for knowledge distillation and distribution matching:

```python
from deeplearn_utils import kl_divergence

loss = kl_divergence(teacher_probabilities, student_probabilities)
```

For a symmetric and bounded alternative, `jensen_shannon_divergence` compares both
distributions to their midpoint. It is useful for measuring ensemble disagreement
without making either model the designated reference:

```python
from deeplearn_utils import jensen_shannon_divergence

disagreement = jensen_shannon_divergence(model_a_probabilities, model_b_probabilities)
```

## Classification losses

`categorical_cross_entropy` and `categorical_cross_entropy_batch` evaluate normalized hard or soft target distributions with stable probability clipping. They work directly with the output of `label_smoothed_targets`:

```python
from deeplearn_utils import categorical_cross_entropy

loss = categorical_cross_entropy(soft_target, predicted_probabilities)
```

## Quantile regression

`quantile_loss` implements pinball loss for probabilistic regression. It
penalizes under- and over-predictions asymmetrically, while
`quantile_loss_batch` supports both one quantile and multiple quantile outputs:

```python
from deeplearn_utils import quantile_loss_batch

loss = quantile_loss_batch(targets, predicted_quantiles, quantile=[0.1, 0.5, 0.9])
```

## Label smoothing

`label_smoothed_targets` converts integer class labels into probability distributions for soft-target losses. It is framework-agnostic and keeps the target distribution normalized:

```python
from deeplearn_utils import label_smoothed_targets

soft_targets = label_smoothed_targets(labels, class_count=10, smoothing=0.1)
```

## Smooth activations

`mish` provides a smooth, non-monotonic activation, while `mish_derivative` exposes its analytical derivative for framework-agnostic experiments. Both use the stable softplus implementation internally:

```python
from deeplearn_utils import mish

hidden = mish(pre_activation)
```

## Group normalization

`group_norm` normalizes contiguous feature groups independently within each sample, making it useful for convolutional features and small batches where batch statistics are unstable:

```python
from deeplearn_utils import group_norm

normalized = group_norm(features, groups=4)
```

`weight_standardize` standardizes each filter or output-unit row before a
linear or convolutional layer, improving conditioning without using batch
statistics:

```python
from deeplearn_utils import weight_standardize

normalized_weights = weight_standardize(weights)
```

## Gradient accumulation

`GradientAccumulator` combines gradients from multiple micro-batches and returns a sample-weighted mean, allowing larger effective batches when device memory is limited:

```python
from deeplearn_utils import GradientAccumulator

accumulator = GradientAccumulator()
for gradients, sample_count in micro_batches:
    accumulator.add(gradients, weight=sample_count)
optimizer.step(parameters, accumulator.value())
```

`clip_by_value` clamps individual gradient coordinates and reports how many
values changed, complementing uniform global-norm clipping when a few outliers
would otherwise dominate an update:

```python
from deeplearn_utils import clip_by_value

safe_gradients, clipped_count = clip_by_value(gradients, -1.0, 1.0)
```

## Exponential moving average of parameters

`ParameterEMA` tracks smoothed model parameters for more stable evaluation or checkpointing after noisy updates:

```python
from deeplearn_utils import ParameterEMA

ema = ParameterEMA(decay=0.999)
smoothed_parameters = ema.update(parameters)
```

## Regression ensemble uncertainty

`ensemble_regression_mean` and `ensemble_regression_variance` summarize
per-sample predictions from an ensemble or repeated stochastic forward passes.
Use `unbiased=True` when estimating sample variance from a finite set of
members:

```python
from deeplearn_utils import ensemble_regression_mean, ensemble_regression_variance

mean = ensemble_regression_mean(member_predictions)
variance = ensemble_regression_variance(member_predictions)
```

## Stochastic weight averaging

`StochasticWeightAverage` maintains an incremental arithmetic mean of parameter snapshots. Update it after selected late-training epochs, then evaluate or checkpoint the averaged parameters to reduce sensitivity to a single noisy endpoint:

```python
from deeplearn_utils import StochasticWeightAverage

swa = StochasticWeightAverage()
for epoch in range(start_epoch, total_epochs):
    train_one_epoch(model, data)
    if epoch >= averaging_start:
        averaged_parameters = swa.update(model.parameters)
model.load_parameters(swa.value())
```

Unlike `ParameterEMA`, SWA gives every selected snapshot equal weight and exposes the number of snapshots through `count`.

## AdaGrad optimizer

`AdaGrad` accumulates squared gradients and automatically reduces the step size for parameters that receive frequent updates, which can be useful for sparse features:

```python
from deeplearn_utils import AdaGrad

optimizer = AdaGrad(learning_rate=1e-2)
parameters = optimizer.step(parameters, gradients)
```

## RMSprop optimizer

`RMSprop` provides a stateful adaptive update with optional momentum, centered variance estimates, and weight decay for training loops that need an alternative to SGD or Adam:

```python
from deeplearn_utils import RMSprop

optimizer = RMSprop(learning_rate=1e-2, centered=True)
parameters = optimizer.step(parameters, gradients)
```

## Structured group regularization

`group_lasso_penalty` sums the L2 norm of each parameter group, encouraging entire groups such as convolution channels or attention heads to become sparse:

```python
from deeplearn_utils import group_lasso_penalty

penalty = group_lasso_penalty(channel_weights, coefficient=0.01)
```

## Multi-label macro F1

`multilabel_macro_f1` averages F1 independently across labels, preventing frequent labels from dominating evaluation on imbalanced multi-label datasets:

```python
from deeplearn_utils import multilabel_macro_f1

score = multilabel_macro_f1(predictions, targets)
```

## Rotary position encoding

`rotate_sequence` applies rotary position embeddings to every row in a query or key sequence, preserving vector norms and supporting cached decoding through `offset`:

```python
from deeplearn_utils import rotate_sequence

rotated_keys = rotate_sequence(key_states, offset=cache_length)
```

## Top-k pooling

`top_k_pool` averages the strongest `k` rows independently for each feature, retaining concentrated evidence while reducing sensitivity to one noisy activation:

```python
from deeplearn_utils import top_k_pool

pooled = top_k_pool(instance_embeddings, k=3, mask=valid_instances)
```

## Sequence padding masks

`lengths_to_padding_mask` converts valid sequence lengths into boolean masks where padded positions are `True`, with support for both left and right padding:

```python
from deeplearn_utils import lengths_to_padding_mask

mask = lengths_to_padding_mask([5, 3, 4], max_length=5)
```

## Bootstrap metric intervals

`bootstrap_mean_interval` estimates a metric mean and a percentile confidence interval without adding a numerical dependency. A fixed seed makes experiment reports reproducible:

```python
from deeplearn_utils import bootstrap_mean_interval

mean, lower, upper = bootstrap_mean_interval(validation_scores, seed=42)
```

## Barlow Twins redundancy reduction

`barlow_twins_loss` compares two augmented views of a batch. It drives the cross-correlation matrix toward the identity, preserving aligned features while penalizing redundant dimensions through `redundancy_weight`:

```python
from deeplearn_utils import barlow_twins_loss

loss = barlow_twins_loss(view_one_embeddings, view_two_embeddings, redundancy_weight=0.005)
```

## VICReg representation learning

`vicreg_loss` combines three complementary terms for two augmented views: mean-squared
invariance between paired embeddings, a variance hinge that prevents collapsed features,
and an off-diagonal covariance penalty that reduces redundancy. It works directly with
rectangular Python lists:

```python
from deeplearn_utils import vicreg_loss

loss = vicreg_loss(view_one_embeddings, view_two_embeddings, variance_target=1.0)
```

## Supervised contrastive learning

`supervised_contrastive_loss` uses same-label embeddings as positive pairs and all other examples as negatives, making it suitable for representation learning with multiple labeled views per class:

```python
from deeplearn_utils import supervised_contrastive_loss

loss = supervised_contrastive_loss(embeddings, labels, temperature=0.1)
```

## Selective prediction

`risk_coverage_curve` evaluates confidence-based abstention by returning coverage and error-risk points after retaining the most confident predictions first:

```python
from deeplearn_utils import risk_coverage_curve

curve = risk_coverage_curve(confidences, correct_predictions)
```

## Class-balanced training weights

`class_balanced_weights` creates per-sample weights from inverse class frequency and normalizes them to mean one. The `power` parameter lets a training loop use partial correction instead of fully compensating for imbalance:

```python
from deeplearn_utils import class_balanced_weights

weights = class_balanced_weights(labels, power=1.0)
```

## Gradient clipping

`clip_by_global_norm` rescales a batch of gradient vectors uniformly when their combined L2 norm exceeds a limit, helping stabilize recurrent and transformer training:

```python
from deeplearn_utils import clip_by_global_norm

clipped_gradients, original_norm = clip_by_global_norm(gradients, max_norm=1.0)
```

## Segmentation losses

`binary_dice_bce_loss` combines pixel-wise binary cross-entropy with soft Dice loss. The `bce_weight` parameter balances probability calibration against overlap quality, while the batch variant averages each flattened mask equally:

```python
from deeplearn_utils import binary_dice_bce_loss_batch

loss = binary_dice_bce_loss_batch(masks, predicted_masks, bce_weight=0.5)
```


`tversky_loss` extends Dice-style overlap losses with separate weights for false positives and false negatives, which is useful for imbalanced foreground segmentation:

```python
from deeplearn_utils import tversky_loss

loss = tversky_loss(mask, predicted_mask, alpha=0.3, beta=0.7)
```

`multiclass_dice_loss` evaluates soft Dice overlap for integer-labeled multiclass masks without requiring one-hot targets. It can exclude background and apply per-class weights to emphasize rare foreground classes:

```python
from deeplearn_utils import multiclass_dice_loss

loss = multiclass_dice_loss(labels, probability_rows, include_background=False, class_weights=[0.2, 0.8])
```

`multiclass_dice_loss_batch` scores each flattened mask independently before averaging, so larger images do not receive more weight just because they contain more pixels:

```python
from deeplearn_utils import multiclass_dice_loss_batch

loss = multiclass_dice_loss_batch(batch_labels, batch_probability_rows)
```

`multiclass_lovasz_softmax_loss` is an IoU-oriented surrogate for multiclass segmentation. It sorts per-class probability errors by magnitude and weights them with the discrete Jaccard gradient; pass `classes` to evaluate an explicit class set:

```python
from deeplearn_utils import multiclass_lovasz_softmax_loss

loss = multiclass_lovasz_softmax_loss(labels, probability_rows, classes=[1, 2])
```

`focal_tversky_loss` raises the Tversky error to a configurable `gamma`, focusing optimization on poorly predicted foreground masks while retaining separate false-positive and false-negative weights. The batch variant averages flattened-mask losses:

```python
from deeplearn_utils import focal_tversky_loss_batch

loss = focal_tversky_loss_batch(masks, predicted_masks, alpha=0.3, beta=0.7, gamma=1.33)
```

`lovasz_hinge_loss` is an IoU/Jaccard-oriented surrogate for binary
segmentation. It consumes raw logits directly and complements Dice or
Tversky losses when the evaluation metric is mask overlap:

```python
from deeplearn_utils import lovasz_hinge_loss

loss = lovasz_hinge_loss(mask, predicted_logits)
```

## Regression losses

`pseudo_huber_loss` is a smooth robust regression objective: it behaves quadratically near zero error and approximately linearly for large errors, while remaining differentiable at the transition. The batch variant averages aligned examples:

```python
from deeplearn_utils import pseudo_huber_loss_batch

loss = pseudo_huber_loss_batch(targets, predictions, delta=1.0)
```


`huber_loss` combines a quadratic penalty for small errors with a linear penalty for large errors, making it useful when regression data contains outliers. `huber_loss_batch` returns the mean over a batch:

```python
from deeplearn_utils import huber_loss_batch

loss = huber_loss_batch(targets, predictions, delta=1.0)
```

## Regression metrics

The package also provides dependency-free `mean_absolute_error`, `mean_squared_error`, and `r2_score` helpers for regression models. Constant targets are handled explicitly so evaluation does not emit an undefined result:

```python
from deeplearn_utils import mean_squared_error, r2_score

mse = mean_squared_error(targets, predictions)
r2 = r2_score(targets, predictions)
```

`masked_mean_squared_error` and `masked_mean_absolute_error` accept a boolean `valid_mask`, which is useful for padded sequences or targets with missing positions. Only entries marked `True` contribute to the average:

```python
from deeplearn_utils import masked_mean_squared_error

loss = masked_mean_squared_error(targets, predictions, valid_mask)
```

`masked_huber_loss` uses the same mask while limiting the influence of large residuals with `delta`.

## Classification metrics

The dependency-free metrics module provides `accuracy`, `balanced_accuracy`, `cohen_kappa`, `confusion_matrix`, `precision_recall_f1`, `macro_f1`, `matthews_correlation`, and `top_k_accuracy`. They accept ordinary Python sequences, validate shapes and labels, and return JSON-friendly values for experiment reports. `balanced_accuracy` weights each observed class equally, which is useful for imbalanced validation sets.

```python
from deeplearn_utils import cohen_kappa, macro_f1, matthews_correlation, top_k_accuracy
f1 = macro_f1([0, 1, 1], [0, 1, 0])
mcc = matthews_correlation([0, 1, 1], [0, 1, 0])
kappa = cohen_kappa([0, 1, 2], [0, 1, 1], weights="quadratic")
top1 = top_k_accuracy([0, 1], [[0.8, 0.2], [0.4, 0.6]])
```


For neural classifiers whose confidence scores may be overconfident, `expected_calibration_error` measures the confidence-versus-accuracy gap across equal-width probability bins:

```python
from deeplearn_utils import expected_calibration_error

ece = expected_calibration_error(correct, confidences, n_bins=10)
```

## Training loop helpers

`batch_indices` and `iter_minibatches` create reproducible mini-batches without changing the process-wide random generator. `RunningAverage` tracks sample-weighted epoch losses, while `EarlyStopping` monitors validation loss or score and exposes checkpoint-friendly state:

```python
from deeplearn_utils import EarlyStopping, iter_minibatches

stopper = EarlyStopping(patience=3, mode="min")
for features, targets in iter_minibatches(x_train, y_train, 32, shuffle=True, seed=42):
    train_step(features, targets)
if stopper.update(validation_loss):
    print("stop training")
```

## Experiment history

`MetricHistory` records epoch metrics, finds the best loss or score, and serializes cleanly to JSON for checkpoints and experiment artifacts. Missing metrics are represented as `None`, so validation can be logged less frequently than training:

```python
from deeplearn_utils import MetricHistory

history = MetricHistory()
history.add(0, {"loss": 1.2, "accuracy": 0.42})
history.add(1, {"loss": 0.9, "accuracy": 0.61})
best = history.best("loss", mode="min")
checkpoint_metadata = history.to_json(indent=2)
```

## Feature preprocessing

`StandardScaler` and `MinMaxScaler` provide dependency-free, leakage-safe feature transforms. Fit them only on the training split, then reuse the fitted object for validation and test data; constant columns are handled without division errors and both scalers support inverse transforms:

```python
from deeplearn_utils import StandardScaler

scaler = StandardScaler().fit(train_features)
train_scaled = scaler.transform(train_features)
validation_scaled = scaler.transform(validation_features)
```

## Data augmentation

The dependency-free augmentation helpers support reproducible Gaussian noise, feature dropout, and MixUp for numeric batches. `mixup` returns target pairs and interpolation weights so callers can build hard or soft labels in their chosen framework:

```python
from deeplearn_utils import compose_augmentations, mixup

augmented = compose_augmentations(features, noise_stddev=0.01, dropout_probability=0.1, seed=42)
mixed_features, mixed_targets = mixup(features, labels, alpha=0.2, seed=42)
```

`cutmix_features` replaces a contiguous feature span with a shuffled partner's span and returns the retained-feature weight with each target pair:

```python
from deeplearn_utils import cutmix_features

mixed_features, mixed_targets = cutmix_features(features, labels, alpha=1.0, seed=42)
```

## Cross-validation

`kfold_indices` yields complementary train/validation indices, while `stratified_kfold_indices` distributes each class across folds as evenly as possible. Both support deterministic shuffling and keep the original dataset untouched:

```python
from deeplearn_utils import stratified_kfold_indices

for train_indices, validation_indices in stratified_kfold_indices(labels, folds=5, seed=42):
    train_model(train_indices)
    evaluate_model(validation_indices)
```

## Probability utilities

`softmax`, `log_softmax`, and `sigmoid` use numerically stable formulas for converting model logits to probabilities. `categorical_entropy` measures predictive uncertainty, while `binary_cross_entropy` safely clips extreme probabilities:

```python
from deeplearn_utils import categorical_entropy, softmax

probabilities = softmax(logits)
uncertainty = categorical_entropy(probabilities)
```

## Binary decision thresholds

`best_threshold` selects a validation threshold for F1, balanced accuracy, or Youden's J statistic. This is useful when a neural classifier's default `0.5` cutoff is not appropriate for an imbalanced or cost-sensitive task:

```python
from deeplearn_utils import best_threshold, binary_predictions

result = best_threshold(validation_probabilities, validation_labels, objective="f1")
predictions = binary_predictions(test_probabilities, result.threshold)
```

## Embedding retrieval

For representation-learning and nearest-neighbor experiments, the package provides cosine similarity, pairwise similarity matrices, stable ranking, recall@k, mean reciprocal rank, and mean average precision:

```python
from deeplearn_utils import mean_reciprocal_rank, similarity_matrix

scores = similarity_matrix(query_embeddings, candidate_embeddings)
retrieval_mrr = mean_reciprocal_rank(ranked_candidate_ids, relevant_candidate_ids)
```

## Training losses

The package includes framework-agnostic `binary_focal_loss` and `multiclass_focal_loss` helpers for imbalanced classification, plus `dice_coefficient` and `dice_loss` for soft binary-mask overlap. All accept ordinary Python sequences and clip probability boundaries safely:

```python
from deeplearn_utils import binary_focal_loss, dice_loss

classification_loss = binary_focal_loss(labels, positive_probabilities, gamma=2.0)
segmentation_loss = dice_loss(mask, predicted_probabilities)
```

For mini-batches of flattened binary masks, `dice_loss_batch` averages each mask's loss independently:

```python
from deeplearn_utils import dice_loss_batch

segmentation_loss = dice_loss_batch(masks, predicted_masks)
```

## Probability calibration

`TemperatureScaler` fits one positive temperature on validation logits by minimizing negative log likelihood. Use it to soften overconfident neural-network probabilities without changing the predicted class; `reliability_bins` provides a compact calibration summary:

```python
from deeplearn_utils import TemperatureScaler, reliability_bins

scaler = TemperatureScaler().fit(validation_logits, validation_labels)
test_probabilities = scaler.transform(test_logits)
bins = reliability_bins(test_logits, test_labels, bins=10)
```

## Ensemble uncertainty

For ensembles or Monte Carlo dropout, `ensemble_mean` aggregates class probabilities, while `predictive_entropy`, `mutual_information`, and `variation_ratio` quantify total uncertainty, disagreement, and vote instability:

```python
from deeplearn_utils import summarize_ensemble

summaries = summarize_ensemble(member_probabilities)
for summary in summaries:
    print(summary.predictive_entropy, summary.mutual_information)
```

## Prototypical few-shot loss

`prototypical_loss` builds one prototype per support-set class and scores query examples by negative distance to those prototypes. It trains few-shot embeddings without adding a classifier head:

```python
from deeplearn_utils import prototypical_loss

loss = prototypical_loss(support_embeddings, support_labels, query_embeddings, query_labels)
```

## Sinkhorn soft matching

`sinkhorn_normalize` converts a similarity matrix into an approximately balanced transport plan by alternating row and column scaling. It is useful for soft assignment, optimal-transport losses, and self-supervised alignment:

```python
from deeplearn_utils import sinkhorn_normalize

plan = sinkhorn_normalize(similarity_scores, temperature=0.1, iterations=50)
```

## Metric learning

For embedding models, `contrastive_loss` and `triplet_margin_loss` provide pairwise and triplet objectives. `batch_hard_triplet_loss` mines the hardest valid positive and negative in a batch, while `pairwise_distance_matrix` is useful for diagnostics. `info_nce_loss` treats aligned query/key rows as positives and the other rows in the batch as negatives; its default symmetric mode trains both retrieval directions:

```python
from deeplearn_utils import batch_hard_triplet_loss

loss = batch_hard_triplet_loss(embeddings, labels, margin=1.0)
```

```python
from deeplearn_utils import info_nce_loss

loss = info_nce_loss(query_embeddings, key_embeddings, temperature=0.07)
```

## Sequence preparation

For recurrent and transformer models, `sliding_windows` creates leakage-safe history/forecast pairs, `temporal_split` preserves chronological order, `pad_sequences` handles variable-length batches, and `causal_mask` creates autoregressive attention masks:

```python
from deeplearn_utils import causal_mask, sliding_windows

windows = sliding_windows(sensor_values, window_size=32, horizon=8)
mask = causal_mask(32)
```

## Parameter regularization

`l1_penalty`, `l2_penalty`, and `elastic_net_penalty` compute framework-independent penalties over nested parameter values. `weight_decay_update` applies decoupled decay, while `clip_vector_norm` constrains a flat gradient or parameter vector:

```python
from deeplearn_utils import l2_penalty, weight_decay_update

regularization = l2_penalty(layer_weights, coefficient=1e-4)
updated = weight_decay_update(parameters, gradients, learning_rate=1e-3, decay=1e-2)
```

`gradient_penalty` averages the squared deviation between each supplied gradient vector's L2 norm and a target norm. It is useful for WGAN-GP, R1-style regularization, and Lipschitz diagnostics:

```python
from deeplearn_utils import gradient_penalty

penalty = gradient_penalty(interpolated_input_gradients, target_norm=1.0, coefficient=10.0)
```

`orthogonal_penalty` minimizes the squared Frobenius distance between `W Wᵀ` and the identity matrix, discouraging correlated output filters or attention heads:

```python
from deeplearn_utils import orthogonal_penalty

penalty = orthogonal_penalty(output_weights, coefficient=1e-3)
```

## Optimizer updates

The dependency-free `SGD` and `Adam` classes expose stateful `step` methods for educational loops, custom parameter containers, and optimizer debugging. They support momentum, Nesterov updates, bias correction, and decoupled weight decay:

```python
from deeplearn_utils import Adam

optimizer = Adam(learning_rate=1e-3, weight_decay=1e-4)
parameters = optimizer.step(parameters, gradients)
```

`Lookahead` wraps any compatible optimizer and periodically interpolates fast
weights toward a slower copy, which can reduce update variance without
changing the wrapped optimizer:

```python
from deeplearn_utils import Adam, Lookahead

optimizer = Lookahead(Adam(learning_rate=1e-3), alpha=0.5, sync_period=5)
parameters = optimizer.step(parameters, gradients)
```

All built-in optimizers expose `state_dict()` and `load_state_dict()` for
checkpointing momentum, moments, and hyperparameters during interrupted
experiments:

```python
checkpoint = optimizer.state_dict()
optimizer.load_state_dict(checkpoint)
```

## Development

## Normalization

`layer_norm`, `rms_norm`, and `batch_norm` provide dependency-free feature normalization for small neural-network experiments. `RunningBatchNorm` tracks moving statistics for applying batch normalization to later batches:

```python
from deeplearn_utils import RunningBatchNorm, layer_norm

normalized = layer_norm(hidden_states)
normalizer = RunningBatchNorm(features=hidden_size)
normalizer.update(training_batch)
inference_batch = normalizer.transform(test_batch)
```

## Attention

`scaled_dot_product_attention` implements numerically stable attention with boolean masks and fully masked-row handling. `causal_attention_mask` creates autoregressive masks, and `attention_pool` provides a compact first-query pooling helper:

```python
from deeplearn_utils import causal_attention_mask, scaled_dot_product_attention

output, weights = scaled_dot_product_attention(queries, keys, values, mask=causal_attention_mask(sequence_length))
```

## Activation functions

The package includes stable `relu`, `leaky_relu`, `sigmoid`, `silu`, `gelu`, and `softplus` implementations. ReLU, leaky ReLU, and SiLU also expose elementwise derivatives for educational backpropagation experiments:

```python
from deeplearn_utils import gelu, silu

hidden = gelu(pre_activation)
gated = silu(pre_activation)
```

`swiglu` multiplies a value branch by the SiLU-transformed gate branch. `swiglu_split` accepts one concatenated vector and splits it into equal gate and value halves, matching common Transformer feed-forward projections:

```python
from deeplearn_utils import swiglu_split

hidden = swiglu_split(concatenated_projection)
```

## Pooling and masked reductions

`mean_pool`, `sum_pool`, `max_pool`, `min_pool`, and stable `logsumexp_pool` reduce sequence features while honoring boolean padding masks. `masked_softmax` is useful for attention weights when some positions must be ignored:

```python
from deeplearn_utils import masked_softmax, mean_pool

summary = mean_pool(sequence_features, mask=valid_positions)
weights = masked_softmax(scores, mask=valid_positions)
```

## Stochastic regularization

`dropout` applies reproducible inverted elementwise dropout, `feature_dropout` removes whole feature columns consistently across a batch, and `stochastic_depth` randomly drops residual branches. `stochastic_depth_batch` makes an independent residual-branch decision for every sample in a batch, which avoids applying one sample's depth decision to the whole mini-batch. Pass `training=False` for deterministic evaluation behavior:

```python
from deeplearn_utils import dropout, stochastic_depth, stochastic_depth_batch

hidden = dropout(hidden, rate=0.1, seed=42, training=is_training)
output = stochastic_depth(residual, shortcut, drop_rate=0.2, seed=42, training=is_training)
batch_output = stochastic_depth_batch(residual_batch, shortcut_batch, drop_rate=0.2, seed=42, training=is_training)
```

`dropblock1d` removes contiguous blocks from sequence or flattened features, which regularizes local patterns more strongly than independent dropout while preserving each row's expected scale:

```python
from deeplearn_utils import dropblock1d

regularized = dropblock1d(sequence_features, block_size=3, drop_rate=0.1, seed=42, training=is_training)
```

## Logit sampling

`sample_logits` performs seeded temperature sampling for classification outputs. `top_k_filter` and `nucleus_filter` support constrained generation, while `top_p_sample` combines nucleus filtering with sampling:

```python
from deeplearn_utils import top_p_sample

token_id = top_p_sample(next_token_logits, probability=0.9, temperature=0.8, seed=42)
```

## Knowledge distillation

`soft_targets` converts teacher logits into temperature-softened targets. `distillation_kl` measures teacher-to-student divergence, and `distillation_loss` blends it with hard-label cross entropy using `alpha`:

```python
from deeplearn_utils import distillation_loss

loss = distillation_loss(student_logits, teacher_logits, labels, temperature=2.0, alpha=0.7)
```

## Positional representations

`sinusoidal_encoding` creates the original Transformer sine/cosine features, while `learned_position_lookup` gathers trainable position rows. `rotary_frequencies` and `rotate_pair` provide a compact RoPE primitive for even-dimensional vectors:

```python
from deeplearn_utils import add_position_encoding, sinusoidal_encoding

positions = sinusoidal_encoding(sequence_length, hidden_size)
encoded = add_position_encoding(hidden_states, positions)
```

## Multi-label metrics

For independent multi-label outputs, `threshold_predictions` converts probabilities into indicator rows. The package also provides Hamming loss, exact subset accuracy, sample/label Jaccard, and micro F1:

```python
from deeplearn_utils import hamming_loss, micro_f1, threshold_predictions

predicted = threshold_predictions(probabilities, threshold=0.4)
score = micro_f1(predicted, target_indicators)
```

`asymmetric_multilabel_loss` is a training objective for imbalanced multi-label outputs. It clips easy negative probabilities and applies separate focusing powers to positive and negative labels:

```python
from deeplearn_utils import asymmetric_multilabel_loss

loss = asymmetric_multilabel_loss(target_indicators, probabilities, gamma_negative=4.0)
```

Run the test suite with:

```bash
python -m pytest
```

## Sparse probability diagnostics

For Sparsemax-style outputs, `sparse_cross_entropy`, `sparse_entropy`, `support_size`, `top_probability`, and `top_k_mass` expose compact loss and confidence diagnostics. `sparse_brier_score` complements the existing multiclass calibration tools:

```python
from deeplearn_utils import sparse_cross_entropy, support_size

loss = sparse_cross_entropy(sparse_probabilities, target_class)
active_classes = support_size(sparse_probabilities)
```


## Additional learning-rate schedules

The package also provides `polynomial_decay`, Transformer-style `inverse_sqrt_decay`, and `cosine_restart` schedules. Each returns a plain float and validates its step and rate parameters:

```python
from deeplearn_utils import cosine_restart

learning_rate = cosine_restart(step, first_period=1_000, peak_lr=3e-4, min_lr=1e-6)
```

## Ranking metrics for binary models

For imbalanced binary classification, threshold-free metrics are often more informative than accuracy. `roc_auc` measures ranking quality, `average_precision` summarizes the precision-recall curve, and `best_f1_threshold` selects a validated operating point:

```python
from deeplearn_utils import average_precision, best_f1_threshold, roc_auc

auc = roc_auc(scores, labels)
ap = average_precision(scores, labels)
threshold, f1 = best_f1_threshold(scores, labels)
```
