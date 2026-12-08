# Part B — PyTorch cancellation-risk challenger

## Data and preprocessing

The network predicts the same positive class as Stage 2 (`cancelled = 1`) on the same `[data/train.csv](../data/train.csv)` and `[data/test.csv](../data/test.csv)` files. It reuses the fitted `features` and `preprocessor` steps from the Stage 2 cancellation pipeline, converts their dense transformed output to `float32`, and receives **30** input features. The Stage 2 transformer carries the training-only restaurant-frequency counts. This reproduces Stage 2 imputation, scaling, and one-hot categories instead of fitting a second preprocessing path.

The internal validation holdout is **20%** of the training set, split with stratification and `random_state=42`: fit rows **7,654**, validation rows **1,914**; cancellation counts are fit **501**, validation **125**. The preprocessor itself was fitted on the Stage 2 training rows; no test labels or test statistics are used to train or early-stop the network.

## Architecture and parameter count

`CancellationMLP(nn.Module)` has a 30-feature input, `Linear(30, 64) -> BatchNorm1d(64) -> ReLU -> Linear(64, 32) -> BatchNorm1d(32) -> ReLU -> Linear(32, 1)`. Batch normalization is before ReLU on both hidden layers and is absent on the output. Every linear weight uses Kaiming/He initialization; biases are initialized to zero. The output is a logit trained with `BCEWithLogitsLoss`, positive weight **14.2774** (negative/positive count in the fit subset), and Adam.

Parameter count by formula:

- Linear layers: `(30 * 64 + 64) + (64 * 32 + 32) + (32 * 1 + 1) = 4,097`.
- Batch-normalization scale and shift: `(64 + 64) + (32 + 32) = 192`.
- Formula total: **4,289**; `sum(p.numel() for p in model.parameters())`: **4,289**. The equality assertion passed.

## Training, scheduler, and checkpoint

Training uses a shuffled `DataLoader` with batch size **256** and this order for every batch: zero optimizer gradients, forward pass, weighted binary-cross-entropy loss, backward pass, Adam step. Validation runs in evaluation mode under `torch.no_grad()`. `ReduceLROnPlateau` monitors validation PR-AUC; early stopping monitors the same metric with patience **8** and a maximum of **60** epochs. The learning-rate column is read from `optimizer.param_groups[0]["lr"]` after the scheduler step.

Best validation PR-AUC was **0.2200** at epoch **11**. Training stopped at epoch **19**: early stopping triggered after 8 epochs without validation PR-AUC improvement.

| Epoch | Training BCE loss | Validation BCE loss | Validation PR-AUC | Learning rate (after scheduler) |
| --- | --- | --- | --- | --- |
| 1 | 1.40716 | 1.21775 | 0.1353 | 0.001 |
| 2 | 1.22068 | 1.16613 | 0.1879 | 0.001 |
| 3 | 1.15855 | 1.14740 | 0.2006 | 0.001 |
| 4 | 1.12136 | 1.13180 | 0.2066 | 0.001 |
| 5 | 1.08433 | 1.12148 | 0.2124 | 0.001 |
| 6 | 1.06075 | 1.12070 | 0.2131 | 0.001 |
| 7 | 1.03832 | 1.12207 | 0.2082 | 0.001 |
| 8 | 1.01609 | 1.12278 | 0.2172 | 0.001 |
| 9 | 1.00121 | 1.12386 | 0.2185 | 0.001 |
| 10 | 0.98354 | 1.12986 | 0.2148 | 0.001 |
| 11 | 0.96702 | 1.13418 | 0.2200 | 0.001 |
| 12 | 0.95332 | 1.13641 | 0.2163 | 0.001 |
| 13 | 0.94490 | 1.15229 | 0.2083 | 0.001 |
| 14 | 0.92763 | 1.15516 | 0.2108 | 0.0005 |
| 15 | 0.91027 | 1.16329 | 0.2052 | 0.0005 |
| 16 | 0.90140 | 1.16265 | 0.2115 | 0.0005 |
| 17 | 0.89586 | 1.17094 | 0.2076 | 0.00025 |
| 18 | 0.89076 | 1.17095 | 0.2091 | 0.00025 |
| 19 | 0.88139 | 1.17046 | 0.2116 | 0.00025 |

Best weights are saved in [`models/cancel_mlp.pt`](../models/cancel_mlp.pt), loaded into a freshly initialized model, and checked on the validation logits. The maximum absolute logit difference was **0.000e+00** (required <= 1e-6; assertion passed). Checkpoint size: **23,797 bytes**; SHA-256: `9371f54662c8582de0fa346d12fb6fdf31dc6fe6ee5bd104916d8c897587b3f7`.

## Same-threshold test comparison

Stage 2 selected threshold **0.10** by training out-of-fold expected cost; that fixed threshold is applied unchanged to both models. No threshold was tuned on the test set. Cost uses INR 120 per false negative and INR 15 per false positive, scaled per 1,000 test orders.

| Model | Test PR-AUC | Recall | Precision | Cost / 1,000 (INR) | Accuracy | TN / FP / FN / TP |
| --- | --- | --- | --- | --- | --- | --- |
| Stage 2 logistic regression | 0.1859 | 0.5032 | 0.1729 | 6283.44 | 0.8094 | 1857 / 378 / 78 / 79 |
| PyTorch MLP | 0.1730 | 0.9490 | 0.0681 | 13193.98 | 0.1438 | 195 / 2040 / 8 / 149 |

## Recommendation (under 150 words)

Keep the Stage 2 logistic regression at threshold 0.10: its test operating cost is INR 6283.44 per 1,000, versus 13193.98 for the MLP; test accuracy is 0.8094 versus 0.1438 and PR-AUC is 0.1859 versus 0.1730. The network does not earn production preference on this comparison; the linear model is also substantially easier to interpret and audit. Keep the MLP as a challenger until validation-period gains are consistent and its operating cost improves.
