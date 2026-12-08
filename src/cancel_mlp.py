import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.features import ROOT


DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
REPORT_PATH = ROOT / "reports" / "partB_neural_challenger.md"
STAGE2_MODEL_PATH = MODEL_DIR / "cancel_pipeline.joblib"
THRESHOLD_PATH = MODEL_DIR / "cancel_threshold.json"
CHECKPOINT_PATH = MODEL_DIR / "cancel_mlp.pt"
TARGET = "cancelled"
FALSE_NEGATIVE_COST = 120
FALSE_POSITIVE_COST = 15
SEED = 42
BATCH_SIZE = 256
MAX_EPOCHS = 60
EARLY_STOPPING_PATIENCE = 8


class CancellationMLP(nn.Module):
    def __init__(self, input_features):
        super().__init__()
        self.linear1 = nn.Linear(input_features, 64)
        self.batch_norm1 = nn.BatchNorm1d(64)
        self.relu1 = nn.ReLU()
        self.linear2 = nn.Linear(64, 32)
        self.batch_norm2 = nn.BatchNorm1d(32)
        self.relu2 = nn.ReLU()
        self.output = nn.Linear(32, 1)

        for layer in self.modules():
            if isinstance(layer, nn.Linear):
                nn.init.kaiming_uniform_(layer.weight, nonlinearity="relu")
                nn.init.zeros_(layer.bias)

    def forward(self, inputs):
        values = self.linear1(inputs)
        values = self.batch_norm1(values)
        values = self.relu1(values)
        values = self.linear2(values)
        values = self.batch_norm2(values)
        values = self.relu2(values)
        return self.output(values)


def _dense_array(values):
    if hasattr(values, "toarray"):
        values = values.toarray()
    return np.asarray(values, dtype=np.float32)


def _evaluate_binary(y_true, probabilities, threshold):
    predictions = (probabilities >= threshold).astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(
        y_true, predictions, labels=[0, 1]
    ).ravel()
    return {
        "pr_auc": float(average_precision_score(y_true, probabilities)),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
        "precision": float(
            precision_score(y_true, predictions, zero_division=0)
        ),
        "accuracy": float(accuracy_score(y_true, predictions)),
        "cost_per_1000": float(
            (FALSE_NEGATIVE_COST * fn + FALSE_POSITIVE_COST * fp)
            / len(y_true)
            * 1000
        ),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def _format(value, digits=4):
    return f"{float(value):.{digits}f}"


def _markdown_table(headers, rows):
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    lines.extend("| " + " | ".join(map(str, row)) + " |" for row in rows)
    return "\n".join(lines)


def main():
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(1)

    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")
    y = train[TARGET].to_numpy(dtype=np.int64)
    y_test = test[TARGET].to_numpy(dtype=np.int64)
    dropped_columns = [TARGET, "refund_issued", "delivery_time_min"]
    x_train = train.drop(columns=dropped_columns)
    x_test = test.drop(columns=dropped_columns)

    import joblib

    stage2_pipeline = joblib.load(STAGE2_MODEL_PATH)
    if stage2_pipeline.steps[0][0] != "features":
        raise ValueError("Stage 2 pipeline must start with the feature transformer")
    feature_transformer = stage2_pipeline.named_steps["features"]
    preprocessor = stage2_pipeline.named_steps["preprocessor"]
    train_engineered = feature_transformer.transform(x_train)
    test_engineered = feature_transformer.transform(x_test)
    x_all = _dense_array(preprocessor.transform(train_engineered))
    x_test_dense = _dense_array(preprocessor.transform(test_engineered))
    input_features = x_all.shape[1]

    linear_parameters = (
        input_features * 64
        + 64
        + 64 * 32
        + 32
        + 32 * 1
        + 1
    )
    batch_norm_parameters = 64 * 2 + 32 * 2
    formula_parameter_count = linear_parameters + batch_norm_parameters
    model = CancellationMLP(input_features).to(device)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    assert formula_parameter_count == parameter_count
    print(
        f"Parameter count formula={formula_parameter_count}; "
        f"sum(parameters)={parameter_count}; assertion passed."
    )

    x_fit, x_val, y_fit, y_val = train_test_split(
        x_all,
        y,
        test_size=0.2,
        random_state=SEED,
        stratify=y,
    )
    fit_dataset = TensorDataset(
        torch.from_numpy(x_fit),
        torch.from_numpy(y_fit.astype(np.float32).reshape(-1, 1)),
    )
    generator = torch.Generator()
    generator.manual_seed(SEED)
    train_loader = DataLoader(
        fit_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=generator,
        num_workers=0,
    )
    x_val_tensor = torch.from_numpy(x_val).to(device)
    y_fit_negative = int(np.sum(y_fit == 0))
    y_fit_positive = int(np.sum(y_fit == 1))
    positive_weight = y_fit_negative / y_fit_positive
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([positive_weight], dtype=torch.float32, device=device)
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=2,
        threshold=1e-4,
        min_lr=1e-5,
    )

    best_val_pr_auc = -np.inf
    best_epoch = 0
    best_state = None
    epochs_without_improvement = 0
    epoch_rows = []
    stopped_epoch = MAX_EPOCHS
    stop_reason = f"reached the {MAX_EPOCHS}-epoch cap"

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        total_loss = 0.0
        observed = 0
        for batch_features, batch_labels in train_loader:
            batch_features = batch_features.to(device)
            batch_labels = batch_labels.to(device)
            optimizer.zero_grad()
            logits = model(batch_features)
            loss = criterion(logits, batch_labels)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * len(batch_features)
            observed += len(batch_features)

        model.eval()
        with torch.no_grad():
            validation_logits = model(x_val_tensor).squeeze(1)
            validation_probabilities = torch.sigmoid(validation_logits).cpu().numpy()
            validation_loss = float(
                criterion(
                    validation_logits.unsqueeze(1),
                    torch.from_numpy(
                        y_val.astype(np.float32).reshape(-1, 1)
                    ).to(device),
                ).item()
            )
        validation_pr_auc = float(
            average_precision_score(y_val, validation_probabilities)
        )
        scheduler.step(validation_pr_auc)
        learning_rate = float(optimizer.param_groups[0]["lr"])

        epoch_rows.append(
            {
                "epoch": epoch,
                "train_loss": total_loss / observed,
                "validation_loss": validation_loss,
                "validation_pr_auc": validation_pr_auc,
                "learning_rate": learning_rate,
            }
        )
        print(
            f"Epoch {epoch:02d}: train_loss={total_loss / observed:.5f}, "
            f"val_loss={validation_loss:.5f}, "
            f"val_PR_AUC={validation_pr_auc:.5f}, lr={learning_rate:.7g}"
        )

        if validation_pr_auc > best_val_pr_auc + 1e-6:
            best_val_pr_auc = validation_pr_auc
            best_epoch = epoch
            best_state = {
                name: value.detach().cpu().clone()
                for name, value in model.state_dict().items()
            }
            MODEL_DIR.mkdir(exist_ok=True)
            torch.save(model.state_dict(), CHECKPOINT_PATH)
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= EARLY_STOPPING_PATIENCE:
            stopped_epoch = epoch
            stop_reason = (
                f"early stopping triggered after {EARLY_STOPPING_PATIENCE} "
                "epochs without validation PR-AUC improvement"
            )
            break

    if best_state is None:
        raise RuntimeError("Training completed without a best checkpoint")
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        original_validation_logits = model(x_val_tensor).cpu()

    reloaded_model = CancellationMLP(input_features).to(device)
    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=device,
        weights_only=True,
    )
    reloaded_model.load_state_dict(checkpoint)
    reloaded_model.eval()
    with torch.no_grad():
        reloaded_validation_logits = reloaded_model(x_val_tensor).cpu()
    checkpoint_max_difference = float(
        torch.max(
            torch.abs(original_validation_logits - reloaded_validation_logits)
        ).item()
    )
    assert checkpoint_max_difference <= 1e-6
    print(
        f"Checkpoint reload max validation-logit difference="
        f"{checkpoint_max_difference:.3e}; assertion passed."
    )

    with torch.no_grad():
        mlp_test_logits = reloaded_model(
            torch.from_numpy(x_test_dense).to(device)
        ).squeeze(1)
        mlp_test_probabilities = torch.sigmoid(mlp_test_logits).cpu().numpy()

    stage2_probabilities = stage2_pipeline.predict_proba(x_test)[:, 1]
    threshold_config = json.loads(THRESHOLD_PATH.read_text(encoding="utf-8"))
    stage2_threshold = float(threshold_config["threshold"])
    stage2_metrics = _evaluate_binary(
        y_test, stage2_probabilities, stage2_threshold
    )
    mlp_metrics = _evaluate_binary(
        y_test, mlp_test_probabilities, stage2_threshold
    )

    comparison = _markdown_table(
        [
            "Model",
            "Test PR-AUC",
            "Recall",
            "Precision",
            "Cost / 1,000 (INR)",
            "Accuracy",
            "TN / FP / FN / TP",
        ],
        [
            (
                "Stage 2 logistic regression",
                _format(stage2_metrics["pr_auc"]),
                _format(stage2_metrics["recall"]),
                _format(stage2_metrics["precision"]),
                _format(stage2_metrics["cost_per_1000"], 2),
                _format(stage2_metrics["accuracy"]),
                f"{stage2_metrics['tn']} / {stage2_metrics['fp']} / "
                f"{stage2_metrics['fn']} / {stage2_metrics['tp']}",
            ),
            (
                "PyTorch MLP",
                _format(mlp_metrics["pr_auc"]),
                _format(mlp_metrics["recall"]),
                _format(mlp_metrics["precision"]),
                _format(mlp_metrics["cost_per_1000"], 2),
                _format(mlp_metrics["accuracy"]),
                f"{mlp_metrics['tn']} / {mlp_metrics['fp']} / "
                f"{mlp_metrics['fn']} / {mlp_metrics['tp']}",
            ),
        ],
    )
    if mlp_metrics["cost_per_1000"] < stage2_metrics["cost_per_1000"]:
        recommendation = (
            f"At the fixed {stage2_threshold:.2f} threshold, the MLP has the "
            f"lower test operating cost (INR {mlp_metrics['cost_per_1000']:.2f} "
            f"versus {stage2_metrics['cost_per_1000']:.2f} per 1,000) and "
            f"test accuracy {_format(mlp_metrics['accuracy'])} versus "
            f"{_format(stage2_metrics['accuracy'])}, with "
            f"{'higher' if mlp_metrics['pr_auc'] > stage2_metrics['pr_auc'] else 'lower'} "
            f"PR-AUC ({mlp_metrics['pr_auc']:.4f} versus "
            f"{stage2_metrics['pr_auc']:.4f}). Serve it if this cost advantage "
            "is operationally material, but retain logistic regression as the "
            "interpretable fallback: its coefficients and feature effects are "
            "much easier to explain and audit."
        )
    else:
        recommendation = (
            f"Keep the Stage 2 logistic regression at threshold "
            f"{stage2_threshold:.2f}: its test operating cost is INR "
            f"{stage2_metrics['cost_per_1000']:.2f} per 1,000, versus "
            f"{mlp_metrics['cost_per_1000']:.2f} for the MLP; test accuracy is "
            f"{stage2_metrics['accuracy']:.4f} versus {mlp_metrics['accuracy']:.4f} "
            f"and PR-AUC is {stage2_metrics['pr_auc']:.4f} versus "
            f"{mlp_metrics['pr_auc']:.4f}. "
            "The network does not earn production preference on this comparison; "
            "the linear model is also substantially easier to interpret and audit. "
            "Keep the MLP as a challenger until validation-period gains are "
            "consistent and its operating cost improves."
        )
    assert len(recommendation.split()) <= 150

    epoch_table = _markdown_table(
        [
            "Epoch",
            "Training BCE loss",
            "Validation BCE loss",
            "Validation PR-AUC",
            "Learning rate (after scheduler)",
        ],
        [
            (
                row["epoch"],
                _format(row["train_loss"], 5),
                _format(row["validation_loss"], 5),
                _format(row["validation_pr_auc"]),
                f"{row['learning_rate']:.7g}",
            )
            for row in epoch_rows
        ],
    )
    checkpoint_hash = hashlib.sha256(
        CHECKPOINT_PATH.read_bytes()
    ).hexdigest()
    checkpoint_size = CHECKPOINT_PATH.stat().st_size
    report = f"""# Part B — PyTorch cancellation-risk challenger

## Data and preprocessing

The network predicts the same positive class as Stage 2 (`cancelled = 1`) on the same `[data/train.csv](../data/train.csv)` and `[data/test.csv](../data/test.csv)` files. It reuses the fitted `features` and `preprocessor` steps from the Stage 2 cancellation pipeline, converts their dense transformed output to `float32`, and receives **{input_features}** input features. The Stage 2 transformer carries the training-only restaurant-frequency counts. This reproduces Stage 2 imputation, scaling, and one-hot categories instead of fitting a second preprocessing path.

The internal validation holdout is **20%** of the training set, split with stratification and `random_state=42`: fit rows **{len(y_fit):,}**, validation rows **{len(y_val):,}**; cancellation counts are fit **{y_fit_positive}**, validation **{int(y_val.sum())}**. The preprocessor itself was fitted on the Stage 2 training rows; no test labels or test statistics are used to train or early-stop the network.

## Architecture and parameter count

`CancellationMLP(nn.Module)` has a {input_features}-feature input, `Linear({input_features}, 64) -> BatchNorm1d(64) -> ReLU -> Linear(64, 32) -> BatchNorm1d(32) -> ReLU -> Linear(32, 1)`. Batch normalization is before ReLU on both hidden layers and is absent on the output. Every linear weight uses Kaiming/He initialization; biases are initialized to zero. The output is a logit trained with `BCEWithLogitsLoss`, positive weight **{positive_weight:.4f}** (negative/positive count in the fit subset), and Adam.

Parameter count by formula:

- Linear layers: `({input_features} * 64 + 64) + (64 * 32 + 32) + (32 * 1 + 1) = {linear_parameters:,}`.
- Batch-normalization scale and shift: `(64 + 64) + (32 + 32) = {batch_norm_parameters:,}`.
- Formula total: **{formula_parameter_count:,}**; `sum(p.numel() for p in model.parameters())`: **{parameter_count:,}**. The equality assertion passed.

## Training, scheduler, and checkpoint

Training uses a shuffled `DataLoader` with batch size **{BATCH_SIZE}** and this order for every batch: zero optimizer gradients, forward pass, weighted binary-cross-entropy loss, backward pass, Adam step. Validation runs in evaluation mode under `torch.no_grad()`. `ReduceLROnPlateau` monitors validation PR-AUC; early stopping monitors the same metric with patience **{EARLY_STOPPING_PATIENCE}** and a maximum of **{MAX_EPOCHS}** epochs. The learning-rate column is read from `optimizer.param_groups[0]["lr"]` after the scheduler step.

Best validation PR-AUC was **{best_val_pr_auc:.4f}** at epoch **{best_epoch}**. Training stopped at epoch **{stopped_epoch}**: {stop_reason}.

{epoch_table}

Best weights are saved in [`models/cancel_mlp.pt`](../models/cancel_mlp.pt), loaded into a freshly initialized model, and checked on the validation logits. The maximum absolute logit difference was **{checkpoint_max_difference:.3e}** (required <= 1e-6; assertion passed). Checkpoint size: **{checkpoint_size:,} bytes**; SHA-256: `{checkpoint_hash}`.

## Same-threshold test comparison

Stage 2 selected threshold **{stage2_threshold:.2f}** by training out-of-fold expected cost; that fixed threshold is applied unchanged to both models. No threshold was tuned on the test set. Cost uses INR {FALSE_NEGATIVE_COST} per false negative and INR {FALSE_POSITIVE_COST} per false positive, scaled per 1,000 test orders.

{comparison}

## Recommendation (under 150 words)

{recommendation}
"""
    REPORT_PATH.write_text(report, encoding="utf-8")
    print(
        f"Early stopping: best epoch {best_epoch}, stopped at {stopped_epoch}; "
        f"best validation PR-AUC={best_val_pr_auc:.5f}"
    )
    print(
        f"Stage 2 threshold={stage2_threshold:.2f}; "
        f"Stage 2 test cost={stage2_metrics['cost_per_1000']:.2f}; "
        f"MLP test cost={mlp_metrics['cost_per_1000']:.2f} INR/1,000"
    )
    print(f"Report: {REPORT_PATH}")


if __name__ == "__main__":
    main()
