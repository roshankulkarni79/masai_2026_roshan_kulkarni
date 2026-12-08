import json
import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbalancedPipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    make_scorer,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_predict,
    cross_validate,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text
from xgboost import XGBClassifier
from sklearn.ensemble import RandomForestClassifier

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.features import ROOT, build_features


DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
REPORT_PATH = ROOT / "reports" / "partB_cancel_risk.md"
TARGET = "cancelled"
NUMERIC_FEATURES = [
    "items",
    "order_value_inr",
    "distance_km",
    "promo_used",
    "is_value_outlier",
    "restaurant_order_count",
    "hour",
    "peak_hour",
    "hour_sin",
    "hour_cos",
    "distance_rain_km",
    "rating",
    "avg_prep_min",
    "price_tier",
]
CATEGORICAL_FEATURES = [
    "city",
    "weather",
    "payment_mode",
    "distance_band",
    "cuisine",
]
FALSE_NEGATIVE_COST = 120
FALSE_POSITIVE_COST = 15


def _feature_step(freq_counts):
    return FunctionTransformer(
        build_features,
        kw_args={"freq_counts": freq_counts},
        validate=False,
    )


def _leaky_features(df, freq_counts):
    engineered = build_features(df, freq_counts)
    engineered["delivery_time_min"] = df["delivery_time_min"].to_numpy()
    engineered["refund_issued"] = df["refund_issued"].to_numpy()
    return engineered


def _preprocessor(linear_family, extra_numeric=()):
    numeric_features = [*NUMERIC_FEATURES, *extra_numeric]
    return ColumnTransformer(
        [
            (
                "numeric",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric_features,
            ),
            (
                "categorical",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        (
                            "encoder",
                            OneHotEncoder(
                                drop="first" if linear_family else None,
                                handle_unknown="ignore",
                                sparse_output=False,
                            ),
                        ),
                    ]
                ),
                CATEGORICAL_FEATURES,
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )


def _classifier_pipeline(model, freq_counts, linear_family, sampler=None):
    feature_function = _feature_step(freq_counts)
    steps = [
        ("features", feature_function),
        ("preprocessor", _preprocessor(linear_family)),
    ]
    if sampler is not None:
        steps.append(("sampler", sampler))
    steps.append(("model", model))
    if sampler is not None:
        return ImbalancedPipeline(steps)
    return Pipeline(steps)


def _leakage_pipeline(model, freq_counts):
    return Pipeline(
        [
            (
                "features",
                FunctionTransformer(
                    _leaky_features,
                    kw_args={"freq_counts": freq_counts},
                    validate=False,
                ),
            ),
            (
                "preprocessor",
                _preprocessor(
                    linear_family=True,
                    extra_numeric=("delivery_time_min", "refund_issued"),
                ),
            ),
            ("model", model),
        ]
    )


def _format(value, digits=4):
    return f"{float(value):.{digits}f}"


def _plain_language_feature(feature_name):
    feature = feature_name.replace("numeric__", "").replace(
        "categorical__", ""
    )
    descriptions = {
        "distance_km": "longer restaurant-to-customer distance",
        "order_value_inr": "higher order value",
        "payment_mode_cod": "cash-on-delivery payment",
        "items": "a larger basket",
        "avg_prep_min": "a restaurant with longer average preparation time",
        "promo_used": "promotion use",
        "rider_load": "rider load",
        "restaurant_order_count": "the restaurant's order history",
        "peak_hour": "peak-hour timing",
        "hour": "the order time",
        "hour_sin": "the cyclical order-time signal",
        "hour_cos": "the cyclical order-time signal",
        "distance_rain_km": "rain combined with travel distance",
        "price_tier": "the restaurant price tier",
        "rating": "the restaurant rating",
        "is_value_outlier": "an unusually large order value",
    }
    if feature in descriptions:
        return descriptions[feature]
    for prefix, label in (
        ("weather_", "weather"),
        ("payment_mode_", "payment type"),
        ("city_", "city"),
        ("cuisine_", "restaurant cuisine"),
        ("distance_band_", "distance band"),
    ):
        if feature.startswith(prefix):
            return f"{label} ({feature[len(prefix):]})"
    return feature.replace("_", " ")


def _markdown_table(headers, rows):
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    lines.extend("| " + " | ".join(map(str, row)) + " |" for row in rows)
    return "\n".join(lines)


def _test_metrics(y_true, probabilities, threshold=0.5):
    predictions = (probabilities >= threshold).astype(int)
    matrix = confusion_matrix(y_true, predictions, labels=[0, 1])
    tn, fp, fn, tp = matrix.ravel()
    precision_hand = tp / (tp + fp) if tp + fp else 0.0
    recall_hand = tp / (tp + fn) if tp + fn else 0.0
    f1_hand = (
        2 * precision_hand * recall_hand / (precision_hand + recall_hand)
        if precision_hand + recall_hand
        else 0.0
    )
    precision_lib = precision_score(y_true, predictions, zero_division=0)
    recall_lib = recall_score(y_true, predictions, zero_division=0)
    f1_lib = f1_score(y_true, predictions, zero_division=0)
    assert np.isclose(precision_hand, precision_lib, atol=1e-12)
    assert np.isclose(recall_hand, recall_lib, atol=1e-12)
    assert np.isclose(f1_hand, f1_lib, atol=1e-12)
    return {
        "matrix": matrix,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "precision": float(precision_lib),
        "recall": float(recall_lib),
        "f1": float(f1_lib),
        "precision_hand": float(precision_hand),
        "recall_hand": float(recall_hand),
        "f1_hand": float(f1_hand),
    }


def _cost_per_1000(y_true, probabilities, threshold):
    metrics = _test_metrics(y_true, probabilities, threshold)
    raw_cost = (
        FALSE_NEGATIVE_COST * metrics["fn"]
        + FALSE_POSITIVE_COST * metrics["fp"]
    )
    return raw_cost / len(y_true) * 1000


def _cost_table_metrics(y_true, probabilities, threshold):
    result = _test_metrics(y_true, probabilities, threshold)
    result["cost_per_1000"] = _cost_per_1000(
        y_true, probabilities, threshold
    )
    return result


def main():
    warnings.filterwarnings("ignore", category=UserWarning, module="xgboost")
    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")
    y_train = train[TARGET].astype(int)
    y_test = test[TARGET].astype(int)
    freq_counts = train["restaurant_id"].value_counts().to_dict()

    leak_columns = ["refund_issued", "delivery_time_min"]
    x_train = train.drop(columns=[TARGET, *leak_columns])
    x_test = test.drop(columns=[TARGET, *leak_columns])
    x_train_leaky = train.drop(columns=[TARGET])
    x_test_leaky = test.drop(columns=[TARGET])

    positive_train = int(y_train.sum())
    negative_train = int((y_train == 0).sum())
    positive_test = int(y_test.sum())
    negative_test = int((y_test == 0).sum())
    train_positive_rate = positive_train / len(y_train)
    test_positive_rate = positive_test / len(y_test)
    dummy_accuracy = negative_test / len(y_test)
    no_skill_pr_auc = test_positive_rate

    leakage_model = _leakage_pipeline(LogisticRegression(), freq_counts)
    leakage_model.fit(x_train_leaky, y_train)
    leakage_test_auc = roc_auc_score(
        y_test, leakage_model.predict_proba(x_test_leaky)[:, 1]
    )

    default_logistic = _classifier_pipeline(
        LogisticRegression(), freq_counts, linear_family=True
    )
    default_logistic.fit(x_train, y_train)
    default_probabilities = default_logistic.predict_proba(x_test)[:, 1]
    default_metrics = _test_metrics(y_test, default_probabilities)

    weighted_logistic = _classifier_pipeline(
        LogisticRegression(class_weight="balanced"),
        freq_counts,
        linear_family=True,
    )
    weighted_logistic.fit(x_train, y_train)
    weighted_probabilities = weighted_logistic.predict_proba(x_test)[:, 1]
    weighted_metrics = _test_metrics(y_test, weighted_probabilities)
    print(
        "Hand-checked logistic metrics:",
        "default",
        default_metrics["precision_hand"],
        default_metrics["recall_hand"],
        default_metrics["f1_hand"],
        "balanced",
        weighted_metrics["precision_hand"],
        weighted_metrics["recall_hand"],
        weighted_metrics["f1_hand"],
    )

    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    negative_positive_ratio = negative_train / positive_train
    approaches = {
        "Logistic regression (default)": _classifier_pipeline(
            LogisticRegression(), freq_counts, linear_family=True
        ),
        "Logistic regression (balanced)": _classifier_pipeline(
            LogisticRegression(class_weight="balanced"),
            freq_counts,
            linear_family=True,
        ),
        "Logistic regression + SMOTE": _classifier_pipeline(
            LogisticRegression(),
            freq_counts,
            linear_family=True,
            sampler=SMOTE(random_state=42),
        ),
        "Random forest (balanced)": _classifier_pipeline(
            RandomForestClassifier(
                n_estimators=150,
                max_depth=12,
                min_samples_leaf=10,
                class_weight="balanced",
                random_state=42,
                n_jobs=1,
            ),
            freq_counts,
            linear_family=False,
        ),
        "XGBoost (weighted)": _classifier_pipeline(
            XGBClassifier(
                n_estimators=350,
                max_depth=4,
                learning_rate=0.04,
                min_child_weight=5,
                subsample=0.9,
                colsample_bytree=0.9,
                reg_lambda=3.0,
                scale_pos_weight=negative_positive_ratio,
                objective="binary:logistic",
                eval_metric="logloss",
                random_state=42,
                n_jobs=1,
                tree_method="hist",
            ),
            freq_counts,
            linear_family=False,
        ),
    }
    scorers = {
        "precision": make_scorer(precision_score, zero_division=0),
        "recall": make_scorer(recall_score, zero_division=0),
        "f1": make_scorer(f1_score, zero_division=0),
        "pr_auc": "average_precision",
        "roc_auc": "roc_auc",
    }
    cv_results = {}
    for label, estimator in approaches.items():
        results = cross_validate(
            estimator,
            x_train,
            y_train,
            cv=folds,
            scoring=scorers,
            n_jobs=1,
            return_train_score=False,
        )
        cv_results[label] = {
            metric: results[f"test_{metric}"]
            for metric in scorers
        }
    best_approach = max(
        approaches,
        key=lambda label: cv_results[label]["pr_auc"].mean(),
    )
    ordered_approaches = sorted(
        approaches,
        key=lambda label: cv_results[label]["pr_auc"].mean(),
        reverse=True,
    )
    top_two_gap = (
        cv_results[ordered_approaches[0]]["pr_auc"].mean()
        - cv_results[ordered_approaches[1]]["pr_auc"].mean()
    )
    top_two_sd = cv_results[ordered_approaches[0]]["pr_auc"].std(ddof=1)
    near_tie = top_two_gap < top_two_sd

    best_oof_probabilities = cross_val_predict(
        approaches[best_approach],
        x_train,
        y_train,
        cv=folds,
        method="predict_proba",
        n_jobs=1,
    )[:, 1]
    thresholds = np.arange(5, 96, dtype=int) / 100
    threshold_costs = np.array(
        [
            _cost_per_1000(y_train, best_oof_probabilities, threshold)
            for threshold in thresholds
        ]
    )
    best_threshold = float(thresholds[int(np.argmin(threshold_costs))])

    final_pipeline = approaches[best_approach]
    final_pipeline.fit(x_train, y_train)
    final_probabilities = final_pipeline.predict_proba(x_test)[:, 1]
    metrics_at_05 = _cost_table_metrics(y_test, final_probabilities, 0.5)
    metrics_at_tuned = _cost_table_metrics(
        y_test, final_probabilities, best_threshold
    )

    MODEL_DIR.mkdir(exist_ok=True)
    model_path = MODEL_DIR / "cancel_pipeline.joblib"
    joblib.dump(final_pipeline, model_path, compress=3)
    model_hash = __import__("hashlib").sha256(model_path.read_bytes()).hexdigest()
    model_size = model_path.stat().st_size
    threshold_path = MODEL_DIR / "cancel_threshold.json"
    threshold_payload = {
        "threshold": best_threshold,
        "selection": "minimum expected cost on training out-of-fold predicted probabilities",
        "oof_model": best_approach,
        "false_negative_cost_inr": FALSE_NEGATIVE_COST,
        "false_positive_cost_inr": FALSE_POSITIVE_COST,
        "training_positive_rate": train_positive_rate,
    }
    threshold_path.write_text(
        json.dumps(threshold_payload, indent=2) + "\n",
        encoding="utf-8",
    )

    tree_full = _classifier_pipeline(
        DecisionTreeClassifier(criterion="gini", random_state=42),
        freq_counts,
        linear_family=False,
    )
    tree_full.fit(x_train, y_train)
    tree_full_train_pr = average_precision_score(
        y_train, tree_full.predict_proba(x_train)[:, 1]
    )
    tree_full_test_pr = average_precision_score(
        y_test, tree_full.predict_proba(x_test)[:, 1]
    )
    tree_pruned = _classifier_pipeline(
        DecisionTreeClassifier(
            criterion="gini",
            max_depth=4,
            min_samples_leaf=100,
            random_state=42,
        ),
        freq_counts,
        linear_family=False,
    )
    tree_pruned.fit(x_train, y_train)
    tree_pruned_train_pr = average_precision_score(
        y_train, tree_pruned.predict_proba(x_train)[:, 1]
    )
    tree_pruned_test_pr = average_precision_score(
        y_test, tree_pruned.predict_proba(x_test)[:, 1]
    )
    raw_tree = tree_full.named_steps["model"]
    root_counts = np.bincount(y_train, minlength=2) / len(y_train)
    manual_gini = float(1 - np.square(root_counts).sum())
    library_gini = float(raw_tree.tree_.impurity[0])
    assert abs(manual_gini - library_gini) <= 1e-9
    print(
        f"Root Gini hand={manual_gini:.12f}; "
        f"library={library_gini:.12f}; assertion passed."
    )
    pruned_feature_names = tree_pruned.named_steps[
        "preprocessor"
    ].get_feature_names_out()
    tree_rules = export_text(
        tree_pruned.named_steps["model"],
        feature_names=list(pruned_feature_names),
        max_depth=4,
    )
    full_tree_gap = tree_full_train_pr - tree_full_test_pr
    pruned_tree_gap = tree_pruned_train_pr - tree_pruned_test_pr

    xgb_explanation_pipeline = approaches["XGBoost (weighted)"]
    if best_approach != "XGBoost (weighted)":
        xgb_explanation_pipeline.fit(x_train, y_train)
    xgb_model = xgb_explanation_pipeline.named_steps["model"]
    transformed_test = xgb_explanation_pipeline.named_steps[
        "features"
    ].transform(x_test)
    transformed_test = xgb_explanation_pipeline.named_steps[
        "preprocessor"
    ].transform(transformed_test)
    explanation_probabilities = xgb_model.predict_proba(transformed_test)[:, 1]
    margins = xgb_model.predict(transformed_test, output_margin=True)
    explainer = shap.TreeExplainer(xgb_model)
    shap_values = explainer.shap_values(transformed_test)
    if isinstance(shap_values, list):
        shap_values = shap_values[1]
    shap_values = np.asarray(shap_values)
    if shap_values.ndim == 3:
        shap_values = shap_values[:, :, 1]
    expected_value = np.asarray(explainer.expected_value)
    base_value = float(expected_value.reshape(-1)[-1])
    additive_errors = np.abs(
        base_value + shap_values.sum(axis=1) - np.asarray(margins).reshape(-1)
    )
    assert np.all(additive_errors <= 1e-4), (
        "SHAP values do not add up to the XGBoost raw margin"
    )
    shap_feature_names = xgb_explanation_pipeline.named_steps[
        "preprocessor"
    ].get_feature_names_out()
    global_importance = np.mean(np.abs(shap_values), axis=0)
    global_order = np.argsort(global_importance)[::-1][:5]
    shap_importance_rows = [
        (str(shap_feature_names[index]), float(global_importance[index]))
        for index in global_order
    ]

    sorted_risks = np.argsort(explanation_probabilities)
    median_risk = float(np.median(explanation_probabilities))
    median_index = int(
        np.argmin(np.abs(explanation_probabilities - median_risk))
    )
    selected_order_indices = [
        int(sorted_risks[-1]),
        median_index,
        int(sorted_risks[0]),
    ]
    selected_order_indices = list(dict.fromkeys(selected_order_indices))
    example_rows = []
    for label, row_index in zip(
        ["Highest risk", "Near-median risk", "Lowest risk"],
        selected_order_indices,
    ):
        row_shap = shap_values[row_index]
        top_contributions = np.argsort(np.abs(row_shap))[::-1][:3]
        raw_margin = float(np.asarray(margins).reshape(-1)[row_index])
        reconstructed = base_value + float(row_shap.sum())
        assert abs(reconstructed - raw_margin) <= 1e-4
        contributions = [
            (
                str(shap_feature_names[index]),
                float(row_shap[index]),
            )
            for index in top_contributions
        ]
        positive = [
            _plain_language_feature(name)
            for name, value in contributions
            if value > 0
        ]
        negative = [
            _plain_language_feature(name)
            for name, value in contributions
            if value < 0
        ]
        positive_text = " and ".join(positive)
        negative_text = " and ".join(negative)
        if label == "Highest risk":
            plain_language = (
                f"Risk-increasing signals include {positive_text or 'the strongest listed factors'}; "
                "prioritize a proactive confirmation for this order."
            )
        elif label == "Lowest risk":
            plain_language = (
                f"Downward signals include {negative_text or 'the strongest listed factors'}; "
                "they lower estimated cancellation odds, so routine handling is appropriate unless live context changes."
            )
        else:
            plain_language = (
                f"This order has intermediate cancellation risk: "
                f"{positive_text or 'the strongest listed factors'} increase the estimate, while "
                f"{negative_text or 'none of the strongest listed factors'} offset some of that risk."
            )
        example_rows.append(
            {
                "label": label,
                "test_position": row_index,
                "order_id": test.iloc[row_index]["order_id"],
                "probability": float(explanation_probabilities[row_index]),
                "base_value": base_value,
                "margin": raw_margin,
                "reconstructed": reconstructed,
                "max_additivity_error": float(additive_errors[row_index]),
                "contributions": contributions,
                "plain_language": plain_language,
            }
        )

    class_metrics = []
    for label, result in cv_results.items():
        class_metrics.append(
            (
                label,
                _format(result["precision"].mean()),
                _format(result["recall"].mean()),
                _format(result["f1"].mean()),
                _format(result["pr_auc"].mean()),
                _format(result["pr_auc"].std(ddof=1)),
                _format(result["roc_auc"].mean()),
            )
        )
    comparison_table = _markdown_table(
        [
            "Approach",
            "Mean precision",
            "Mean recall",
            "Mean F1",
            "Mean PR-AUC",
            "PR-AUC fold SD",
            "Mean ROC-AUC",
        ],
        class_metrics,
    )

    logistic_metrics_table = _markdown_table(
        [
            "Logistic model",
            "TN",
            "FP",
            "FN",
            "TP",
            "Precision",
            "Recall",
            "F1",
        ],
        [
            (
                "Default",
                default_metrics["tn"],
                default_metrics["fp"],
                default_metrics["fn"],
                default_metrics["tp"],
                _format(default_metrics["precision"]),
                _format(default_metrics["recall"]),
                _format(default_metrics["f1"]),
            ),
            (
                "Class-weighted",
                weighted_metrics["tn"],
                weighted_metrics["fp"],
                weighted_metrics["fn"],
                weighted_metrics["tp"],
                _format(weighted_metrics["precision"]),
                _format(weighted_metrics["recall"]),
                _format(weighted_metrics["f1"]),
            ),
        ],
    )
    five_predictions = _markdown_table(
        [
            "Test order ID",
            "Actual",
            "Default class",
            "Default probability",
            "Weighted class",
            "Weighted probability",
        ],
        [
            (
                test.iloc[index]["order_id"],
                int(y_test.iloc[index]),
                int(default_probabilities[index] >= 0.5),
                _format(default_probabilities[index]),
                int(weighted_probabilities[index] >= 0.5),
                _format(weighted_probabilities[index]),
            )
            for index in range(5)
        ],
    )
    confusion_hand_checks = (
        f"Default: hand precision/recall/F1 "
        f"{_format(default_metrics['precision_hand'])}/"
        f"{_format(default_metrics['recall_hand'])}/"
        f"{_format(default_metrics['f1_hand'])}; library "
        f"{_format(default_metrics['precision'])}/"
        f"{_format(default_metrics['recall'])}/"
        f"{_format(default_metrics['f1'])}. "
        f"Class-weighted: hand "
        f"{_format(weighted_metrics['precision_hand'])}/"
        f"{_format(weighted_metrics['recall_hand'])}/"
        f"{_format(weighted_metrics['f1_hand'])}; library "
        f"{_format(weighted_metrics['precision'])}/"
        f"{_format(weighted_metrics['recall'])}/"
        f"{_format(weighted_metrics['f1'])}."
    )
    tree_table = _markdown_table(
        ["Decision tree", "Train PR-AUC", "Test PR-AUC", "Train-test gap"],
        [
            (
                "Unpruned (Gini)",
                _format(tree_full_train_pr),
                _format(tree_full_test_pr),
                _format(full_tree_gap),
            ),
            (
                "Pruned (depth=4, leaf>=100)",
                _format(tree_pruned_train_pr),
                _format(tree_pruned_test_pr),
                _format(pruned_tree_gap),
            ),
        ],
    )
    cost_comparison_table = _markdown_table(
        ["Test threshold", "Cost per 1,000 (INR)", "Precision", "Recall", "TN", "FP", "FN", "TP"],
        [
            (
                "0.50",
                _format(metrics_at_05["cost_per_1000"], 2),
                _format(metrics_at_05["precision"]),
                _format(metrics_at_05["recall"]),
                metrics_at_05["tn"],
                metrics_at_05["fp"],
                metrics_at_05["fn"],
                metrics_at_05["tp"],
            ),
            (
                _format(best_threshold, 2),
                _format(metrics_at_tuned["cost_per_1000"], 2),
                _format(metrics_at_tuned["precision"]),
                _format(metrics_at_tuned["recall"]),
                metrics_at_tuned["tn"],
                metrics_at_tuned["fp"],
                metrics_at_tuned["fn"],
                metrics_at_tuned["tp"],
            ),
        ],
    )
    shap_global_table = _markdown_table(
        ["Feature", "Mean absolute SHAP (log-odds)"],
        [(name, _format(value, 6)) for name, value in shap_importance_rows],
    )
    shap_example_sections = []
    for row in example_rows:
        contributions_md = _markdown_table(
            ["Feature", "SHAP contribution to log-odds"],
            [
                (name, f"{value:+.6f}")
                for name, value in row["contributions"]
            ],
        )
        shap_example_sections.append(
            f"### {row['label']} — order `{row['order_id']}`\n\n"
            f"Predicted cancellation probability: **{_format(row['probability'])}**; "
            f"base value: **{row['base_value']:.6f}**; raw margin: "
            f"**{row['margin']:.6f}**; reconstructed margin: "
            f"**{row['reconstructed']:.6f}**; absolute additivity error: "
            f"`{row['max_additivity_error']:.2e}`.\n\n"
            f"{contributions_md}\n\n{row['plain_language']}"
        )
    leakage_table = _markdown_table(
        ["orders.csv column", "Decision", "Order-time availability / reason"],
        [
            ("`order_id`", "Excluded", "Identifier only; not a stable order-time signal."),
            ("`customer_id`", "Excluded", "Identifier is not joined to customer attributes in this serving model."),
            ("`delivery_time_min`", "Excluded", "Future realized delivery outcome; unavailable at order time and used only in the deliberate leakage demonstration."),
            ("`refund_issued`", "Excluded", "Refund is issued after the cancellation/outcome; unavailable at order time and used only in the leakage demonstration."),
            ("`cancelled`", "Excluded", "The classification target."),
            ("`prep_time_min`", "Excluded", "Realized preparation time is not known when the order-time prediction is made."),
            ("`rider_load`", "Excluded", "Actual rider assignment/load is not guaranteed to be available at order time."),
        ],
    )
    threshold_sweep_table = _markdown_table(
        ["Threshold", "OOF cost per 1,000 orders (INR)"],
        [
            (_format(threshold, 2), _format(cost, 2))
            for threshold, cost in zip(thresholds, threshold_costs)
        ],
    )
    cv_fold_description = (
        "All approaches used identical `StratifiedKFold(n_splits=5, shuffle=True, "
        "random_state=42)` splits. The SMOTE approach is an `imblearn.pipeline.Pipeline` "
        "ordered as `FunctionTransformer(build_features) -> preprocessing -> SMOTE -> "
        "LogisticRegression`; the sampler runs only in each fold's `fit` stage. "
        "Validation folds and test data are never resampled."
    )
    comparison_note = (
        f"The highest mean PR-AUC is **{best_approach}** "
        f"({_format(cv_results[best_approach]['pr_auc'].mean())}). The top-two mean "
        f"difference is {_format(top_two_gap)} and the leading approach's fold "
        f"standard deviation is {_format(top_two_sd)}; "
        + (
            "the difference is less than one fold standard deviation, so these top approaches are a near-tie; selection still follows the requested highest mean PR-AUC criterion."
            if near_tie
            else "the top-two mean difference is at least one fold standard deviation."
        )
    )
    root_gini_sentence = (
        f"Using training class proportions, hand-calculated root Gini is "
        f"`1 - sum(p_k^2) = {manual_gini:.12f}`; the decision-tree library value "
        f"is `{library_gini:.12f}`. The assertion within 1e-9 passed."
    )

    report = f"""# Part B — Order-time cancellation-risk classifier

## Framing and class imbalance

The positive class is `cancelled = 1`; the negative class is a completed/non-cancelled order. The classifier estimates the probability of cancellation at order time so operations can proactively confirm higher-risk orders.

| Split | Completed (0) | Cancelled (1) | Positive rate |
|---|---:|---:|---:|
| Training | {negative_train:,} | {positive_train:,} | {_format(train_positive_rate * 100, 2)}% |
| Test | {negative_test:,} | {positive_test:,} | {_format(test_positive_rate * 100, 2)}% |

On the test set, a "never cancelled" classifier has accuracy **{_format(dummy_accuracy)}**. The no-skill precision-recall baseline (constant probability equal to test prevalence) has PR-AUC / average precision **{_format(no_skill_pr_auc)}**.

Accuracy is misleading because predicting every order as completed already scores highly while finding no cancellations; ROC-AUC can also obscure the low precision and operational burden among the rare positive predictions. Precision-recall AUC focuses on positive-class retrieval and is therefore the preferred headline ranking metric for this imbalanced problem.

## Leakage audit

A plain default logistic regression that includes both `refund_issued` and `delivery_time_min` as features achieves test ROC-AUC **{_format(leakage_test_auc)}**. This is a deliberately invalid reporting-only leakage demonstration: the refund is recorded after an order outcome and delivery time is a future realized outcome, neither is available at order time. They are excluded from all subsequent models.

{leakage_table}

The leak-free serving feature builder is [`build_features`](../src/features.py#L16), also used by the ETA pipeline. It joins restaurant attributes, uses the training-only restaurant-frequency dictionary, and derives time, weather interaction, and distance-bin features. The linear-family models use scaled numeric features and drop-first one-hot encoding; tree models use full one-hot encoding. Imputation, scaling, and categories are fit within training folds or on the complete training set for final fits.

## Logistic regression at the default 0.5 threshold

Confusion matrices use rows as actual classes `[0, 1]` and columns as predicted classes `[0, 1]`.

{logistic_metrics_table}

The following hand calculations from each confusion matrix were asserted equal to scikit-learn's precision, recall, and F1:

{confusion_hand_checks}

The positive probability is not the same as a class prediction: at threshold 0.5 only probabilities at least 0.5 become class 1. Five examples from the test set:

{five_predictions}

## Stratified cross-validation comparison

{cv_fold_description} For XGBoost, `scale_pos_weight` is the negative-to-positive ratio from the training labels, **{_format(negative_positive_ratio)}**. Precision, recall, and F1 use each classifier's default 0.5 decision threshold; PR-AUC is average precision.

{comparison_table}

{comparison_note}

## Interpretable tree and pruning

The Gini tree has no depth limit. The pruned tree controls growth with `max_depth=4` and `min_samples_leaf=100`. Both are fitted on training data only; test PR-AUC is a reporting score.

{tree_table}

The train-test PR-AUC gap changed from **{_format(full_tree_gap)}** to **{_format(pruned_tree_gap)}** after pruning (a change of **{_format(pruned_tree_gap - full_tree_gap)}**). {root_gini_sentence}

Pruned tree rules (exported with maximum printed depth 4):

```text
{tree_rules.rstrip()}
```

## Threshold tuning using business costs

A false negative costs INR {FALSE_NEGATIVE_COST}; a false positive costs INR {FALSE_POSITIVE_COST}. Thresholds from **0.05 through 0.95 in increments of 0.01** were evaluated on out-of-fold predicted probabilities for the training set using the best-mean-PR-AUC approach. Cost is `(120 * FN + 15 * FP) / number_of_orders * 1,000` INR per 1,000 orders. The cost-minimizing training OOF threshold is **{best_threshold:.2f}**.

{threshold_sweep_table}

Applying the fixed threshold to the test set (not retuned on test):

{cost_comparison_table}

The selected threshold and its training-OOF selection details are saved in [`models/cancel_threshold.json`](../models/cancel_threshold.json).

## SHAP explanation of the tree model

XGBoost is used for tree-based SHAP explanations (it is fitted for this task if another approach wins cross-validation). The SHAP TreeExplainer output is on the raw log-odds margin. For each reported order, base value plus the sum of all feature attributions was asserted equal to `predict(..., output_margin=True)` within 1e-4; maximum observed absolute error is **{float(additive_errors.max()):.2e}**.

Global mean absolute SHAP importance over test orders:

{shap_global_table}

Three test orders with highest risk, nearest the median predicted risk, and lowest risk:

{chr(10).join(shap_example_sections)}

## Saved model

The selected cross-validated approach is **{best_approach}**. Its fitted preprocessing-and-classifier pipeline is [`models/cancel_pipeline.joblib`](../models/cancel_pipeline.joblib), with `FunctionTransformer(build_features, kw_args={{"freq_counts": freq_counts}})` as its first step. The compressed file is **{model_size:,} bytes ({model_size / (1024 * 1024):.2f} MiB)**; SHA-256: `{model_hash}`. It is under 25 MB: **{model_size < 25 * 1024 * 1024}**.

Never load this joblib model from an untrusted source; pickle-based deserialization may execute code.
"""
    REPORT_PATH.write_text(report, encoding="utf-8")
    print(
        f"Class counts train/test: {positive_train}/{negative_train} cancelled/completed; "
        f"{positive_test}/{negative_test}"
    )
    print(
        f"Best CV approach: {best_approach}; near tie: {near_tie}; "
        f"OOF cost threshold: {best_threshold:.2f}"
    )
    print(
        f"Test tuned cost={metrics_at_tuned['cost_per_1000']:.2f}, "
        f"model size={model_size} bytes, SHAP max error={additive_errors.max():.2e}"
    )
    print(f"Report: {REPORT_PATH}")


if __name__ == "__main__":
    main()
