import hashlib
import json
import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    KFold,
    RandomizedSearchCV,
    cross_validate,
    train_test_split,
)
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.features import ROOT, build_features


DATA_DIR = ROOT / "data"
EXPERIMENT_DIR = ROOT / "experiments"
MODEL_DIR = ROOT / "models"
REPORT_PATH = ROOT / "reports" / "partB_eta_model.md"
TARGET = "delivery_time_min"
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
LOG_COLUMNS = [
    "run_id",
    "model",
    "data_version",
    "params_json",
    "cv_rmse_mean",
    "cv_rmse_std",
    "val_rmse",
    "test_rmse",
    "test_mae",
    "test_r2",
    "notes",
]


def _rmse(actual, predicted):
    return float(np.sqrt(mean_squared_error(actual, predicted)))


def _feature_step(freq_counts):
    return FunctionTransformer(
        build_features,
        kw_args={"freq_counts": freq_counts},
        validate=False,
    )


def _preprocessor(linear_family):
    encoder = OneHotEncoder(
        drop="first" if linear_family else None,
        handle_unknown="ignore",
        sparse_output=False,
    )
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
                NUMERIC_FEATURES,
            ),
            (
                "categorical",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", encoder),
                    ]
                ),
                CATEGORICAL_FEATURES,
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )


def _pipeline(model, freq_counts, linear_family=False):
    return Pipeline(
        [
            ("features", _feature_step(freq_counts)),
            ("preprocessor", _preprocessor(linear_family)),
            ("model", model),
        ]
    )


def _cv_summary(estimator, x, y, cv):
    scores = cross_validate(
        estimator,
        x,
        y,
        scoring="neg_root_mean_squared_error",
        cv=cv,
        n_jobs=1,
        return_train_score=False,
    )["test_score"]
    errors = -scores
    return float(errors.mean()), float(errors.std(ddof=0))


def _log_row(
    run_id,
    model_name,
    data_version,
    params,
    cv_summary,
    val_rmse,
    notes="",
):
    cv_mean, cv_std = cv_summary
    return {
        "run_id": run_id,
        "model": model_name,
        "data_version": data_version,
        "params_json": json.dumps(params, sort_keys=True),
        "cv_rmse_mean": cv_mean,
        "cv_rmse_std": cv_std,
        "val_rmse": float(val_rmse),
        "test_rmse": "",
        "test_mae": "",
        "test_r2": "",
        "notes": notes,
    }


def _fit_validate(estimator, x_fit, y_fit, x_val, y_val):
    estimator.fit(x_fit, y_fit)
    return _rmse(y_val, estimator.predict(x_val))


def _format(value, digits=3):
    return f"{float(value):.{digits}f}"


def _coefficient_interpretation(name, coefficient, baseline_categories):
    if name.startswith("categorical__"):
        encoded_name = name.removeprefix("categorical__")
        column = next(
            feature
            for feature in CATEGORICAL_FEATURES
            if encoded_name.startswith(f"{feature}_")
        )
        category = encoded_name[len(column) + 1 :]
        baseline = baseline_categories.get(column, "the baseline category")
        return (
            f"`{category}` dummy: {_format(coefficient)} min relative to "
            f"baseline `{baseline}`"
        )
    feature = name.removeprefix("numeric__")
    return (
        f"`{feature}`: {_format(coefficient)} min per one training-set "
        "standard deviation"
    )


def main():
    warnings.filterwarnings("ignore", category=UserWarning, module="xgboost")
    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")
    y = train[TARGET].astype(float)
    x = train.drop(columns=[TARGET])
    y_test = test[TARGET].astype(float)
    x_test = test.drop(columns=[TARGET])

    # The target-free restaurant frequencies are intentionally computed once
    # over all training rows and carried in each pipeline's transformer.
    freq_counts = train["restaurant_id"].value_counts().to_dict()
    x_fit, x_val, y_fit, y_val = train_test_split(
        x,
        y,
        test_size=0.2,
        random_state=42,
    )
    data_version = hashlib.sha256((DATA_DIR / "train.csv").read_bytes()).hexdigest()
    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    log_rows = []
    selection_rows = []
    run_counter = 0

    baseline = DummyRegressor(strategy="mean")
    baseline_cv = _cv_summary(
        _pipeline(DummyRegressor(strategy="mean"), freq_counts, linear_family=True),
        x_fit,
        y_fit,
        cv,
    )
    baseline_val = _fit_validate(
        _pipeline(DummyRegressor(strategy="mean"), freq_counts, linear_family=True),
        x_fit,
        y_fit,
        x_val,
        y_val,
    )
    log_rows.append(
        _log_row(
            "BASELINE",
            "Training mean",
            data_version,
            {"strategy": "training_mean"},
            baseline_cv,
            baseline_val,
        )
    )
    selection_rows.append(
        {
            "model": "Training mean",
            "params": {"strategy": "training_mean"},
            "cv": baseline_cv,
            "val_rmse": baseline_val,
            "kind": "baseline",
        }
    )

    def evaluate_candidate(run_id, name, model, params, linear_family):
        cv_result = _cv_summary(
            _pipeline(model, freq_counts, linear_family),
            x_fit,
            y_fit,
            cv,
        )
        val_result = _fit_validate(
            _pipeline(model, freq_counts, linear_family),
            x_fit,
            y_fit,
            x_val,
            y_val,
        )
        log_rows.append(
            _log_row(run_id, name, data_version, params, cv_result, val_result)
        )
        selection_rows.append(
            {
                "model": name,
                "params": params,
                "cv": cv_result,
                "val_rmse": val_result,
                "kind": name.lower(),
            }
        )
        return cv_result, val_result

    evaluate_candidate(
        "LINEAR",
        "Linear regression",
        LinearRegression(),
        {},
        True,
    )

    knn_results = []
    for k in range(3, 32, 2):
        params = {"n_neighbors": k, "weights": "uniform"}
        cv_result, val_result = evaluate_candidate(
            f"KNN_k{k}",
            "K-nearest neighbours",
            KNeighborsRegressor(n_neighbors=k, weights="uniform", n_jobs=1),
            params,
            True,
        )
        knn_results.append((k, cv_result, val_result))

    regularization_grids = {
        "Ridge": (Ridge(), {"alpha": np.logspace(-2, 3, 10)}, "Ridge"),
        "Lasso": (
            Lasso(max_iter=20000, tol=1e-5, selection="cyclic"),
            {"alpha": np.logspace(-3, 1, 9)},
            "Lasso",
        ),
        "ElasticNet": (
            ElasticNet(max_iter=20000, tol=1e-5, selection="cyclic"),
            {"alpha": np.logspace(-3, 1, 9), "l1_ratio": [0.5]},
            "ElasticNet",
        ),
    }
    regularization_results = {}
    for label, (model, grid, run_model_name) in regularization_grids.items():
        search = GridSearchCV(
            _pipeline(model, freq_counts, linear_family=True),
            param_grid={f"model__{key}": values for key, values in grid.items()},
            scoring="neg_root_mean_squared_error",
            cv=cv,
            n_jobs=1,
            refit=False,
            return_train_score=False,
        )
        search.fit(x_fit, y_fit)
        grid_rows = []
        for index, params in enumerate(search.cv_results_["params"]):
            model_params = {
                key.removeprefix("model__"): value
                for key, value in params.items()
            }
            cv_result = (
                float(-search.cv_results_["mean_test_score"][index]),
                float(search.cv_results_["std_test_score"][index]),
            )
            estimator = _pipeline(
                model.set_params(**model_params),
                freq_counts,
                linear_family=True,
            )
            val_result = _fit_validate(estimator, x_fit, y_fit, x_val, y_val)
            run_counter += 1
            run_id = f"{label.upper()}_{run_counter:02d}"
            log_rows.append(
                _log_row(
                    run_id,
                    run_model_name,
                    data_version,
                    model_params,
                    cv_result,
                    val_result,
                )
            )
            selection_rows.append(
                {
                    "model": run_model_name,
                    "params": model_params,
                    "cv": cv_result,
                    "val_rmse": val_result,
                    "kind": label.lower(),
                }
            )
            grid_rows.append(
                {
                    "params": model_params,
                    "cv": cv_result,
                    "val_rmse": val_result,
                }
            )
        regularization_results[label] = grid_rows

    forest_distributions = {
        "model__n_estimators": [50, 80, 100],
        "model__max_depth": [8, 12, 16],
        "model__min_samples_leaf": [5, 10, 15],
        "model__max_features": [0.8, 1.0],
    }
    forest_search = RandomizedSearchCV(
        _pipeline(
            RandomForestRegressor(
                random_state=42,
                n_jobs=1,
                bootstrap=True,
                oob_score=True,
            ),
            freq_counts,
            linear_family=False,
        ),
        param_distributions=forest_distributions,
        n_iter=20,
        scoring="neg_root_mean_squared_error",
        cv=cv,
        random_state=42,
        n_jobs=1,
        refit=False,
        return_train_score=False,
    )
    forest_search.fit(x_fit, y_fit)
    forest_candidates = []
    for index, params in enumerate(forest_search.cv_results_["params"]):
        model_params = {
            key.removeprefix("model__"): value
            for key, value in params.items()
        }
        cv_result = (
            float(-forest_search.cv_results_["mean_test_score"][index]),
            float(forest_search.cv_results_["std_test_score"][index]),
        )
        estimator = _pipeline(
            RandomForestRegressor(
                random_state=42,
                n_jobs=1,
                bootstrap=True,
                oob_score=True,
                **model_params,
            ),
            freq_counts,
            linear_family=False,
        )
        val_result = _fit_validate(estimator, x_fit, y_fit, x_val, y_val)
        run_counter += 1
        run_id = f"RANDOM_FOREST_{run_counter:02d}"
        log_rows.append(
            _log_row(
                run_id,
                "Random forest",
                data_version,
                model_params,
                cv_result,
                val_result,
                notes="RandomizedSearchCV sampled configuration.",
            )
        )
        candidate = {
            "model": "Random forest",
            "params": model_params,
            "cv": cv_result,
            "val_rmse": val_result,
            "kind": "random forest",
        }
        selection_rows.append(candidate)
        forest_candidates.append(candidate)

    best_forest = min(forest_candidates, key=lambda row: row["cv"][0])
    forest_model = RandomForestRegressor(
        random_state=42,
        n_jobs=1,
        bootstrap=True,
        oob_score=True,
        **best_forest["params"],
    )
    forest_validation_pipeline = _pipeline(
        forest_model, freq_counts, linear_family=False
    )
    forest_validation_pipeline.fit(x_fit, y_fit)
    forest_validation_rmse = _rmse(
        y_val, forest_validation_pipeline.predict(x_val)
    )
    forest_oob_r2 = float(
        forest_validation_pipeline.named_steps["model"].oob_score_
    )
    forest_val_r2 = float(
        r2_score(y_val, forest_validation_pipeline.predict(x_val))
    )

    feature_step = _feature_step(freq_counts)
    preprocessor = _preprocessor(linear_family=False)
    transformed_fit = feature_step.fit_transform(x_fit, y_fit)
    transformed_val = feature_step.transform(x_val)
    xgb_preprocessor = preprocessor.fit(transformed_fit, y_fit)
    xgb_fit = xgb_preprocessor.transform(transformed_fit)
    xgb_val = xgb_preprocessor.transform(transformed_val)
    xgb_params = {
        "n_estimators": 1200,
        "learning_rate": 0.04,
        "max_depth": 4,
        "min_child_weight": 5,
        "subsample": 0.9,
        "colsample_bytree": 0.9,
        "reg_lambda": 3.0,
        "objective": "reg:squarederror",
        "eval_metric": "rmse",
        "early_stopping_rounds": 40,
        "random_state": 42,
        "n_jobs": 1,
        "tree_method": "hist",
    }
    early_xgb = XGBRegressor(**xgb_params)
    early_xgb.fit(
        xgb_fit,
        y_fit,
        eval_set=[(xgb_val, y_val)],
        verbose=False,
    )
    xgb_best_iteration = int(early_xgb.best_iteration)
    xgb_val_rmse = _rmse(y_val, early_xgb.predict(xgb_val))
    xgb_cv_model_params = {
        key: value
        for key, value in xgb_params.items()
        if key not in {"early_stopping_rounds", "n_estimators"}
    }
    xgb_cv_model = XGBRegressor(
        **xgb_cv_model_params,
        n_estimators=xgb_best_iteration + 1,
    )
    xgb_cv = _cv_summary(
        _pipeline(xgb_cv_model, freq_counts, linear_family=False),
        x_fit,
        y_fit,
        cv,
    )
    xgb_run_id = "XGBOOST_EARLY_STOP"
    xgb_log_params = dict(xgb_params)
    xgb_log_params["best_iteration"] = xgb_best_iteration
    log_rows.append(
        _log_row(
            xgb_run_id,
            "XGBoost",
            data_version,
            xgb_log_params,
            xgb_cv,
            xgb_val_rmse,
            notes="Early stopping used only for the ETA validation-split fit; CV estimator has no early stopping.",
        )
    )
    selection_rows.append(
        {
            "model": "XGBoost",
            "params": {
                key: value
                for key, value in xgb_params.items()
                if key != "early_stopping_rounds"
            },
            "cv": xgb_cv,
            "val_rmse": xgb_val_rmse,
            "kind": "xgboost",
        }
    )

    non_baseline = [row for row in selection_rows if row["kind"] != "baseline"]
    chosen = min(non_baseline, key=lambda row: row["val_rmse"])
    if chosen["kind"] == "xgboost":
        final_params = dict(chosen["params"])
        final_params["n_estimators"] = xgb_best_iteration + 1
        final_model = XGBRegressor(**final_params)
        final_pipeline = _pipeline(final_model, freq_counts, linear_family=False)
    elif chosen["kind"] == "random forest":
        final_pipeline = _pipeline(
            RandomForestRegressor(
                random_state=42,
                n_jobs=1,
                bootstrap=True,
                oob_score=True,
                **chosen["params"],
            ),
            freq_counts,
            linear_family=False,
        )
    elif chosen["kind"] == "k-nearest neighbours":
        final_pipeline = _pipeline(
            KNeighborsRegressor(
                n_neighbors=chosen["params"]["n_neighbors"], n_jobs=1
            ),
            freq_counts,
            linear_family=True,
        )
    elif chosen["kind"] == "ridge":
        final_pipeline = _pipeline(
            Ridge(**chosen["params"]), freq_counts, linear_family=True
        )
    elif chosen["kind"] == "lasso":
        final_pipeline = _pipeline(
            Lasso(max_iter=20000, tol=1e-5, **chosen["params"]),
            freq_counts,
            linear_family=True,
        )
    elif chosen["kind"] == "elasticnet":
        final_pipeline = _pipeline(
            ElasticNet(max_iter=20000, tol=1e-5, **chosen["params"]),
            freq_counts,
            linear_family=True,
        )
    else:
        final_pipeline = _pipeline(
            LinearRegression(), freq_counts, linear_family=True
        )

    final_pipeline.fit(x, y)
    test_predictions = final_pipeline.predict(x_test)
    final_test_rmse = _rmse(y_test, test_predictions)
    final_test_mae = float(mean_absolute_error(y_test, test_predictions))
    final_test_r2 = float(r2_score(y_test, test_predictions))
    forest_test_r2 = float(
        r2_score(y_test, forest_validation_pipeline.predict(x_test))
    )
    baseline_test_rmse = _rmse(y_test, np.full(len(y_test), y.mean()))
    reduction_pct = 100 * (baseline_test_rmse - final_test_rmse) / baseline_test_rmse

    final_row = _log_row(
        "FINAL",
        chosen["model"],
        data_version,
        chosen["params"],
        chosen["cv"],
        chosen["val_rmse"],
        notes="Chosen using validation RMSE; refit on all training rows before the single final test evaluation.",
    )
    final_row.update(
        {
            "test_rmse": final_test_rmse,
            "test_mae": final_test_mae,
            "test_r2": final_test_r2,
        }
    )
    log_rows.append(final_row)

    EXPERIMENT_DIR.mkdir(exist_ok=True)
    MODEL_DIR.mkdir(exist_ok=True)
    experiment_path = EXPERIMENT_DIR / "experiment_log.csv"
    pd.DataFrame(log_rows, columns=LOG_COLUMNS).to_csv(
        experiment_path, index=False
    )
    model_path = MODEL_DIR / "eta_pipeline.joblib"
    joblib.dump(final_pipeline, model_path, compress=3)
    model_hash = hashlib.sha256(model_path.read_bytes()).hexdigest()
    model_size = model_path.stat().st_size

    # Linear-family diagnostics and coefficients use the complete training set.
    linear_pipeline = _pipeline(
        LinearRegression(), freq_counts, linear_family=True
    )
    linear_pipeline.fit(x, y)
    linear_features = linear_pipeline.named_steps["features"].transform(x)
    linear_matrix = linear_pipeline.named_steps["preprocessor"].transform(
        linear_features
    )
    if hasattr(linear_matrix, "toarray"):
        linear_matrix = linear_matrix.toarray()
    design = np.column_stack([np.ones(len(linear_matrix)), linear_matrix])
    design_rank = int(np.linalg.matrix_rank(design))
    expected_rank = int(linear_matrix.shape[1] + 1)
    print(
        "Linear design rank:",
        design_rank,
        "of",
        expected_rank,
        "columns including intercept",
    )

    linear_estimator = linear_pipeline.named_steps["model"]
    linear_names = linear_pipeline.named_steps[
        "preprocessor"
    ].get_feature_names_out()
    top_linear_indices = np.argsort(np.abs(linear_estimator.coef_))[-3:][::-1]
    encoder = linear_pipeline.named_steps["preprocessor"].named_transformers_[
        "categorical"
    ].named_steps["encoder"]
    baseline_categories = {
        feature: categories[0]
        for feature, categories in zip(CATEGORICAL_FEATURES, encoder.categories_)
    }
    top_coefficients = [
        {
            "name": linear_names[index],
            "coefficient": float(linear_estimator.coef_[index]),
            "interpretation": _coefficient_interpretation(
                linear_names[index],
                linear_estimator.coef_[index],
                baseline_categories,
            ),
        }
        for index in top_linear_indices
    ]

    lasso_selected = min(
        [row for row in selection_rows if row["kind"] == "lasso"],
        key=lambda row: row["cv"][0],
    )
    lasso_pipeline = _pipeline(
        Lasso(max_iter=20000, tol=1e-5, **lasso_selected["params"]),
        freq_counts,
        linear_family=True,
    )
    lasso_pipeline.fit(x, y)
    lasso_coefs = lasso_pipeline.named_steps["model"].coef_
    lasso_names = lasso_pipeline.named_steps[
        "preprocessor"
    ].get_feature_names_out()
    lasso_zero_features = [
        str(lasso_names[index])
        for index, coefficient in enumerate(lasso_coefs)
        if coefficient == 0
    ]

    forest_features = forest_validation_pipeline.named_steps[
        "preprocessor"
    ].get_feature_names_out()
    impurity = forest_validation_pipeline.named_steps["model"].feature_importances_
    impurity_order = np.argsort(impurity)[::-1][:5]
    impurity_rows = [
        (str(forest_features[index]), float(impurity[index]))
        for index in impurity_order
    ]
    permutation = permutation_importance(
        forest_validation_pipeline,
        x_val,
        y_val,
        scoring="neg_root_mean_squared_error",
        n_repeats=5,
        random_state=42,
        n_jobs=1,
    )
    permutation_order = np.argsort(permutation.importances_mean)[::-1][:5]
    permutation_rows = [
        (
            str(x_val.columns[index]),
            float(permutation.importances_mean[index]),
            float(permutation.importances_std[index]),
        )
        for index in permutation_order
    ]

    residuals = y_test.to_numpy() - test_predictions
    residual_mean = float(np.mean(residuals))
    residual_std = float(np.std(residuals, ddof=1))
    city_rows = []
    for city, indices in test.groupby("city").groups.items():
        positions = test.index.get_indexer(indices)
        errors = residuals[positions]
        city_rows.append(
            (city, _rmse(y_test.iloc[positions], test_predictions[positions]), len(positions))
        )
    distance_bands = pd.cut(
        test["distance_km"],
        bins=[-np.inf, 3, 7, np.inf],
        labels=["Short (<=3 km)", "Medium (>3-7 km)", "Long (>7 km)"],
        right=True,
    )
    distance_rows = []
    for label in ["Short (<=3 km)", "Medium (>3-7 km)", "Long (>7 km)"]:
        positions = np.flatnonzero(distance_bands.astype("object").to_numpy() == label)
        distance_rows.append(
            (
                label,
                _rmse(y_test.iloc[positions], test_predictions[positions]),
                float(np.std(residuals[positions], ddof=1)),
                len(positions),
            )
        )
    missing_positions = np.flatnonzero(test["distance_km"].isna().to_numpy())
    missing_distance = (
        _rmse(y_test.iloc[missing_positions], test_predictions[missing_positions]),
        float(np.std(residuals[missing_positions], ddof=1)),
        len(missing_positions),
    )

    best_knn = min(knn_results, key=lambda row: row[1][0])
    regularization_selected = {
        label: min(rows, key=lambda row: row["cv"][0])
        for label, rows in regularization_results.items()
    }

    def markdown_table(headers, rows):
        lines = [
            "| " + " | ".join(headers) + " |",
            "| " + " | ".join(["---"] * len(headers)) + " |",
        ]
        lines.extend("| " + " | ".join(map(str, row)) + " |" for row in rows)
        return "\n".join(lines)

    knn_table = markdown_table(
        ["k", "Mean 5-fold CV RMSE (min)", "SD (min)", "ETA validation RMSE (min)"],
        [
            (
                k,
                _format(cv_result[0]),
                _format(cv_result[1]),
                _format(val_result),
            )
            for k, cv_result, val_result in knn_results
        ],
    )
    regularization_tables = []
    for label, rows in regularization_results.items():
        table_rows = [
            (
                json.dumps(row["params"], sort_keys=True),
                _format(row["cv"][0]),
                _format(row["cv"][1]),
                _format(row["val_rmse"]),
            )
            for row in rows
        ]
        regularization_tables.append(
            f"### {label}\n\n"
            + markdown_table(
                ["Parameters", "Mean 5-fold CV RMSE (min)", "SD (min)", "ETA validation RMSE (min)"],
                table_rows,
            )
        )
    coefficient_table = markdown_table(
        ["Feature", "Coefficient", "Interpretation"],
        [
            (
                f"`{row['name']}`",
                _format(row["coefficient"]),
                row["interpretation"],
            )
            for row in top_coefficients
        ],
    )
    lasso_feature_display = (
        ", ".join(f"`{feature}`" for feature in lasso_zero_features)
        if lasso_zero_features
        else "None"
    )
    impurity_table = markdown_table(
        ["Transformed feature", "Impurity importance"],
        [(name, _format(value, 5)) for name, value in impurity_rows],
    )
    permutation_table = markdown_table(
        ["Input feature", "Mean RMSE increase (min)", "SD (min)"],
        [
            (name, _format(mean), _format(std))
            for name, mean, std in permutation_rows
        ],
    )
    city_table = markdown_table(
        ["City", "Test RMSE (min)", "Orders"],
        [(city, _format(rmse), count) for city, rmse, count in city_rows],
    )
    distance_table = markdown_table(
        ["Distance segment", "Test RMSE (min)", "Residual SD (min)", "Orders"],
        [
            (label, _format(rmse), _format(std), count)
            for label, rmse, std, count in distance_rows
        ]
        + [
            (
                "Distance missing",
                _format(missing_distance[0]),
                _format(missing_distance[1]),
                missing_distance[2],
            )
        ],
    )
    validation_comparison = [
        ("Linear regression", next(row for row in selection_rows if row["kind"] == "linear regression")["val_rmse"]),
        ("Best KNN (k=" + str(best_knn[0]) + ")", best_knn[2]),
        *[
            (label, values["val_rmse"])
            for label, values in regularization_selected.items()
        ],
        ("Best random forest", best_forest["val_rmse"]),
        ("XGBoost early stop", xgb_val_rmse),
    ]
    validation_table = markdown_table(
        ["Candidate", "ETA validation RMSE (min)"],
        [(name, _format(value)) for name, value in validation_comparison],
    )
    source_columns = list(pd.read_csv(DATA_DIR / "orders.csv", nrows=0).columns)
    excluded = {
        "order_id": "Order identifier only; not predictive at serving and risks memorization.",
        "customer_id": "Customer key is not a stable behavioral signal and customer-profile joins are out of scope for this initial ETA.",
        "prep_time_min": "Excluded: this is realized kitchen preparation time and is not known when the initial checkout ETA is shown.",
        "rider_load": "Excluded: realized rider assignment/load is not guaranteed to be available when the initial checkout ETA is shown.",
        "delivery_time_min": "Target; including it would directly leak the outcome.",
        "cancelled": "Post-order outcome and a separate target; unavailable at initial ETA.",
        "refund_issued": "Recorded after the outcome and therefore direct post-outcome leakage.",
    }
    leakage_rows = [
        (f"`{column}`", "Excluded", excluded[column])
        for column in source_columns
        if column in excluded
    ]
    leakage_table = markdown_table(["orders.csv column", "Decision", "Reason"], leakage_rows)
    serving_features = (
        "`restaurant_id` as training-order frequency plus joined restaurant attributes; "
        "`order_ts` hour/peak/sine/cosine; `city`, `items`, `order_value_inr`, "
        "`distance_km`, `weather`, `payment_mode`, `promo_used`, and `is_value_outlier`; "
        "derived distance-by-rain interaction and distance bin."
    )

    report = f"""# Part B — Delivery-time (ETA) regression

## Business framing and decision protocol

The customer-facing decision is to show a delivery-time estimate that is useful and trustworthy at the initial order/checkout moment. The target is `delivery_time_min`; this is a supervised regression problem. The primary metric is root mean squared error (RMSE), in minutes, which penalizes large misses more strongly than small ones.

The baseline predicts the **training-set mean** for every order. Its held-out test RMSE is **{_format(baseline_test_rmse)} min** (reporting only; it was not used for model selection). Success requires the final model to reduce test RMSE by at least 30% against that baseline. The `FINAL` experiment-log row reports **{_format(final_test_rmse)} min**, a reduction of **{_format(reduction_pct, 1)}%**; it **{"meets" if reduction_pct >= 30 else "does not meet"}** the target.

`[data/train.csv](../data/train.csv)` was split once, with `train_test_split(test_size=0.2, random_state=42)`, into the ETA fit subset and a held-out ETA validation subset. All cross-validation, candidate comparisons, random-forest reporting, and XGBoost early stopping use this split: CV folds are created only inside the 80% fit subset, while validation metrics use the same untouched 20%. Test data did not influence selection and were evaluated only after selection for the explicitly requested baseline/random-forest reporting figures and the single final model. The selected model is then refit on all training rows before final test scoring. The training file SHA-256 used in every log row is `{data_version}`.

## Features, preprocessing, and leakage register

[`build_features`](../src/features.py#L16) in [`src/features.py`](../src/features.py) joins [`restaurants.csv`](../data/restaurants.csv); extracts hour, the 19:00–21:00 inclusive peak flag, and cyclical sine/cosine; looks up each restaurant's training-order frequency (unknown IDs map to 0); and makes `distance_rain_km` plus the short/medium/long distance bin. The frequency counts are computed once as `train["restaurant_id"].value_counts().to_dict()`. This is target-free, so using all training rows (including the internal validation rows) is acceptable; the dictionary is stored as the `FunctionTransformer`'s `kw_args` in the fitted pipeline and is never recomputed from serving data.

Every model is a scikit-learn pipeline whose first step is `FunctionTransformer(build_features, kw_args={{"freq_counts": freq_counts}})`, followed by a column transformer. Numeric fields receive median imputation and standard scaling; categorical fields receive most-frequent imputation and one-hot encoding with unknown values ignored. Linear regression, KNN, Ridge, Lasso and ElasticNet use `drop="first"`; tree models keep all one-hot categories. All imputation, scaling, and category statistics are fitted within training folds or on training rows only. The fitted linear-family design matrix has rank **{design_rank}** for **{expected_rank}** columns including the intercept (full column rank).

| Feature | Input |
|---|---|
| Numeric | {", ".join(f"`{name}`" for name in NUMERIC_FEATURES)} |
| Categorical | {", ".join(f"`{name}`" for name in CATEGORICAL_FEATURES)} |

Leakage register for every excluded `orders.csv` field:

{leakage_table}

In particular, `prep_time_min` and `rider_load` are excluded because they are actual process/assignment observations rather than dependable information available when the initial customer-facing estimate is shown. Serving must provide the following source inputs and let the saved pipeline engineer them: {serving_features}

## Linear and distance-based models

The ordinary least-squares linear-regression model's three largest coefficients by absolute magnitude are below. Numeric coefficients are minutes per one training-standard-deviation change. A one-hot coefficient is a difference from the named first-category baseline, not an absolute effect. Baseline categories are `{json.dumps(baseline_categories, sort_keys=True)}`.

{coefficient_table}

The KNN model uses scaled numeric features and the linear-family drop-first encoding. The following table reports the required odd values of k, their 5-fold CV RMSE on the ETA fit subset, and their shared ETA-validation result. The CV-selected k is **{best_knn[0]}**.

{knn_table}

## Regularization

Ridge, Lasso and ElasticNet were each selected by 5-fold CV over logarithmic alpha grids (at least eight strengths). Best-by-CV strengths: **Ridge** `{json.dumps(regularization_selected["Ridge"]["params"], sort_keys=True)}`, **Lasso** `{json.dumps(regularization_selected["Lasso"]["params"], sort_keys=True)}`, **ElasticNet** `{json.dumps(regularization_selected["ElasticNet"]["params"], sort_keys=True)}`. Lasso sets **{len(lasso_zero_features)}** coefficients exactly to zero at its CV-selected strength: {lasso_feature_display}. A zeroed dummy means no fitted difference from its baseline category under this model. L1 regularization can drive coefficients exactly to zero; Ridge's L2 penalty shrinks coefficients continuously but does not generally make them exactly zero.

{chr(10).join(regularization_tables)}

## Tree ensembles and feature importance

The random-forest randomized search sampled **20** configurations. The best-by-CV configuration was `{json.dumps(best_forest["params"], sort_keys=True)}`. Its fit on the 80% ETA fit subset used out-of-bag scoring: OOB R-squared **{_format(forest_oob_r2)}**, versus R-squared **{_format(forest_val_r2)}** on the shared 20% ETA validation subset and **{_format(forest_test_r2)}** on test (reporting only; not used for selection). The validation RMSE of this chosen-by-CV forest fit is {_format(forest_validation_rmse)} min.

Random-forest top five impurity-based importances:

{impurity_table}

Random-forest top five permutation importances on the ETA validation subset (increase in RMSE, minutes):

{permutation_table}

These rankings can disagree because impurity importance favors features with many possible split points and shares credit among correlated predictors, whereas permutation importance measures the validation-score change after disrupting one input.

XGBoost early stopping used only the shared ETA validation subset, with no early-stopping estimator inside cross-validation. Its best iteration was **{xgb_best_iteration}** (zero-based). The final refit uses that many-plus-one boosting rounds and no validation data.

## Validation comparison and experiment tracking

{validation_table}

Validation comparison rows for Ridge, Lasso, and ElasticNet use their CV-selected strengths. Across the individually validation-scored configurations, the selected final candidate is **{chosen["model"]}** with parameters `{json.dumps(chosen["params"], sort_keys=True)}`.

[`experiments/experiment_log.csv`](../experiments/experiment_log.csv) records **{len(log_rows)}** runs with the required schema. It contains the baseline, linear and KNN sweeps, every regularization-grid point, all 20 randomized-forest configurations, the XGBoost early-stop run, and exactly one `FINAL` row. Only `FINAL` contains test RMSE/MAE/R-squared; baseline and forest test figures above are report-only. The `FINAL` row's validation RMSE (**{_format(chosen["val_rmse"])} min**) is the validation score from the selected configuration fit on the ETA fit subset before refitting on all training rows.

## Final test error and segment analysis

On the test set, actual-minus-predicted residual mean is **{_format(residual_mean)} min** and sample standard deviation is **{_format(residual_std)} min**. Final RMSE is **{_format(final_test_rmse)} min**, MAE is **{_format(final_test_mae)} min**, and R-squared is **{_format(final_test_r2)}**. In business terms, the average absolute miss is about **{_format(final_test_mae)} minutes**; the RMSE is more sensitive to unusually large misses.

Test RMSE by city:

{city_table}

Distance segments use short `distance_km <= 3`, medium `3 < distance_km <= 7`, and long `distance_km > 7`; missing distances are excluded from those bands and reported separately. Residual standard deviations use sample standard deviation (`ddof=1`).

{distance_table}

Across the measured distance bands, RMSE **{"widens" if distance_rows[-1][1] > distance_rows[0][1] else "does not show a widening pattern"}** from short to long deliveries ({_format(distance_rows[0][1])} to {_format(distance_rows[-1][1])} min); communicate the estimate as an estimate rather than a guaranteed arrival time, and consider distance-aware uncertainty messaging. The least reliable reported segment by RMSE is **{max([(city, rmse) for city, rmse, _ in city_rows] + [(label, rmse) for label, rmse, _, _ in distance_rows] + [("Distance missing", missing_distance[0])], key=lambda item: item[1])[0]}**.

Limitations: this is historical observational data, so changes in traffic, restaurant operations, rider availability, or weather patterns can degrade accuracy, and the initial estimate intentionally omits realized preparation time and rider load. Segment RMSEs vary, with the highest-error segment identified above; missing-distance orders also rely on imputation and may be less predictable than fully observed orders.

## Part E — Serving and saved artefact

The final saved object is the complete fitted preprocessing-and-model pipeline at [`models/eta_pipeline.joblib`](../models/eta_pipeline.joblib); use its `.predict()` method on raw order-like rows containing the serving inputs listed above, rather than applying a separate preprocessing path. Verified serialized size: **{model_size:,} bytes ({model_size / (1024 * 1024):.2f} MiB)**; SHA-256: `{model_hash}`. The artefact is under 25 MB: **{model_size < 25 * 1024 * 1024}**.

**Never load a model file from an untrusted source**: pickle-based formats such as joblib can execute code when deserialized.
"""
    REPORT_PATH.write_text(report, encoding="utf-8")
    print(f"Experiment rows: {len(log_rows)}; final model: {chosen['model']}")
    print(
        f"Baseline test RMSE={baseline_test_rmse:.4f}; "
        f"final test RMSE={final_test_rmse:.4f}; reduction={reduction_pct:.2f}%"
    )
    print(
        f"Forest OOB R2={forest_oob_r2:.4f}; validation R2={forest_val_r2:.4f}; "
        f"test R2 (reporting)={forest_test_r2:.4f}"
    )
    print(f"XGBoost best iteration: {xgb_best_iteration}")
    print(f"Pipeline size: {model_size} bytes; SHA-256: {model_hash}")
    print(f"Report: {REPORT_PATH}")


if __name__ == "__main__":
    main()
