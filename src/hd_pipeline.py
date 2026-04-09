import json
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier


RANDOM_STATE = 42
ARTIFACTS_DIR = Path("artifacts")
LABEL_MAP = {0: "Healthy", 1: "At Risk", 2: "Disease"}
FEATURES = [
    "cag_repeat_count",
    "movement_symptoms",
    "cognitive_decline",
    "behavioral_changes",
    "htt_gene_mutation",
]
TARGET = "target"


def generate_synthetic_dataset(
    n_samples: int = 3000,
    missing_rate: float = 0.03,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Generate clinically plausible synthetic Huntington's dataset."""
    rng = np.random.default_rng(random_state)

    class_probs = [0.5, 0.2, 0.3]  # Healthy, At Risk, Disease
    target = rng.choice([0, 1, 2], size=n_samples, p=class_probs)

    cag_repeat_count = np.zeros(n_samples)
    movement_symptoms = np.zeros(n_samples, dtype=int)
    cognitive_decline = np.zeros(n_samples, dtype=int)
    behavioral_changes = np.zeros(n_samples, dtype=int)
    htt_gene_mutation = np.zeros(n_samples, dtype=int)

    for i, cls in enumerate(target):
        if cls == 0:
            cag = int(np.clip(rng.normal(21, 3), 10, 26))
            move = rng.choice([0, 1, 2], p=[0.86, 0.12, 0.02])
            cog = rng.choice([0, 1, 2], p=[0.86, 0.12, 0.02])
            beh = rng.choice([0, 1, 2], p=[0.84, 0.14, 0.02])
            mut = rng.choice([0, 1], p=[0.96, 0.04])
        elif cls == 1:
            cag = int(np.clip(rng.normal(31, 2.5), 27, 35))
            move = rng.choice([0, 1, 2], p=[0.55, 0.35, 0.10])
            cog = rng.choice([0, 1, 2], p=[0.58, 0.32, 0.10])
            beh = rng.choice([0, 1, 2], p=[0.52, 0.35, 0.13])
            mut = rng.choice([0, 1], p=[0.58, 0.42])
        else:
            cag = int(np.clip(rng.normal(44, 4), 36, 70))
            move = rng.choice([0, 1, 2], p=[0.12, 0.38, 0.50])
            cog = rng.choice([0, 1, 2], p=[0.10, 0.40, 0.50])
            beh = rng.choice([0, 1, 2], p=[0.14, 0.42, 0.44])
            mut = rng.choice([0, 1], p=[0.12, 0.88])

        cag_repeat_count[i] = cag
        movement_symptoms[i] = move
        cognitive_decline[i] = cog
        behavioral_changes[i] = beh
        htt_gene_mutation[i] = mut

    df = pd.DataFrame(
        {
            "cag_repeat_count": cag_repeat_count,
            "movement_symptoms": movement_symptoms,
            "cognitive_decline": cognitive_decline,
            "behavioral_changes": behavioral_changes,
            "htt_gene_mutation": htt_gene_mutation,
            "target": target,
        }
    )

    # Inject controlled missingness to test robustness of preprocessing.
    for col in FEATURES:
        missing_mask = rng.random(n_samples) < missing_rate
        df.loc[missing_mask, col] = np.nan

    return df


def basic_eda(df: pd.DataFrame, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(8, 4))
    sns.countplot(x="target", data=df)
    plt.title("Target Class Distribution")
    plt.xlabel("Target (0=Healthy, 1=At Risk, 2=Disease)")
    plt.tight_layout()
    plt.savefig(output_dir / "eda_target_distribution.png", dpi=150)
    plt.close()

    plt.figure(figsize=(8, 4))
    sns.histplot(df["cag_repeat_count"], bins=35, kde=True)
    plt.title("CAG Repeat Count Distribution")
    plt.tight_layout()
    plt.savefig(output_dir / "eda_cag_distribution.png", dpi=150)
    plt.close()

    corr_df = df[FEATURES + [TARGET]].copy()
    corr_df = corr_df.fillna(corr_df.median(numeric_only=True))
    corr = corr_df.corr(numeric_only=True)

    plt.figure(figsize=(8, 6))
    sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f")
    plt.title("Feature Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(output_dir / "eda_correlation_heatmap.png", dpi=150)
    plt.close()

    corr.to_csv(output_dir / "feature_correlation.csv")


def select_features(X_train: pd.DataFrame, y_train: pd.Series) -> Tuple[List[str], pd.DataFrame]:
    """Select informative features using mutual information and domain safeguards."""
    imputer = SimpleImputer(strategy="median")
    X_imputed = imputer.fit_transform(X_train)

    mi_scores = mutual_info_classif(
        X_imputed,
        y_train,
        discrete_features=[False, True, True, True, True],
        random_state=RANDOM_STATE,
    )
    mi_df = pd.DataFrame({"feature": X_train.columns, "mutual_information": mi_scores})
    mi_df = mi_df.sort_values("mutual_information", ascending=False).reset_index(drop=True)

    threshold = mi_df["mutual_information"].median()
    selected = mi_df.loc[mi_df["mutual_information"] >= threshold, "feature"].tolist()

    # Keep clinically central genetic marker regardless of score drift.
    if "cag_repeat_count" not in selected:
        selected.append("cag_repeat_count")

    return selected, mi_df


def build_model_pipelines(selected_features: List[str]) -> Dict[str, Pipeline]:
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[("num", numeric_transformer, selected_features)]
    )

    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=2000, random_state=RANDOM_STATE
        ),
        "Decision Tree": DecisionTreeClassifier(random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(random_state=RANDOM_STATE),
        "Gradient Boosting": GradientBoostingClassifier(random_state=RANDOM_STATE),
    }

    pipelines = {
        name: Pipeline(steps=[("preprocessor", preprocessor), ("model", model)])
        for name, model in models.items()
    }

    return pipelines


def evaluate_models(
    pipelines: Dict[str, Pipeline],
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
) -> Tuple[pd.DataFrame, Dict[str, np.ndarray]]:
    rows = []
    confusion_matrices = {}

    for name, pipeline in pipelines.items():
        pipeline.fit(X_train, y_train)
        preds = pipeline.predict(X_test)

        acc = accuracy_score(y_test, preds)
        precision = precision_score(y_test, preds, average="weighted", zero_division=0)
        recall = recall_score(y_test, preds, average="weighted", zero_division=0)
        f1 = f1_score(y_test, preds, average="weighted", zero_division=0)

        rows.append(
            {
                "model": name,
                "accuracy": acc,
                "precision_weighted": precision,
                "recall_weighted": recall,
                "f1_weighted": f1,
            }
        )
        confusion_matrices[name] = confusion_matrix(y_test, preds, labels=[0, 1, 2])

    results_df = pd.DataFrame(rows).sort_values("f1_weighted", ascending=False)
    return results_df, confusion_matrices


def tune_top_models(
    selected_features: List[str],
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> Tuple[str, Pipeline, Dict[str, float], GridSearchCV]:
    pipelines = build_model_pipelines(selected_features)

    search_spaces = {
        "Logistic Regression": {
            "model__C": [0.1, 1.0, 5.0, 10.0],
            "model__solver": ["lbfgs"],
        },
        "Decision Tree": {
            "model__max_depth": [3, 5, 8, None],
            "model__min_samples_split": [2, 5, 10],
            "model__min_samples_leaf": [1, 2, 4],
        },
        "Random Forest": {
            "model__n_estimators": [150, 300],
            "model__max_depth": [None, 8, 14],
            "model__min_samples_split": [2, 5],
        },
        "Gradient Boosting": {
            "model__n_estimators": [100, 200],
            "model__learning_rate": [0.03, 0.05, 0.1],
            "model__max_depth": [2, 3],
        },
    }

    best_score = -1.0
    best_model_name = ""
    best_pipeline = None
    best_search = None

    for name, pipeline in pipelines.items():
        grid = GridSearchCV(
            estimator=pipeline,
            param_grid=search_spaces[name],
            scoring="f1_weighted",
            cv=5,
            n_jobs=-1,
        )
        grid.fit(X_train, y_train)

        if grid.best_score_ > best_score:
            best_score = grid.best_score_
            best_model_name = name
            best_pipeline = grid.best_estimator_
            best_search = grid

    cv_scores = cross_val_score(
        best_pipeline,
        X_train,
        y_train,
        cv=5,
        scoring="f1_weighted",
        n_jobs=-1,
    )

    cv_summary = {
        "cv_f1_weighted_mean": float(np.mean(cv_scores)),
        "cv_f1_weighted_std": float(np.std(cv_scores)),
        "grid_best_f1_weighted": float(best_score),
    }

    return best_model_name, best_pipeline, cv_summary, best_search


def explain_feature_importance(
    trained_pipeline: Pipeline, selected_features: List[str]
) -> pd.DataFrame:
    model = trained_pipeline.named_steps["model"]

    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
        importance_df = pd.DataFrame(
            {"feature": selected_features, "importance": importances}
        )
    elif hasattr(model, "coef_"):
        coef = np.abs(model.coef_).mean(axis=0)
        importance_df = pd.DataFrame({"feature": selected_features, "importance": coef})
    else:
        importance_df = pd.DataFrame(
            {"feature": selected_features, "importance": np.nan}
        )

    importance_df = importance_df.sort_values("importance", ascending=False)
    return importance_df


def clinical_explanation(record: pd.Series, pred_label: int) -> str:
    cag = record["cag_repeat_count"]
    movement = record["movement_symptoms"]
    cognitive = record["cognitive_decline"]
    behavioral = record["behavioral_changes"]
    mutation = record["htt_gene_mutation"]

    reasons = []

    if pd.notna(cag):
        if cag >= 36:
            reasons.append("CAG repeat count is in disease-associated range (>=36)")
        elif cag >= 27:
            reasons.append("CAG repeat count is in the at-risk range (27-35)")
        else:
            reasons.append("CAG repeat count is in healthy range (<27)")

    symptom_burden = np.nansum([movement, cognitive, behavioral])
    if symptom_burden >= 4:
        reasons.append("combined symptom burden is high")
    elif symptom_burden >= 2:
        reasons.append("combined symptom burden is moderate")
    else:
        reasons.append("combined symptom burden is low")

    if mutation == 1:
        reasons.append("HTT mutation marker is present")
    elif mutation == 0:
        reasons.append("HTT mutation marker is absent")

    reasons.append(f"model predicted class: {LABEL_MAP[pred_label]}")
    return "; ".join(reasons)


def save_outputs(
    df: pd.DataFrame,
    selected_features: List[str],
    mi_df: pd.DataFrame,
    benchmark_df: pd.DataFrame,
    confusion_matrices: Dict[str, np.ndarray],
    best_model_name: str,
    best_pipeline: Pipeline,
    cv_summary: Dict[str, float],
    best_search: GridSearchCV,
    X_test_full: pd.DataFrame,
    y_test: pd.Series,
) -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    # Persist benchmark artifacts.
    benchmark_df.to_csv(ARTIFACTS_DIR / "model_benchmark.csv", index=False)
    mi_df.to_csv(ARTIFACTS_DIR / "feature_selection_scores.csv", index=False)
    pd.DataFrame(
        confusion_matrices[benchmark_df.iloc[0]["model"]],
        index=["True_Healthy", "True_At_Risk", "True_Disease"],
        columns=["Pred_Healthy", "Pred_At_Risk", "Pred_Disease"],
    ).to_csv(ARTIFACTS_DIR / "confusion_matrix_baseline_best.csv")

    X_test_selected = X_test_full[selected_features]
    tuned_preds = best_pipeline.predict(X_test_selected)
    tuned_conf_matrix = confusion_matrix(y_test, tuned_preds, labels=[0, 1, 2])
    pd.DataFrame(
        tuned_conf_matrix,
        index=["True_Healthy", "True_At_Risk", "True_Disease"],
        columns=["Pred_Healthy", "Pred_At_Risk", "Pred_Disease"],
    ).to_csv(ARTIFACTS_DIR / "confusion_matrix_tuned_best.csv")

    report = classification_report(
        y_test, tuned_preds, target_names=["Healthy", "At Risk", "Disease"]
    )
    (ARTIFACTS_DIR / "classification_report.txt").write_text(report, encoding="utf-8")

    # Explainability artifacts.
    importance_df = explain_feature_importance(best_pipeline, selected_features)
    importance_df.to_csv(ARTIFACTS_DIR / "feature_importance.csv", index=False)

    plt.figure(figsize=(8, 4))
    sns.barplot(data=importance_df, x="importance", y="feature")
    plt.title(f"Feature Importance ({best_model_name})")
    plt.tight_layout()
    plt.savefig(ARTIFACTS_DIR / "feature_importance.png", dpi=150)
    plt.close()

    # Save model and metadata.
    joblib.dump(best_pipeline, ARTIFACTS_DIR / "best_model.joblib")

    metadata = {
        "best_model": best_model_name,
        "selected_features": selected_features,
        "label_map": LABEL_MAP,
        "cross_validation": cv_summary,
        "best_params": best_search.best_params_,
    }
    (ARTIFACTS_DIR / "model_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )

    # Example predictions for reproducible demonstration.
    demo_rows_full = X_test_full.head(8).copy()
    demo_rows_for_pred = demo_rows_full[selected_features].copy()
    demo_preds = best_pipeline.predict(demo_rows_for_pred)
    if hasattr(best_pipeline, "predict_proba"):
        demo_probas = best_pipeline.predict_proba(demo_rows_for_pred)
    else:
        demo_probas = None

    demo_output = demo_rows_full.copy()
    demo_output["predicted_label"] = demo_preds
    demo_output["predicted_class"] = [LABEL_MAP[x] for x in demo_preds]

    if demo_probas is not None:
        demo_output["proba_healthy"] = demo_probas[:, 0]
        demo_output["proba_at_risk"] = demo_probas[:, 1]
        demo_output["proba_disease"] = demo_probas[:, 2]

    demo_output["explanation"] = [
        clinical_explanation(demo_rows_full.iloc[i], int(demo_preds[i]))
        for i in range(len(demo_rows_full))
    ]
    demo_output.to_csv(ARTIFACTS_DIR / "example_predictions.csv", index=False)

    # Save training data snapshot for traceability.
    df.to_csv(ARTIFACTS_DIR / "synthetic_huntington_dataset.csv", index=False)


def main() -> None:
    print("Generating synthetic Huntington's dataset...")
    df = generate_synthetic_dataset(n_samples=3000)

    print("Running EDA and saving visuals...")
    basic_eda(df, ARTIFACTS_DIR)

    X = df[FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    print("Selecting informative features...")
    selected_features, mi_df = select_features(X_train, y_train)
    print(f"Selected features: {selected_features}")

    X_train_sel = X_train[selected_features]
    X_test_sel = X_test[selected_features]

    print("Benchmarking baseline models...")
    pipelines = build_model_pipelines(selected_features)
    benchmark_df, confusion_matrices = evaluate_models(
        pipelines, X_train_sel, X_test_sel, y_train, y_test
    )
    print(benchmark_df)

    print("Tuning models with GridSearchCV and cross-validation...")
    best_model_name, best_pipeline, cv_summary, best_search = tune_top_models(
        selected_features, X_train_sel, y_train
    )
    print(f"Best tuned model: {best_model_name}")
    print(f"CV Summary: {cv_summary}")

    print("Saving artifacts and explainability outputs...")
    save_outputs(
        df=df,
        selected_features=selected_features,
        mi_df=mi_df,
        benchmark_df=benchmark_df,
        confusion_matrices=confusion_matrices,
        best_model_name=best_model_name,
        best_pipeline=best_pipeline,
        cv_summary=cv_summary,
        best_search=best_search,
        X_test_full=X_test,
        y_test=y_test,
    )

    print("Pipeline complete. Artifacts stored in ./artifacts")


if __name__ == "__main__":
    main()
