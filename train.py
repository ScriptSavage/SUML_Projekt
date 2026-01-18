import json
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    roc_auc_score,
    precision_recall_curve,
)
from sklearn.ensemble import RandomForestClassifier
import joblib


DATA_PATH = "loan_data.csv"
MODEL_PATH = Path("loan_model.joblib")
META_PATH = Path("loan_model_meta.json")

RANDOM_STATE = 42
LABEL = "loan_status"

APPROVED_LABEL = 1

CATEGORICAL_COLUMNS = [
    "person_gender",
    "person_education",
    "person_home_ownership",
    "loan_intent",
    "previous_loan_defaults_on_file",
]

NUMERIC_COLUMNS = [
    "person_age",
    "person_income",
    "person_emp_exp",
    "loan_amnt",
    "cb_person_cred_hist_length",
    "credit_score",
    "loan_percent_income",
]

FEATURES = NUMERIC_COLUMNS + CATEGORICAL_COLUMNS

FORCE_TRAIN = True


def to_jsonable(x):
    import numpy as np

    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, (np.ndarray,)):
        return x.tolist()
    if isinstance(x, dict):
        return {str(k): to_jsonable(v) for k, v in x.items()}
    if isinstance(x, list):
        return [to_jsonable(v) for v in x]
    return x


def prepare_df(df: pd.DataFrame) -> pd.DataFrame:
    if "loan_percent_income" not in df.columns:
        df["loan_percent_income"] = (df["loan_amnt"] / df["person_income"]) * 100

    for c in NUMERIC_COLUMNS:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    for c in CATEGORICAL_COLUMNS:
        if c in df.columns:
            df[c] = df[c].astype("string")


    df[LABEL] = pd.to_numeric(df[LABEL], errors="coerce").astype(int)
    return df


def proba_for_label(pipe, X: pd.DataFrame, label=1) -> np.ndarray:
    classes = pipe.named_steps["model"].classes_
    idx = int(np.where(classes == label)[0][0])
    return pipe.predict_proba(X)[:, idx]


def choose_threshold_max_f1(y_true_bin: np.ndarray, proba_pos: np.ndarray):

    precision, recall, thresholds = precision_recall_curve(y_true_bin, proba_pos)

    if len(thresholds) == 0:
        return 0.5, 0.0, 0.0, 0.0

    precision_t = precision[1:]
    recall_t = recall[1:]

    f1_t = (2 * precision_t * recall_t) / (precision_t + recall_t + 1e-12)
    best_i = int(np.nanargmax(f1_t))

    best_threshold = float(thresholds[best_i])
    best_prec = float(precision_t[best_i])
    best_rec = float(recall_t[best_i])
    best_f1 = float(f1_t[best_i])

    return best_threshold, best_prec, best_rec, best_f1


def main():
    if MODEL_PATH.exists() and not FORCE_TRAIN:
        print(f"[OK] Model już istnieje: {MODEL_PATH}. Ustaw FORCE_TRAIN=True aby trenować ponownie.")
        return

    df = pd.read_csv(DATA_PATH)
    df = prepare_df(df)



    X = df[FEATURES].copy()
    y = df[LABEL].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
    ])

    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_COLUMNS),
            ("cat", categorical_transformer, CATEGORICAL_COLUMNS),
        ]
    )

    model = RandomForestClassifier(
        n_estimators=400,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        class_weight="balanced",
        min_samples_leaf=2,
    )

    pipe = Pipeline(steps=[
        ("preprocess", preprocessor),
        ("model", model),
    ])

    pipe.fit(X_train, y_train)

    y_test_bin = (y_test.to_numpy() == APPROVED_LABEL).astype(int)

    y_proba = proba_for_label(pipe, X_test, label=APPROVED_LABEL)

    best_thr, best_prec, best_rec, best_f1 = choose_threshold_max_f1(y_test_bin, y_proba)

    y_pred_thr = (y_proba >= best_thr).astype(int)

    metrics = {
        "accuracy": float(accuracy_score(y_test_bin, y_pred_thr)),
        "balanced_accuracy": float(balanced_accuracy_score(y_test_bin, y_pred_thr)),
        "roc_auc": float(roc_auc_score(y_test_bin, y_proba)),
        "classes_": [int(c) for c in pipe.named_steps["model"].classes_],
        "approved_label": int(APPROVED_LABEL),
        "best_threshold": float(best_thr),
        "best_threshold_objective": "max_f1(approved)",
        "best_threshold_precision": float(best_prec),
        "best_threshold_recall": float(best_rec),
        "best_threshold_f1": float(best_f1),
        "features": FEATURES,
        "numeric_columns": NUMERIC_COLUMNS,
        "categorical_columns": CATEGORICAL_COLUMNS,
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "class1_share": float(df[LABEL].mean()),
        "random_state": int(RANDOM_STATE),
    }

    joblib.dump(pipe, MODEL_PATH)
    META_PATH.write_text(json.dumps(to_jsonable(metrics), indent=2), encoding="utf-8")

    print("[OK] Zapisano model:", MODEL_PATH)
    print("[OK] Zapisano metryki + próg:", META_PATH)
    print(metrics)


if __name__ == "__main__":
    main()
