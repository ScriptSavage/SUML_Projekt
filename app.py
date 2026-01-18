import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import joblib


DATA_PATH = "loan_data.csv"
MODEL_PATH = Path("loan_model.joblib")
META_PATH = Path("loan_model_meta.json")

APPROVED_LABEL = 1
DEFAULT_THRESHOLD_FALLBACK = 0.35


@st.cache_data
def load_data(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


@st.cache_resource
def load_model(model_path: str):
    return joblib.load(model_path)


def load_meta():
    if META_PATH.exists():
        return json.loads(META_PATH.read_text(encoding="utf-8"))
    return None


def safe_int(x, fallback):
    try:
        return int(x)
    except Exception:
        return fallback


def safe_float(x, fallback):
    try:
        return float(x)
    except Exception:
        return fallback


def validate(mode, Age, Income, Loan_Amnt, Loan_int,
             Education=None, Home_own=None, Loan_hist_length=None,
             Cred_Score=None, Prev_loan_dec=None):
    if mode == "Minimalny":
        return all([Age >= 18, Income > 0, Loan_Amnt > 0, Loan_int])
    if mode == "Częściowy":
        return all([Age >= 18, Income > 0, Loan_Amnt > 0, Loan_int, Education, Home_own])
    if mode == "Pełny":
        return all([
            Age >= 18, Income > 0, Loan_Amnt > 0, Loan_int,
            Education, Home_own,
            Loan_hist_length is not None and Loan_hist_length > 0,
            Cred_Score is not None and Cred_Score > 0,
            Prev_loan_dec
        ])
    return False


def build_user_row(
    mode: str,
    Age, Gender, Income, Education, Loan_Amnt, Emp_Exp, Home_own, Loan_int,
    Loan_hist_length, Cred_Score, Prev_loan_dec
):
    if Income and Income > 0:
        loan_percent_income = (Loan_Amnt / Income) if LPI_IS_FRACTION else (Loan_Amnt / Income) * 100
    else:
        loan_percent_income = np.nan


    return {
        "person_age": Age,
        "person_income": Income,
        "loan_amnt": Loan_Amnt,
        "loan_percent_income": loan_percent_income,

        "person_gender": Gender if Gender else np.nan,
        "person_education": Education if Education else np.nan,
        "person_home_ownership": Home_own if Home_own else np.nan,
        "loan_intent": Loan_int if Loan_int else np.nan,

        "previous_loan_defaults_on_file": Prev_loan_dec if Prev_loan_dec else np.nan,

        "person_emp_exp": Emp_Exp if mode in ["Częściowy", "Pełny"] else np.nan,
        "cb_person_cred_hist_length": Loan_hist_length if mode == "Pełny" else np.nan,
        "credit_score": Cred_Score if mode == "Pełny" else np.nan,
    }


def proba_for_label(pipe, X: pd.DataFrame, label: int) -> float:
    classes = pipe.named_steps["model"].classes_
    idx = int(np.where(classes == label)[0][0])
    return float(pipe.predict_proba(X)[0][idx])


def decision_from_threshold(pipe, X: pd.DataFrame, threshold: float):
    p_approved = proba_for_label(pipe, X, APPROVED_LABEL)
    pred = "przyznano" if p_approved >= threshold else "nie przyznano"
    return pred, p_approved


st.set_page_config(page_title="Decyzja kredytowa ", layout="wide")

if not MODEL_PATH.exists():
    st.error(f"Nie znaleziono modelu: {MODEL_PATH}\n\n")
    st.stop()

df = load_data(DATA_PATH)
pipe = load_model(str(MODEL_PATH))
meta = load_meta()


LPI_SER = pd.to_numeric(df.get("loan_percent_income"), errors="coerce")
LPI_IS_FRACTION = bool(LPI_SER.notna().any() and LPI_SER.median() <= 1.5)


default_threshold = DEFAULT_THRESHOLD_FALLBACK
if meta and "best_threshold" in meta:
    try:
        default_threshold = float(meta["best_threshold"])
    except Exception:
        default_threshold = DEFAULT_THRESHOLD_FALLBACK

age_min = max(18, safe_int(pd.to_numeric(df["person_age"], errors="coerce").min(), 18))
age_max = safe_int(pd.to_numeric(df["person_age"], errors="coerce").max(), 100)

income_min = safe_float(pd.to_numeric(df["person_income"], errors="coerce").min(), 0.0)
income_max = safe_float(pd.to_numeric(df["person_income"], errors="coerce").max(), 1_000_000.0)

loan_min = safe_float(pd.to_numeric(df["loan_amnt"], errors="coerce").min(), 0.0)
loan_max = safe_float(pd.to_numeric(df["loan_amnt"], errors="coerce").max(), 35_000.0)

emp_min = safe_int(pd.to_numeric(df["person_emp_exp"], errors="coerce").min(), 0)
emp_max = safe_int(pd.to_numeric(df["person_emp_exp"], errors="coerce").max(), 60)

hist_min = safe_float(pd.to_numeric(df["cb_person_cred_hist_length"], errors="coerce").min(), 0.0)
hist_max = safe_float(pd.to_numeric(df["cb_person_cred_hist_length"], errors="coerce").max(), 30.0)

cred_min = safe_int(pd.to_numeric(df["credit_score"], errors="coerce").min(), 0)
cred_max = safe_int(pd.to_numeric(df["credit_score"], errors="coerce").max(), 850)

gender_options = [""] + sorted(df["person_gender"].dropna().astype(str).unique().tolist())
education_options = [""] + sorted(df["person_education"].dropna().astype(str).unique().tolist())
home_own_options = [""] + sorted(df["person_home_ownership"].dropna().astype(str).unique().tolist())
loan_intent_options = [""] + sorted(df["loan_intent"].dropna().astype(str).unique().tolist())
prev_default_options = [""] + sorted(df["previous_loan_defaults_on_file"].dropna().astype(str).unique().tolist())

HeaderCol1, HeaderCol2 = st.columns([1, 5])
with HeaderCol1:
    st.image("https://img.freepik.com/premium-photo/dollar-bill_488220-44127.jpg?w=2000")
with HeaderCol2:
    st.header("Aplikacja: decyzja o przyznaniu pożyczki")

st.sidebar.title("Ustawienia")

mode = st.sidebar.selectbox(
    "Tryb wprowadzania danych",
    ["Minimalny", "Częściowy", "Pełny"]
)

threshold = st.sidebar.slider(
    "Próg decyzyjny (P(loan_status=1) ≥ próg)",
    0.05, 0.95, float(default_threshold), 0.01
)

if meta and "best_threshold" in meta:
    obj = meta.get("best_threshold_objective", "automatycznie na zbiorze testowym")
else:
    st.sidebar.info(
        "Próg decyzyjny steruje „surowością” decyzji. "
        "Wyższy próg = mniej przyznań, niższy próg = więcej przyznań."
    )

if meta:
    st.sidebar.markdown("### Metryki")
    st.sidebar.write(f"Accuracy: **{meta.get('accuracy', 0):.2%}**")
    st.sidebar.write(f"Balanced accuracy: **{meta.get('balanced_accuracy', 0):.2%}**")
    st.sidebar.write(f"ROC AUC: **{meta.get('roc_auc', 0):.3f}**")
    if "best_threshold" in meta:
        st.sidebar.write(f"Najlepszy próg (auto): **{float(meta['best_threshold']):.2f}**")

col1, col2 = st.columns([3, 1])

with col1:
    Age = st.number_input("Wiek", min_value=age_min, value=age_min)

    if mode in ["Częściowy", "Pełny"]:
        Gender = st.selectbox("Płeć", gender_options)
        Education = st.selectbox("Wykształcenie", education_options)
        Emp_Exp = st.number_input("Doświadczenie zawodowe (lata)", min_value=emp_min, value=emp_min)
        Home_own = st.selectbox("Status mieszkania/domu", home_own_options)
    else:
        Gender = Education = Home_own = ""
        Emp_Exp = np.nan

    Income = st.number_input("Dochód", min_value=income_min, value=income_min)
    Loan_Amnt = st.number_input("Kwota pożyczki", min_value=loan_min, value=loan_min)
    Loan_int = st.selectbox("Cel pożyczki", loan_intent_options)

    if mode == "Pełny":
        Loan_hist_length = st.number_input("Długość historii kredytowej (lata)", min_value=hist_min, value=hist_min)
        Cred_Score = st.number_input("Credit score", min_value=cred_min, value=cred_min)
        Prev_loan_dec = st.selectbox("Czy były zaległości w przeszłości? (defaults)", prev_default_options)
    else:
        Loan_hist_length = np.nan
        Cred_Score = np.nan
        Prev_loan_dec = "No"

with col2:
    st.caption("")
    st.caption("")

    if st.button("Oblicz"):
        ok = validate(
            mode, Age, Income, Loan_Amnt, Loan_int,
            Education, Home_own, Loan_hist_length, Cred_Score, Prev_loan_dec
        )
        loan_q05 = float(pd.to_numeric(df["loan_amnt"], errors="coerce").quantile(0.05))
        loan_q95 = float(pd.to_numeric(df["loan_amnt"], errors="coerce").quantile(0.95))

        if Loan_Amnt < loan_q05 or Loan_Amnt > loan_q95:
            st.warning(
                "Kwota pożyczki jest w skrajnym zakresie względem danych treningowych (poza 5–95 percentylem). Wynik może być mniej wiarygodny.")

        if not ok:
            st.warning("Uzupełnij wymagane pola")
        else:
            user_row = build_user_row(
                mode,
                Age, Gender, Income, Education, Loan_Amnt, Emp_Exp, Home_own, Loan_int,
                Loan_hist_length, Cred_Score, Prev_loan_dec
            )
            X = pd.DataFrame([user_row])

            st.write(f"Wyliczone loan_percent_income = **{user_row['loan_percent_income']:.1f}%**")

            prediction, p1 = decision_from_threshold(pipe, X, threshold)

            st.write(f"P(loan_status=1) = **{p1:.1%}**, próg = **{threshold:.2f}**")

            if prediction == "przyznano":
                st.success("✅ **Przyznano** pożyczkę.")
            else:
                st.error("❌ **Nie przyznano** pożyczki.")
