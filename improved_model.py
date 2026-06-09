"""
=============================================================================
Machine Learning - The Baseline Beater
Marketing Campaign Response Prediction
=============================================================================
Author  : ML Engineer (Senior)
Dataset : marketing_campaign.csv  (2240 rows x 29 columns)
Target  : Response (binary: 0 = no, 1 = accepted campaign)

Baseline : Logistic Regression on raw numeric columns only -> F1 = 0.282
Goal     : Improve F1-Score by >= 20% over baseline
=============================================================================
"""

# Force UTF-8 output on Windows to avoid cp1252 encoding errors
import sys
import io
if sys.stdout.encoding != 'utf-8':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

# -----------------------------------------------------------------------------
# 0.  IMPORTS
# -----------------------------------------------------------------------------
import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
from datetime import datetime

# Scikit-learn
from sklearn.model_selection import (train_test_split, StratifiedKFold,
                                     GridSearchCV, RandomizedSearchCV,
                                     cross_val_score)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (RandomForestClassifier, GradientBoostingClassifier,
                              VotingClassifier)
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (classification_report, f1_score, roc_auc_score,
                              precision_score, recall_score, accuracy_score,
                              confusion_matrix)
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

# XGBoost & LightGBM
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

# -----------------------------------------------------------------------------
# 1.  DATA LOADING
# -----------------------------------------------------------------------------

def load_data(filepath: str = "marketing_campaign.csv") -> pd.DataFrame:
    """Load the raw dataset (tab-separated)."""
    df = pd.read_csv(filepath, sep="\t")
    print(f"[DATA] Loaded dataset: {df.shape[0]} rows × {df.shape[1]} columns")
    return df


# -----------------------------------------------------------------------------
# 2.  EXPLORATORY DATA ANALYSIS
# -----------------------------------------------------------------------------

def run_eda(df: pd.DataFrame) -> None:
    """Print a thorough EDA summary to stdout."""
    print("\n" + "="*60)
    print("EXPLORATORY DATA ANALYSIS")
    print("="*60)

    # 2a. Missing values
    print("\n--- Missing Values ---")
    missing = df.isnull().sum()
    missing = missing[missing > 0]
    print(missing)

    # 2b. Target distribution (class imbalance)
    print("\n--- Target Distribution (Response) ---")
    vc = df["Response"].value_counts()
    total = len(df)
    for cls, cnt in vc.items():
        print(f"  Class {cls}: {cnt:5d}  ({100*cnt/total:.1f}%)")
    ratio = vc[0] / vc[1]
    print(f"  -> Class imbalance ratio: {ratio:.2f}:1  <- significant imbalance!")

    # 2c. Categorical features
    print("\n--- Categorical Feature Unique Values ---")
    cat_cols = df.select_dtypes(include=["object", "string"]).columns.tolist()
    for col in cat_cols:
        print(f"  {col}: {df[col].unique().tolist()}")

    # 2d. Outlier flags
    print("\n--- Key Outliers ---")
    print(f"  Income max = {df['Income'].max():.0f}  (99th pctile = {df['Income'].quantile(0.99):.0f})")
    print(f"  Year_Birth min = {df['Year_Birth'].min()}  (suspicious - born in 1893?)")

    # 2e. Numeric descriptive stats
    print("\n--- Numeric Descriptive Statistics (key columns) ---")
    key_cols = ["Income", "Year_Birth", "MntWines", "MntMeatProducts",
                "MntFruits", "Recency"]
    print(df[key_cols].describe().round(2).to_string())

    print("\n[EDA COMPLETE]\n")


# -----------------------------------------------------------------------------
# 3.  FEATURE ENGINEERING
# -----------------------------------------------------------------------------

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create rich, domain-informed features from the raw columns.

    Key engineering decisions (each explained):
    --------------------------------------------------------------
    a) Age from Year_Birth -> linear, interpretable
    b) Customer tenure (days since enrollment) -> loyalty signal
    c) Total spending across all product categories -> purchasing power
    d) Total number of purchases across all channels -> activity level
    e) Spending per purchase -> value per transaction (avoids collinearity)
    f) Children at home -> affects disposable income & buying patterns
    g) Campaign engagement score -> prior responsiveness to campaigns
    h) Income per person in household -> real per-capita purchasing power
    i) Ordinal encoding of Education -> ordered hierarchy
    j) Grouped Marital Status -> reduce noise from rare/absurd categories
    k) Recency-Activity interaction -> low recency + high activity = engaged
    l) Log-transform of skewed spend features -> reduce right-skew effect
    """
    df = df.copy()

    # -- a)  Age --------------------------------------------------------------
    # Assumption: dataset collected around 2014 (based on Dt_Customer dates)
    REFERENCE_YEAR = 2014
    df["Age"] = REFERENCE_YEAR - df["Year_Birth"]
    # Cap absurd ages (born 1893 -> 121 years, likely data error)
    df["Age"] = df["Age"].clip(upper=90)

    # -- b)  Customer tenure (days) --------------------------------------------
    # Parse Dt_Customer: "04-09-2012" format -> days since earliest enrollment
    df["Dt_Customer_parsed"] = pd.to_datetime(df["Dt_Customer"], format="%d-%m-%Y",
                                               errors="coerce")
    ref_date = pd.Timestamp("2014-12-31")  # approximate dataset cutoff
    df["CustomerTenure"] = (ref_date - df["Dt_Customer_parsed"]).dt.days.fillna(0)

    # -- c)  Total spending ----------------------------------------------------
    spend_cols = ["MntWines", "MntFruits", "MntMeatProducts",
                  "MntFishProducts", "MntSweetProducts", "MntGoldProds"]
    df["TotalSpend"] = df[spend_cols].sum(axis=1)

    # -- d)  Total purchases ---------------------------------------------------
    purchase_cols = ["NumWebPurchases", "NumCatalogPurchases",
                     "NumStorePurchases", "NumDealsPurchases"]
    df["TotalPurchases"] = df[purchase_cols].sum(axis=1)

    # -- e)  Spend per purchase (avoid zero division) --------------------------
    df["SpendPerPurchase"] = df["TotalSpend"] / (df["TotalPurchases"] + 1)

    # -- f)  Children at home --------------------------------------------------
    df["TotalChildren"] = df["Kidhome"] + df["Teenhome"]

    # -- g)  Prior campaign engagement ----------------------------------------
    camp_cols = ["AcceptedCmp1", "AcceptedCmp2", "AcceptedCmp3",
                 "AcceptedCmp4", "AcceptedCmp5"]
    df["CampaignEngagement"] = df[camp_cols].sum(axis=1)
    # Binary: ever responded to any campaign before?
    df["EverAccepted"] = (df["CampaignEngagement"] > 0).astype(int)

    # -- h)  Per-capita income -------------------------------------------------
    # Household size = customer + partner (if partnered) + kids
    df["HouseholdSize"] = (
        1
        + df["Marital_Status"].isin(["Married", "Together"]).astype(int)
        + df["TotalChildren"]
    )
    df["IncomePerPerson"] = df["Income"] / df["HouseholdSize"]

    # -- i)  Ordinal Education encoding ---------------------------------------
    education_order = {"Basic": 0, "2n Cycle": 1, "Graduation": 2,
                       "Master": 3, "PhD": 4}
    df["EducationLevel"] = df["Education"].map(education_order).fillna(2)

    # -- j)  Simplified Marital Status ----------------------------------------
    # Consolidate rare / absurd categories
    df["IsPartnered"] = df["Marital_Status"].isin(
        ["Married", "Together"]
    ).astype(int)

    # -- k)  Recency × Activity interaction -----------------------------------
    # Low recency (shopped recently) + high total purchases -> high engagement
    # Invert Recency so higher = more recent
    df["RecencyInverted"] = 100 - df["Recency"]
    df["EngagementScore"] = df["RecencyInverted"] * df["TotalPurchases"]

    # -- l)  Log-transform right-skewed spend features ------------------------
    for col in spend_cols + ["Income", "TotalSpend"]:
        df[f"log_{col}"] = np.log1p(df[col].fillna(0))

    # -- m)  Web-to-store ratio ------------------------------------------------
    df["WebToStoreRatio"] = df["NumWebPurchases"] / (df["NumStorePurchases"] + 1)

    # -- n)  Deal-seeking behaviour --------------------------------------------
    df["DealPurchaseRate"] = df["NumDealsPurchases"] / (df["TotalPurchases"] + 1)

    # -- o)  Income × Age interaction -----------------------------------------
    # Older high-income customers often show distinct buying patterns
    df["Income_Age_Interact"] = df["Income"].fillna(0) * df["Age"]

    return df


# -----------------------------------------------------------------------------
# 4.  PREPROCESSING PIPELINE
# -----------------------------------------------------------------------------

def preprocess(df: pd.DataFrame):
    """
    Select final feature set, impute missing values, return X, y.

    Why median imputation for Income?
    -> Income is right-skewed (outlier at 666 666). Median is robust to
      extreme values; mean imputation would inflate the central tendency.
    """
    # Drop columns that are identifiers, datetime helpers, or redundant
    drop_cols = ["ID", "Response", "Year_Birth", "Dt_Customer",
                 "Dt_Customer_parsed", "Education", "Marital_Status",
                 "Z_CostContact", "Z_Revenue"]  # Z_ columns are constants

    feature_cols = [c for c in df.columns if c not in drop_cols]
    X = df[feature_cols].copy()
    y = df["Response"].copy()

    # Median imputation for Income (and derived columns that depend on it)
    for col in X.select_dtypes(include=[np.number]).columns:
        if X[col].isnull().any():
            median_val = X[col].median()
            X[col] = X[col].fillna(median_val)

    print(f"[PREP] Final feature set: {X.shape[1]} features, {X.shape[0]} samples")
    print(f"[PREP] Features: {list(X.columns)}")
    return X, y


# -----------------------------------------------------------------------------
# 5.  MODEL EVALUATION HELPER
# -----------------------------------------------------------------------------

def evaluate_model(name: str, model, X_train, y_train, X_test, y_test,
                   results_log: list) -> float:
    """
    Fit model, predict, compute all metrics, append to results_log.
    Returns the minority-class F1 score.
    """
    model.fit(X_train, y_train)
    y_pred  = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    f1      = f1_score(y_test, y_pred)
    roc     = roc_auc_score(y_test, y_proba)
    prec    = precision_score(y_test, y_pred, zero_division=0)
    rec     = recall_score(y_test, y_pred, zero_division=0)
    acc     = accuracy_score(y_test, y_pred)

    print(f"\n{'-'*50}")
    print(f"Model: {name}")
    print(f"{'-'*50}")
    print(classification_report(y_test, y_pred, digits=4))
    print(f"  F1 (class=1): {f1:.4f}   ROC-AUC: {roc:.4f}")

    results_log.append({
        "Model": name,
        "F1_Score": round(f1, 4),
        "ROC_AUC": round(roc, 4),
        "Precision": round(prec, 4),
        "Recall": round(rec, 4),
        "Accuracy": round(acc, 4),
    })
    return f1


# -----------------------------------------------------------------------------
# 6.  BASELINE REPRODUCTION (for fair comparison)
# -----------------------------------------------------------------------------

def run_baseline(df_raw: pd.DataFrame, results_log: list):
    """
    Reproduce the intern's baseline exactly:
    - Drop all non-numeric columns
    - Fill NaN with 0
    - LogisticRegression(max_iter=100) with no scaling
    - Same random_state=42 split
    """
    print("\n" + "="*60)
    print("BASELINE MODEL (Reproduction)")
    print("="*60)

    df_numeric = df_raw.select_dtypes(include=[np.number])
    df_numeric = df_numeric.fillna(0)
    X_b = df_numeric.drop(["ID", "Response"], axis=1)
    y_b = df_numeric["Response"]

    X_train_b, X_test_b, y_train_b, y_test_b = train_test_split(
        X_b, y_b, test_size=0.2, random_state=42
    )
    lr_base = LogisticRegression(max_iter=100)
    f1_base = evaluate_model("Baseline: Logistic Regression (intern)",
                             lr_base, X_train_b, y_train_b,
                             X_test_b, y_test_b, results_log)
    return f1_base


# -----------------------------------------------------------------------------
# 7.  EXPERIMENT SUITE
# -----------------------------------------------------------------------------

def run_experiments(X_train, y_train, X_test, y_test,
                    X_train_scaled, X_test_scaled,
                    results_log: list):
    """
    Run a battery of models and preprocessing variants.
    """

    print("\n" + "="*60)
    print("EXPERIMENT SUITE")
    print("="*60)

    # -- Exp 1: Logistic Regression + scaling + class_weight ------------------
    print("\n[Experiment 1] Logistic Regression with scaling + class_weight")
    lr_improved = LogisticRegression(
        max_iter=1000,
        class_weight="balanced",   # compensates for 5.7:1 imbalance
        C=1.0,
        solver="lbfgs"
    )
    evaluate_model("Exp1: LogReg (scaled + balanced)",
                   lr_improved, X_train_scaled, y_train,
                   X_test_scaled, y_test, results_log)

    # -- Exp 2: Random Forest (no scaling needed) -----------------------------
    print("\n[Experiment 2] Random Forest")
    rf = RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )
    evaluate_model("Exp2: Random Forest (balanced)",
                   rf, X_train, y_train, X_test, y_test, results_log)

    # -- Exp 3: Gradient Boosting ---------------------------------------------
    print("\n[Experiment 3] Gradient Boosting")
    gb = GradientBoostingClassifier(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=4,
        subsample=0.8,
        random_state=42
    )
    evaluate_model("Exp3: Gradient Boosting",
                   gb, X_train, y_train, X_test, y_test, results_log)

    # -- Exp 4: XGBoost -------------------------------------------------------
    print("\n[Experiment 4] XGBoost")
    scale_pos = (y_train == 0).sum() / (y_train == 1).sum()  # handle imbalance
    xgb = XGBClassifier(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=5,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos,  # key: upweights minority class
        use_label_encoder=False,
        eval_metric="logloss",
        random_state=42,
        verbosity=0
    )
    evaluate_model("Exp4: XGBoost (scale_pos_weight)",
                   xgb, X_train, y_train, X_test, y_test, results_log)

    # -- Exp 5: LightGBM ------------------------------------------------------
    print("\n[Experiment 5] LightGBM")
    lgbm = LGBMClassifier(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=5,
        num_leaves=31,
        class_weight="balanced",
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        verbose=-1
    )
    evaluate_model("Exp5: LightGBM (balanced)",
                   lgbm, X_train, y_train, X_test, y_test, results_log)

    return results_log


# -----------------------------------------------------------------------------
# 8.  HYPERPARAMETER TUNING (Best model from experiments)
# -----------------------------------------------------------------------------

def tune_best_model(X_train, y_train, X_test, y_test,
                    results_log: list):
    """
    Tune XGBoost with RandomizedSearchCV using Stratified K-Fold.

    Why RandomizedSearchCV over GridSearchCV?
    -> GridSearch is O(n^k) in parameters -- exponentially slow.
      RandomizedSearchCV samples n_iter random combinations, giving
      near-optimal results in a fraction of the time.
    """
    print("\n" + "="*60)
    print("HYPERPARAMETER TUNING (XGBoost - RandomizedSearchCV)")
    print("="*60)

    scale_pos = (y_train == 0).sum() / (y_train == 1).sum()

    param_dist = {
        "n_estimators"    : [200, 300, 400, 500],
        "learning_rate"   : [0.01, 0.03, 0.05, 0.08, 0.1],
        "max_depth"       : [3, 4, 5, 6, 7],
        "subsample"       : [0.6, 0.7, 0.8, 0.9],
        "colsample_bytree": [0.6, 0.7, 0.8, 0.9, 1.0],
        "min_child_weight": [1, 3, 5, 7],
        "gamma"           : [0, 0.1, 0.2, 0.3],
        "reg_alpha"       : [0, 0.1, 0.5, 1.0],
        "reg_lambda"      : [0.5, 1.0, 1.5, 2.0],
    }

    base_xgb = XGBClassifier(
        scale_pos_weight=scale_pos,
        use_label_encoder=False,
        eval_metric="logloss",
        random_state=42,
        verbosity=0
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    search = RandomizedSearchCV(
        estimator=base_xgb,
        param_distributions=param_dist,
        n_iter=60,            # 60 random draws -- good balance of exploration/time
        scoring="f1",         # optimise directly for F1 of minority class
        cv=cv,
        verbose=1,
        random_state=42,
        n_jobs=-1
    )
    print("\nRunning RandomizedSearchCV (this may take a minute)...")
    search.fit(X_train, y_train)

    print(f"\nBest params: {search.best_params_}")
    print(f"Best CV F1 : {search.best_score_:.4f}")

    f1_tuned = evaluate_model("Exp6: XGBoost (tuned)",
                              search.best_estimator_,
                              X_train, y_train, X_test, y_test, results_log)

    return search.best_estimator_, f1_tuned


# -----------------------------------------------------------------------------
# 9.  ALSO TUNE LIGHTGBM as challenger
# -----------------------------------------------------------------------------

def tune_lgbm(X_train, y_train, X_test, y_test, results_log: list):
    """Tune LightGBM with GridSearchCV on a smaller focused grid."""
    print("\n" + "="*60)
    print("HYPERPARAMETER TUNING (LightGBM - GridSearchCV)")
    print("="*60)

    param_grid = {
        "n_estimators"    : [200, 400],
        "learning_rate"   : [0.03, 0.05, 0.1],
        "num_leaves"      : [20, 31, 50],
        "min_child_samples": [10, 20, 30],
        "reg_alpha"       : [0, 0.1, 0.5],
    }

    base_lgbm = LGBMClassifier(
        class_weight="balanced",
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        verbose=-1
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    grid = GridSearchCV(
        estimator=base_lgbm,
        param_grid=param_grid,
        scoring="f1",
        cv=cv,
        verbose=1,
        n_jobs=-1
    )
    print("\nRunning GridSearchCV for LightGBM...")
    grid.fit(X_train, y_train)

    print(f"\nBest params: {grid.best_params_}")
    print(f"Best CV F1 : {grid.best_score_:.4f}")

    f1_lgbm = evaluate_model("Exp7: LightGBM (tuned)",
                             grid.best_estimator_,
                             X_train, y_train, X_test, y_test, results_log)

    return grid.best_estimator_, f1_lgbm


# -----------------------------------------------------------------------------
# 10. FEATURE IMPORTANCE ANALYSIS
# -----------------------------------------------------------------------------

def feature_importance_report(model, feature_names: list, top_n: int = 20):
    """Print top N features by importance for tree-based models."""
    print("\n" + "="*60)
    print(f"FEATURE IMPORTANCE (Top {top_n})")
    print("="*60)

    try:
        importances = model.feature_importances_
        fi_df = pd.DataFrame({
            "Feature"   : feature_names,
            "Importance": importances
        }).sort_values("Importance", ascending=False).head(top_n)

        for _, row in fi_df.iterrows():
            bar = "#" * int(row["Importance"] * 500)
            print(f"  {row['Feature']:<30s} {row['Importance']:.4f}  {bar}")
    except AttributeError:
        print("  (Feature importance not available for this model type)")


# -----------------------------------------------------------------------------
# 11. EXPERIMENT LOG PRINTER
# -----------------------------------------------------------------------------

def print_experiment_log(results_log: list, baseline_f1: float):
    """Print a formatted comparison table of all experiments."""
    print("\n" + "="*70)
    print("EXPERIMENT COMPARISON TABLE")
    print("="*70)

    header = f"{'Model':<42s} {'F1':>6}  {'ROC-AUC':>7}  {'Prec':>6}  {'Recall':>6}  {'Delta_F1':>9}"
    print(header)
    print("-" * 70)

    for row in results_log:
        delta = row["F1_Score"] - baseline_f1
        delta_str = f"+{delta:.4f}" if delta >= 0 else f"{delta:.4f}"
        pct_imp = (delta / baseline_f1) * 100
        pct_str = f"({pct_imp:+.1f}%)"
        print(
            f"  {row['Model']:<40s} "
            f"{row['F1_Score']:>6.4f}  "
            f"{row['ROC_AUC']:>7.4f}  "
            f"{row['Precision']:>6.4f}  "
            f"{row['Recall']:>6.4f}  "
            f"{delta_str:>9} {pct_str}"
        )

    print("-" * 70)

    # Best model
    best = max(results_log, key=lambda x: x["F1_Score"])
    print(f"\n[OK] Best Model: {best['Model']}")
    print(f"  F1-Score   : {best['F1_Score']:.4f}")
    improvement = (best["F1_Score"] - baseline_f1) / baseline_f1 * 100
    print(f"  Improvement: {improvement:.1f}% over baseline (goal: +20%)")
    if improvement >= 20:
        print("  [OK] GOAL ACHIEVED!")
    else:
        print("  [FAIL] Goal not yet met -- further tuning needed")

    return best


# -----------------------------------------------------------------------------
# 12. SAVE EXPERIMENT LOG TO CSV
# -----------------------------------------------------------------------------

def save_experiment_log(results_log: list, baseline_f1: float,
                        filepath: str = "experiment_log.csv"):
    """Save results to CSV for reproducibility."""
    df_log = pd.DataFrame(results_log)
    df_log["Baseline_F1"] = baseline_f1
    df_log["Delta_F1"] = df_log["F1_Score"] - baseline_f1
    df_log["Pct_Improvement"] = ((df_log["Delta_F1"] / baseline_f1) * 100).round(2)
    df_log.to_csv(filepath, index=False)
    print(f"\n[SAVED] Experiment log -> {filepath}")


# -----------------------------------------------------------------------------
# 13. MAIN ORCHESTRATOR
# -----------------------------------------------------------------------------

def main():
    print("="*60)
    print("MACHINE LEARNING - THE BASELINE BEATER")
    print("="*60)

    results_log = []

    # -- Load raw data ---------------------------------------------------------
    df_raw = load_data("marketing_campaign.csv")

    # -- EDA -------------------------------------------------------------------
    run_eda(df_raw)

    # -- Reproduce baseline ----------------------------------------------------
    baseline_f1 = run_baseline(df_raw, results_log)
    print(f"\n[BASELINE] F1 = {baseline_f1:.4f}")
    target_f1   = baseline_f1 * 1.20
    print(f"[TARGET]   F1 = {target_f1:.4f}  (20% improvement over baseline)")

    # -- Feature engineering ---------------------------------------------------
    print("\n" + "="*60)
    print("FEATURE ENGINEERING")
    print("="*60)
    df_engineered = engineer_features(df_raw)

    # -- Preprocessing ---------------------------------------------------------
    X, y = preprocess(df_engineered)

    # -- Train-test split (stratified to preserve class ratio) -----------------
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"\n[SPLIT] Train: {X_train.shape[0]}  Test: {X_test.shape[0]}")
    print(f"[SPLIT] Train positive rate: {y_train.mean():.3f}  "
          f"Test positive rate: {y_test.mean():.3f}")

    # -- Feature scaling (for linear models) ----------------------------------
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled  = scaler.transform(X_test)

    feature_names = list(X.columns)

    # -- Experiment suite ------------------------------------------------------
    run_experiments(X_train, y_train, X_test, y_test,
                    X_train_scaled, X_test_scaled,
                    results_log)

    # -- Hyperparameter tuning -------------------------------------------------
    best_xgb, f1_xgb_tuned   = tune_best_model(X_train, y_train, X_test, y_test,
                                                results_log)
    best_lgbm, f1_lgbm_tuned = tune_lgbm(X_train, y_train, X_test, y_test,
                                          results_log)

    # -- Feature importance for the best tree model ----------------------------
    # Choose the best overall model
    best_row = max(results_log, key=lambda x: x["F1_Score"])
    best_name = best_row["Model"]
    print(f"\n[INFO] Overall winner so far: {best_name}")

    feature_importance_report(best_xgb, feature_names)

    # -- Final summary table ---------------------------------------------------
    best_result = print_experiment_log(results_log, baseline_f1)

    # -- Save log --------------------------------------------------------------
    save_experiment_log(results_log, baseline_f1, "experiment_log.csv")

    print("\n" + "="*60)
    print("RUN COMPLETE")
    print("="*60)
    print(f"  Baseline F1       : {baseline_f1:.4f}")
    print(f"  Best model F1     : {best_result['F1_Score']:.4f}")
    improvement = (best_result['F1_Score'] - baseline_f1) / baseline_f1 * 100
    print(f"  Improvement       : {improvement:.1f}%")
    print(f"  Experiment log    : experiment_log.csv")


if __name__ == "__main__":
    main()
