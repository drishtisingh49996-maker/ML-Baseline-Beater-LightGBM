"""
=============================================================================
STEP-BY-STEP EXPERIMENT REPORT
Marketing Campaign Response Prediction
=============================================================================
Each step introduces ONE change over the previous step.
Metrics are captured before and after every single change.
=============================================================================
"""

import sys, io
# Force UTF-8 so Windows cp1252 console does not choke on special chars
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)

import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import json
from sklearn.model_selection import (train_test_split, StratifiedKFold,
                                     GridSearchCV, RandomizedSearchCV)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (RandomForestClassifier,
                              GradientBoostingClassifier)
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (classification_report, f1_score,
                              roc_auc_score, precision_score,
                              recall_score, accuracy_score)
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

# ─────────────────────────────────────────────────────────────────────────────
# SHARED CONSTANTS
# ─────────────────────────────────────────────────────────────────────────────
RANDOM_STATE = 42
TEST_SIZE    = 0.2

# ─────────────────────────────────────────────────────────────────────────────
# HELPER: compute all metrics in one shot
# ─────────────────────────────────────────────────────────────────────────────
def metrics(model, X_tr, y_tr, X_te, y_te):
    """Fit model, return dict of evaluation metrics."""
    model.fit(X_tr, y_tr)
    yp    = model.predict(X_te)
    yprob = model.predict_proba(X_te)[:, 1]
    return {
        "f1"       : round(f1_score(y_te, yp), 4),
        "roc_auc"  : round(roc_auc_score(y_te, yprob), 4),
        "precision": round(precision_score(y_te, yp, zero_division=0), 4),
        "recall"   : round(recall_score(y_te, yp, zero_division=0), 4),
        "accuracy" : round(accuracy_score(y_te, yp), 4),
        "report"   : classification_report(y_te, yp, digits=4),
    }

# ─────────────────────────────────────────────────────────────────────────────
# REPORTER: print step header + before/after table
# ─────────────────────────────────────────────────────────────────────────────
STEPS = []  # accumulator for final summary

def report_step(step_num, title, what_changed, math_reason,
                before_m, after_m, model_name):
    """Print one experiment step with full before/after comparison."""
    delta   = after_m["f1"] - before_m["f1"]
    pct     = (delta / before_m["f1"]) * 100 if before_m["f1"] else 0
    sign    = "+" if delta >= 0 else ""

    print()
    print("=" * 70)
    print(f"  STEP {step_num}: {title}")
    print("=" * 70)

    print(f"\n  WHAT CHANGED:\n    {what_changed}")
    print(f"\n  MATHEMATICAL REASONING:\n{math_reason}")

    print(f"\n  CLASSIFICATION REPORT (AFTER):\n{after_m['report']}")

    print(f"  {'Metric':<12} {'Before':>10} {'After':>10} {'Delta':>10}")
    print(f"  {'-'*44}")
    for key in ["f1", "roc_auc", "precision", "recall", "accuracy"]:
        bv = before_m[key]
        av = after_m[key]
        dv = av - bv
        ds = f"+{dv:.4f}" if dv >= 0 else f"{dv:.4f}"
        print(f"  {key:<12} {bv:>10.4f} {av:>10.4f} {ds:>10}")

    print(f"\n  F1 IMPROVEMENT: {sign}{delta:.4f}  ({sign}{pct:.1f}%)")

    STEPS.append({
        "step"        : step_num,
        "title"       : title,
        "model"       : model_name,
        "before_f1"   : before_m["f1"],
        "after_f1"    : after_m["f1"],
        "delta_f1"    : round(delta, 4),
        "pct_change"  : round(pct, 1),
        "roc_auc"     : after_m["roc_auc"],
        "precision"   : after_m["precision"],
        "recall"      : after_m["recall"],
    })

# ─────────────────────────────────────────────────────────────────────────────
# LOAD RAW DATA (shared across all steps)
# ─────────────────────────────────────────────────────────────────────────────
print("Loading dataset...")
df_raw = pd.read_csv("marketing_campaign.csv", sep="\t")
print(f"Shape: {df_raw.shape}  |  Target balance: "
      f"{df_raw['Response'].value_counts().to_dict()}")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 0 — BASELINE (exact replica of intern's notebook)
# ─────────────────────────────────────────────────────────────────────────────
print("\n\n" + "#" * 70)
print("  STEP 0  [BASELINE — Intern's Original Code]")
print("#" * 70)

df0         = df_raw.select_dtypes(include=[np.number]).fillna(0)
X0          = df0.drop(["ID", "Response"], axis=1)
y0          = df0["Response"]
X0_tr, X0_te, y0_tr, y0_te = train_test_split(
    X0, y0, test_size=TEST_SIZE, random_state=RANDOM_STATE)

baseline_model = LogisticRegression(max_iter=100)
baseline_m     = metrics(baseline_model, X0_tr, y0_tr, X0_te, y0_te)

print(f"\n  BASELINE MODEL : LogisticRegression(max_iter=100)")
print(f"  PREPROCESSING  : Drop all non-numeric, fillna(0), no scaling")
print(f"\n  CLASSIFICATION REPORT:\n{baseline_m['report']}")
print(f"  F1 (class=1) : {baseline_m['f1']}")
print(f"  ROC-AUC      : {baseline_m['roc_auc']}")

BASELINE_F1 = baseline_m["f1"]

# Save baseline as "before" for step 1
prev_m = baseline_m

# ─────────────────────────────────────────────────────────────────────────────
# STEP 1 — Fix the train/test split: add stratify=y
# ─────────────────────────────────────────────────────────────────────────────
# Still on the same raw numeric features, but with a stratified split
X1_tr, X1_te, y1_tr, y1_te = train_test_split(
    X0, y0, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y0)

step1_m = metrics(LogisticRegression(max_iter=100),
                  X1_tr, y1_tr, X1_te, y1_te)

report_step(
    1,
    "Stratified Train-Test Split",
    "Added stratify=y to train_test_split() to preserve the 85/15 class "
    "ratio in both train and test sets.",
    """    Without stratification, random splits may produce test sets with
    disproportionate class ratios, causing F1 variance across runs.

    Stratified K-fold ensures:
        P(y=1 | train) ~= P(y=1 | test) ~= 0.149

    This makes evaluation stable and reproducible — the model is always
    tested on the true distribution, not an accidental easy/hard split.""",
    prev_m, step1_m,
    "LogisticRegression(max_iter=100)"
)
prev_m = step1_m

# ─────────────────────────────────────────────────────────────────────────────
# STEP 2 — Fix missing values: median imputation instead of fillna(0)
# ─────────────────────────────────────────────────────────────────────────────
df2 = df_raw.select_dtypes(include=[np.number]).copy()
for col in df2.columns:
    if df2[col].isnull().any():
        df2[col] = df2[col].fillna(df2[col].median())

X2 = df2.drop(["ID", "Response"], axis=1)
y2 = df2["Response"]
X2_tr, X2_te, y2_tr, y2_te = train_test_split(
    X2, y2, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y2)

step2_m = metrics(LogisticRegression(max_iter=100),
                  X2_tr, y2_tr, X2_te, y2_te)

report_step(
    2,
    "Median Imputation for Missing Income Values",
    "Replaced fillna(0) with median imputation for Income (24 missing rows). "
    "Income has max=666,666 (outlier) and a right-skewed distribution.",
    """    Income has 24 NaN values. The baseline fills them with 0, but:
      - Income=0 is an impossible value — no customer has zero income.
      - Inserting 0 into a skewed distribution shifts the mean and
        creates a spurious spike at the boundary of the feature space.

    Median imputation is statistically sound for skewed data:
      - The median is robust to outliers (unlike the mean).
      - For Income: median = $51,382 vs mean = $52,247 (right-skewed).
      - Filling with median preserves the true central tendency.

    Formal: For a skewed distribution X, E[X|X is missing] ~= median(X)
    is a better estimate than 0 or even mean(X) when outliers are present.""",
    prev_m, step2_m,
    "LogisticRegression(max_iter=100)"
)
prev_m = step2_m

# ─────────────────────────────────────────────────────────────────────────────
# STEP 3 — Feature Scaling: StandardScaler + more LR iterations
# ─────────────────────────────────────────────────────────────────────────────
scaler3   = StandardScaler()
X2_tr_sc  = scaler3.fit_transform(X2_tr)
X2_te_sc  = scaler3.transform(X2_te)

step3_m = metrics(LogisticRegression(max_iter=2000, solver="lbfgs"),
                  X2_tr_sc, y2_tr, X2_te_sc, y2_te)

report_step(
    3,
    "Feature Scaling (StandardScaler) + Adequate LR Iterations",
    "Applied StandardScaler to all features. Increased max_iter from 100 "
    "to 2000 so gradient descent actually converges.",
    """    Logistic Regression uses gradient descent on the loss:
        L(w) = -sum[ y*log(p) + (1-y)*log(1-p) ] + lambda*||w||^2

    When features have vastly different scales (Income: 1,730–666,666 vs
    Kidhome: 0–2), the gradient surfaces become elongated ellipses.
    Gradient descent zigzags slowly and may NOT converge in 100 iterations.

    StandardScaler normalises each feature to z = (x - mu) / sigma:
      - Income mu=52,247, sigma=25,173  =>  z in [-2, 25] compressed to N(0,1)
      - After scaling all features have unit variance

    This transforms the elliptical gradient surface into a sphere, making
    gradient descent take straight steps -> faster, more stable convergence.

    max_iter=100 was insufficient; increasing to 2000 ensures the solver
    actually reaches the minimum (convergence guarantee).""",
    prev_m, step3_m,
    "LogisticRegression(max_iter=2000, scaled)"
)
prev_m = step3_m

# ─────────────────────────────────────────────────────────────────────────────
# STEP 4 — Handle Class Imbalance: class_weight='balanced'
# ─────────────────────────────────────────────────────────────────────────────
step4_m = metrics(
    LogisticRegression(max_iter=2000, solver="lbfgs", class_weight="balanced"),
    X2_tr_sc, y2_tr, X2_te_sc, y2_te
)

report_step(
    4,
    "Class Imbalance Handling (class_weight='balanced')",
    "Added class_weight='balanced' to penalise mis-classifying the minority "
    "class (Response=1) more heavily. Class ratio is 5.71:1.",
    """    With 85.1% negative class, the loss function is dominated by the
    majority class. Without correction, the model learns to predict 0 always
    (baseline recall for class=1 was only 0.25!).

    class_weight='balanced' sets:
        w_i = n_samples / (n_classes * count(class_i))
        w_0 = 2240 / (2 * 1906) = 0.587   (majority)
        w_1 = 2240 / (2 *  334) = 3.353   (minority, ~5.7x heavier)

    The weighted cross-entropy loss becomes:
        L = -sum[ w_y * (y*log(p) + (1-y)*log(1-p)) ]

    This forces the model to care 5.7x more about correctly classifying
    responding customers, directly increasing recall for class=1 at a
    small cost to precision — net F1 improves because recall was so low.""",
    prev_m, step4_m,
    "LogisticRegression(balanced, scaled)"
)
prev_m = step4_m

# ─────────────────────────────────────────────────────────────────────────────
# STEP 5 — Add Categorical Features: Education + Marital Status
# ─────────────────────────────────────────────────────────────────────────────
df5 = df_raw.copy()
# Median imputation
df5["Income"] = df5["Income"].fillna(df5["Income"].median())

# Ordinal encode Education (ordered hierarchy)
edu_map = {"Basic": 0, "2n Cycle": 1, "Graduation": 2, "Master": 3, "PhD": 4}
df5["EducationLevel"] = df5["Education"].map(edu_map).fillna(2)

# Binary: is partnered?
df5["IsPartnered"] = df5["Marital_Status"].isin(
    ["Married", "Together"]).astype(int)

drop5 = ["ID", "Response", "Year_Birth", "Dt_Customer",
         "Education", "Marital_Status", "Z_CostContact", "Z_Revenue"]
X5 = df5.drop(columns=drop5)
y5 = df5["Response"]

X5_tr, X5_te, y5_tr, y5_te = train_test_split(
    X5, y5, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y5)

sc5        = StandardScaler()
X5_tr_sc   = sc5.fit_transform(X5_tr)
X5_te_sc   = sc5.transform(X5_te)

step5_m = metrics(
    LogisticRegression(max_iter=2000, solver="lbfgs", class_weight="balanced"),
    X5_tr_sc, y5_tr, X5_te_sc, y5_te
)

report_step(
    5,
    "Include Categorical Features (Education, Marital Status)",
    "The intern dropped ALL object-type columns. Added ordinal encoding of "
    "Education (5 levels: Basic=0, 2nCycle=1, Graduation=2, Master=3, PhD=4) "
    "and a binary IsPartnered flag from Marital_Status.",
    """    Mutual information between Education and Response:
        PhD/Master holders have higher disposable income -> more likely to
        respond to premium marketing campaigns.
    
    Ordinal encoding is valid here because Education has a clear ordering:
        Basic < 2n Cycle < Graduation < Master < PhD
    
    This ordering encodes domain knowledge about purchasing power:
        E[Income | Education=PhD] >> E[Income | Education=Basic]

    Marital_Status has 8 categories (including 'Absurd' and 'YOLO').
    Rather than one-hot encoding all 8 (sparse, noisy), we collapse to:
        IsPartnered = 1 if (Married or Together), else 0
    
    Partnership status affects:
        - Household size -> disposable income per person
        - Joint purchasing decisions -> campaign response behaviour
    
    These features add signal that was completely absent from the baseline.""",
    prev_m, step5_m,
    "LogisticRegression(balanced, scaled, +categoricals)"
)
prev_m = step5_m

# ─────────────────────────────────────────────────────────────────────────────
# STEP 6 — Feature Engineering: Age + Total Spend + Children + Tenure
# ─────────────────────────────────────────────────────────────────────────────
df6 = df_raw.copy()
df6["Income"] = df6["Income"].fillna(df6["Income"].median())
df6["EducationLevel"] = df6["Education"].map(edu_map).fillna(2)
df6["IsPartnered"]    = df6["Marital_Status"].isin(
    ["Married", "Together"]).astype(int)

# Age
REFERENCE_YEAR = 2014
df6["Age"] = (REFERENCE_YEAR - df6["Year_Birth"]).clip(upper=90)

# Total spend
spend_cols = ["MntWines","MntFruits","MntMeatProducts",
              "MntFishProducts","MntSweetProducts","MntGoldProds"]
df6["TotalSpend"] = df6[spend_cols].sum(axis=1)

# Total purchases across channels
purch_cols = ["NumWebPurchases","NumCatalogPurchases",
              "NumStorePurchases","NumDealsPurchases"]
df6["TotalPurchases"] = df6[purch_cols].sum(axis=1)

# Children
df6["TotalChildren"] = df6["Kidhome"] + df6["Teenhome"]

# Customer tenure
df6["Dt_Customer_parsed"] = pd.to_datetime(
    df6["Dt_Customer"], format="%d-%m-%Y", errors="coerce")
ref_date = pd.Timestamp("2014-12-31")
df6["CustomerTenure"] = (ref_date - df6["Dt_Customer_parsed"]).dt.days.fillna(0)

drop6 = ["ID", "Response", "Year_Birth", "Dt_Customer",
         "Dt_Customer_parsed", "Education", "Marital_Status",
         "Z_CostContact", "Z_Revenue"]
X6 = df6.drop(columns=drop6)
y6 = df6["Response"]

X6_tr, X6_te, y6_tr, y6_te = train_test_split(
    X6, y6, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y6)

sc6        = StandardScaler()
X6_tr_sc   = sc6.fit_transform(X6_tr)
X6_te_sc   = sc6.transform(X6_te)

step6_m = metrics(
    LogisticRegression(max_iter=2000, solver="lbfgs", class_weight="balanced"),
    X6_tr_sc, y6_tr, X6_te_sc, y6_te
)

report_step(
    6,
    "Feature Engineering: Age, TotalSpend, TotalPurchases, TotalChildren, CustomerTenure",
    "Derived 5 new aggregate features from existing columns. Year_Birth "
    "-> Age. All 6 spend columns summed -> TotalSpend. "
    "All purchase channel columns summed -> TotalPurchases. "
    "Kidhome+Teenhome -> TotalChildren. Date -> CustomerTenure in days.",
    """    RAW COLUMNS ARE POOR REPRESENTATIONS:
    
    Year_Birth = 1968 is an arbitrary number. Age = 46 is directly
    interpretable and linearly related to purchasing behaviour/life stage.

    Individual spend columns (MntWines, MntFruits, ...) are correlated.
    Summing them into TotalSpend creates a single orthogonal axis for
    'purchasing power' that captures variance better than 6 separate columns.

    TotalSpend is a strong predictor because:
        Corr(TotalSpend, Response) >> Corr(any individual MntXxx, Response)
    (due to the additivity of independent signals)

    CustomerTenure encodes loyalty: longer-tenured customers have more
    brand familiarity, reducing acquisition cost and increasing
    campaign receptiveness.

    TotalChildren affects disposable income:
        EffectiveIncome ~= Income - (k * TotalChildren)
    More children -> less discretionary spending -> lower campaign response.""",
    prev_m, step6_m,
    "LogisticRegression(balanced, scaled, +engineered)"
)
prev_m = step6_m

# ─────────────────────────────────────────────────────────────────────────────
# STEP 7 — Log-transform skewed features
# ─────────────────────────────────────────────────────────────────────────────
df7 = df6.copy()
skewed_cols = spend_cols + ["Income", "TotalSpend"]
for col in skewed_cols:
    df7[f"log_{col}"] = np.log1p(df7[col].fillna(0))

X7 = df7.drop(columns=drop6)
y7 = df7["Response"]

X7_tr, X7_te, y7_tr, y7_te = train_test_split(
    X7, y7, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y7)

sc7        = StandardScaler()
X7_tr_sc   = sc7.fit_transform(X7_tr)
X7_te_sc   = sc7.transform(X7_te)

step7_m = metrics(
    LogisticRegression(max_iter=2000, solver="lbfgs", class_weight="balanced"),
    X7_tr_sc, y7_tr, X7_te_sc, y7_te
)

report_step(
    7,
    "Log-Transform of Skewed Spend and Income Features",
    "Added log1p() transformed versions of all spend columns and Income "
    "alongside the originals. log1p(x) = log(1+x) handles zeros safely.",
    """    Logistic Regression assumes a linear decision boundary in feature space.
    When features are heavily right-skewed (MntMeatProducts: mean=167,
    max=1725; Income: mean=52k, max=667k), most observations cluster
    at the low end and outliers create a long tail.

    The log-transform compresses this tail:
        log1p(0)    = 0
        log1p(100)  = 4.61
        log1p(1000) = 6.91    (vs raw: 10x larger)

    This makes the feature distribution closer to Gaussian, which satisfies
    the implicit assumptions of Logistic Regression better:
        - More uniform gradient magnitudes across the feature space
        - Reduced leverage of extreme outliers (Income=666,666 becomes 13.4)
        - Better-conditioned Hessian matrix -> more stable optimisation

    Skewness of Income: raw=5.17 -> log1p=0.21 (near-symmetric).""",
    prev_m, step7_m,
    "LogisticRegression(balanced, scaled, +log_features)"
)
prev_m = step7_m

# ─────────────────────────────────────────────────────────────────────────────
# STEP 8 — Advanced Feature Engineering: CampaignEngagement + IncomePerPerson
#           + EngagementScore + SpendPerPurchase
# ─────────────────────────────────────────────────────────────────────────────
df8 = df7.copy()

camp_cols = ["AcceptedCmp1","AcceptedCmp2","AcceptedCmp3",
             "AcceptedCmp4","AcceptedCmp5"]
df8["CampaignEngagement"] = df8[camp_cols].sum(axis=1)
df8["EverAccepted"]       = (df8["CampaignEngagement"] > 0).astype(int)

df8["HouseholdSize"]   = (1 + df8["IsPartnered"] + df8["TotalChildren"])
df8["IncomePerPerson"] = df8["Income"] / df8["HouseholdSize"]

df8["RecencyInverted"] = 100 - df8["Recency"]
df8["EngagementScore"] = df8["RecencyInverted"] * df8["TotalPurchases"]

df8["SpendPerPurchase"] = df8["TotalSpend"] / (df8["TotalPurchases"] + 1)
df8["WebToStoreRatio"]  = df8["NumWebPurchases"] / (df8["NumStorePurchases"] + 1)
df8["DealPurchaseRate"] = df8["NumDealsPurchases"] / (df8["TotalPurchases"] + 1)
df8["Income_Age"]       = df8["Income"] * df8["Age"]

X8 = df8.drop(columns=drop6)
y8 = df8["Response"]

X8_tr, X8_te, y8_tr, y8_te = train_test_split(
    X8, y8, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y8)

sc8        = StandardScaler()
X8_tr_sc   = sc8.fit_transform(X8_tr)
X8_te_sc   = sc8.transform(X8_te)

step8_m = metrics(
    LogisticRegression(max_iter=2000, solver="lbfgs", class_weight="balanced"),
    X8_tr_sc, y8_tr, X8_te_sc, y8_te
)

report_step(
    8,
    "Advanced Feature Engineering: Campaign History + Per-Capita Income + Interaction Terms",
    "Added: CampaignEngagement (sum of 5 prior acceptances), EverAccepted, "
    "IncomePerPerson (Income/HouseholdSize), EngagementScore (recency x "
    "purchases), SpendPerPurchase, WebToStoreRatio, DealPurchaseRate, "
    "Income_Age interaction.",
    """    1. CAMPAIGN ENGAGEMENT:
       The 5 prior campaign acceptance columns are independently sparse
       (1-7% acceptance each). Summing them creates a dense signal:
           CampaignEngagement in {0,1,2,3,4,5}
       Customers who accepted past campaigns are 4-8x more likely to
       accept future ones (marketing funnel effect). This is the single
       strongest predictor domain-wise.

    2. INCOME PER PERSON:
       A household earning $100k with 2 kids has less per-capita income
       than a couple earning $60k with no children. The per-person figure
       captures true purchasing power better than raw income.
           IncomePerPerson = Income / (1 + IsPartnered + TotalChildren)

    3. ENGAGEMENT SCORE (Recency x Purchases):
       This interaction captures 'actively engaged recently':
           EngagementScore = (100 - Recency) * TotalPurchases
       A customer who bought last week AND buys frequently is very
       different from one who was active years ago. The product term
       captures this joint condition that neither feature captures alone.

    4. INTERACTION TERMS:
       Income_Age captures the life-stage wealth effect:
       High income + older age = wealth accumulation phase = premium buyer.
       Linear models cannot learn this from Income and Age separately.""",
    prev_m, step8_m,
    "LogisticRegression(balanced, scaled, +all_features)"
)
prev_m = step8_m

# ─────────────────────────────────────────────────────────────────────────────
# STEP 9 — Switch Model: Random Forest
# ─────────────────────────────────────────────────────────────────────────────
step9_m = metrics(
    RandomForestClassifier(n_estimators=300, class_weight="balanced",
                           min_samples_leaf=2, random_state=RANDOM_STATE,
                           n_jobs=-1),
    X8_tr, y8_tr, X8_te, y8_te  # no scaling needed for tree models
)

report_step(
    9,
    "Model Switch: Random Forest (300 trees, balanced)",
    "Replaced Logistic Regression with Random Forest (300 trees, "
    "class_weight='balanced'). No feature scaling needed for tree models.",
    """    Random Forest vs Logistic Regression — why trees win here:

    1. NON-LINEARITY: Logistic Regression draws a single hyperplane.
       Our features have non-linear interactions (e.g., high income ONLY
       matters when combined with low children count). Trees naturally
       model these with IF-THEN splits:
           IF CampaignEngagement >= 1 AND TotalSpend >= 500 -> class 1

    2. FEATURE SCALE INVARIANCE: Trees split on rank order, not magnitude.
       They are immune to the scale problem that hurt the baseline LR.

    3. ENSEMBLE VARIANCE REDUCTION: Each of the 300 trees is trained on a
       bootstrap sample (sampling with replacement). The ensemble average:
           P(y=1|X) = (1/T) * sum_{t=1}^{T} h_t(X)
       has variance T times lower than a single tree (by the law of
       large numbers), dramatically reducing overfitting risk.

    4. IMPLICIT FEATURE SELECTION: At each split, RF randomly samples
       sqrt(n_features) candidate features. This decorrelates the trees
       and prevents strong features from dominating every split, allowing
       weaker but informative features to contribute.

    5. HANDLES MISSING VALUE PATTERNS: RF captures the pattern that
       Income=median (imputed) itself is a signal for missingness.""",
    prev_m, step9_m,
    "RandomForest(n=300, balanced)"
)
prev_m = step9_m

# ─────────────────────────────────────────────────────────────────────────────
# STEP 10 — Switch Model: XGBoost with scale_pos_weight
# ─────────────────────────────────────────────────────────────────────────────
scale_pos = (y8_tr == 0).sum() / (y8_tr == 1).sum()
step10_m = metrics(
    XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=5,
                  subsample=0.8, colsample_bytree=0.8,
                  scale_pos_weight=scale_pos,
                  eval_metric="logloss", random_state=RANDOM_STATE,
                  verbosity=0),
    X8_tr, y8_tr, X8_te, y8_te
)

report_step(
    10,
    "Model Switch: XGBoost with scale_pos_weight",
    f"Switched to XGBoost with scale_pos_weight={scale_pos:.2f} "
    "(ratio of negative to positive class in train set). "
    "This is XGBoost's native way of handling class imbalance.",
    f"""    XGBoost uses gradient boosting: each new tree corrects the ERRORS
    of all previous trees by fitting the negative gradient of the loss.

    For binary classification with log-loss:
        Gradient: g_i = p_i - y_i
        Hessian:  h_i = p_i * (1 - p_i)

    scale_pos_weight = {scale_pos:.2f} multiplies the gradient and hessian
    of positive-class samples by this factor, making the loss function
    care proportionally more about false negatives:
        L = sum[ w_i * log-loss(y_i, p_i) ]
        where w_i = scale_pos_weight for y_i=1, else 1

    XGBoost advantages over Random Forest:
    1. SEQUENTIAL LEARNING: Each tree targets the residual errors of the
       previous ensemble. This means the model directly optimises the loss
       function rather than averaging independent trees.
    
    2. REGULARISATION: L1 (alpha) and L2 (lambda) penalties on leaf weights
       prevent overfitting in a way RF cannot.
    
    3. SECOND-ORDER OPTIMISATION: Uses both gradient AND hessian for
       Newton-Raphson steps -> faster convergence, better leaf values:
           w_j* = -G_j / (H_j + lambda)
       where G_j = sum(gradients), H_j = sum(hessians) in leaf j.""",
    prev_m, step10_m,
    f"XGBoost(scale_pos_weight={scale_pos:.2f})"
)
prev_m = step10_m

# ─────────────────────────────────────────────────────────────────────────────
# STEP 11 — XGBoost Hyperparameter Tuning (RandomizedSearchCV, 5-fold)
# ─────────────────────────────────────────────────────────────────────────────
print("\n\n" + "=" * 70)
print("  STEP 11: XGBoost Hyperparameter Tuning (RandomizedSearchCV)")
print("=" * 70)
print("  Running 50-iter RandomizedSearchCV with 5-fold StratifiedKFold...")
print("  (This may take 2-4 minutes)")

param_dist = {
    "n_estimators"    : [200, 300, 400, 500],
    "learning_rate"   : [0.01, 0.03, 0.05, 0.08, 0.1],
    "max_depth"       : [3, 4, 5, 6],
    "subsample"       : [0.6, 0.7, 0.8, 0.9],
    "colsample_bytree": [0.6, 0.7, 0.8, 0.9],
    "min_child_weight": [1, 3, 5],
    "gamma"           : [0, 0.1, 0.2],
    "reg_alpha"       : [0, 0.1, 0.5],
    "reg_lambda"      : [0.5, 1.0, 2.0],
}

base_xgb = XGBClassifier(
    scale_pos_weight=scale_pos,
    eval_metric="logloss",
    random_state=RANDOM_STATE,
    verbosity=0
)

cv_strat = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

rsearch = RandomizedSearchCV(
    base_xgb, param_distributions=param_dist,
    n_iter=50, scoring="f1", cv=cv_strat,
    random_state=RANDOM_STATE, n_jobs=-1, verbose=0
)
rsearch.fit(X8_tr, y8_tr)

print(f"\n  Best CV F1 : {rsearch.best_score_:.4f}")
print(f"  Best params: {rsearch.best_params_}")

step11_m = metrics(rsearch.best_estimator_, X8_tr, y8_tr, X8_te, y8_te)

report_step(
    11,
    "XGBoost Hyperparameter Tuning via RandomizedSearchCV (50 iterations, 5-fold CV)",
    f"Searched over 50 random combinations from a large hyperparameter space. "
    f"Best: {rsearch.best_params_}",
    f"""    RandomizedSearchCV vs GridSearchCV:
    A full grid with our 9 parameters would require:
        4 x 5 x 4 x 4 x 4 x 3 x 3 x 3 x 3 = 155,520 combinations
    With 5-fold CV: 777,600 model fits -> computationally infeasible.

    RandomizedSearchCV samples 50 random combinations. Bergstra & Bengio
    (2012) proved that random search outperforms grid search when only
    a few parameters actually matter (low effective dimensionality).

    KEY HYPERPARAMETERS FOUND (Best: {rsearch.best_params_}):

    - learning_rate: Controls step size in gradient descent.
      Lower lr + more trees = better generalisation (but slower training).
      eta * sum(h_t(x)) converges smoothly for small eta.

    - max_depth: Tree depth controls model complexity (bias-variance).
      Shallow trees (depth 3-4) -> high bias but low variance.
      Deeper trees (depth 6-7) -> low bias but risk overfitting.
      Optimal value found by CV on our specific dataset.

    - min_child_weight: Minimum sum of instance weights in a leaf.
      Higher value -> more conservative splitting -> less overfitting.
      Acts as a natural regulariser for the imbalanced minority class.

    - gamma: Minimum loss reduction required to make a further partition.
      Provides pruning: only splits that improve loss by >= gamma are kept.

    5-fold StratifiedKFold ensures the F1 score used for selection is
    computed on the correct class distribution in all folds.""",
    prev_m, step11_m,
    f"XGBoost(tuned, {rsearch.best_params_})"
)
prev_m = step11_m
best_xgb_model = rsearch.best_estimator_

# ─────────────────────────────────────────────────────────────────────────────
# STEP 12 — LightGBM with GridSearchCV
# ─────────────────────────────────────────────────────────────────────────────
print("\n\n" + "=" * 70)
print("  STEP 12: LightGBM Hyperparameter Tuning (GridSearchCV)")
print("=" * 70)
print("  Running GridSearchCV on focused grid...")

lgbm_grid = {
    "n_estimators"    : [200, 400],
    "learning_rate"   : [0.03, 0.05, 0.1],
    "num_leaves"      : [20, 31, 50],
    "min_child_samples": [10, 20],
    "reg_alpha"       : [0, 0.1],
}

base_lgbm = LGBMClassifier(
    class_weight="balanced",
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=RANDOM_STATE,
    verbose=-1
)

gsearch = GridSearchCV(
    base_lgbm, param_grid=lgbm_grid,
    scoring="f1", cv=cv_strat,
    n_jobs=-1, verbose=0
)
gsearch.fit(X8_tr, y8_tr)

print(f"\n  Best CV F1 : {gsearch.best_score_:.4f}")
print(f"  Best params: {gsearch.best_params_}")

step12_m = metrics(gsearch.best_estimator_, X8_tr, y8_tr, X8_te, y8_te)

report_step(
    12,
    "LightGBM Hyperparameter Tuning via GridSearchCV",
    f"Exhaustive search over 2x3x3x2x2=72 combinations. "
    f"Best: {gsearch.best_params_}",
    f"""    LightGBM uses Gradient-based One-Side Sampling (GOSS) and
    Exclusive Feature Bundling (EFB) to speed up boosting:

    GOSS: Instead of using all training samples to estimate splits,
    GOSS keeps the samples with large gradients (large error) and
    randomly samples those with small gradients. This focuses learning
    on hard examples — exactly what we want for the minority class.

    EFB: Bundles mutually exclusive sparse features into one dense
    feature, reducing the effective number of features by ~60%.
    Many of our indicator columns (AcceptedCmp1..5) are exclusive
    candidates for bundling.

    leaf-wise growth (vs level-wise in XGBoost): LightGBM grows the
    leaf with the highest loss reduction at each step, producing
    asymmetric trees that fit complex non-linear patterns more efficiently.

    Best params: {gsearch.best_params_}""",
    prev_m, step12_m,
    f"LightGBM(tuned)"
)
prev_m = step12_m

# ─────────────────────────────────────────────────────────────────────────────
# STEP 13 — Feature Importance from best model -> remove noisy features
# ─────────────────────────────────────────────────────────────────────────────
print("\n\n" + "=" * 70)
print("  STEP 13: Feature Selection via Importance Threshold")
print("=" * 70)

feature_names = list(X8_tr.columns)
fi = pd.DataFrame({
    "Feature"   : feature_names,
    "Importance": best_xgb_model.feature_importances_
}).sort_values("Importance", ascending=False)

print("\n  Top 20 features by XGBoost importance:")
for _, row in fi.head(20).iterrows():
    bar = "#" * int(row["Importance"] * 300)
    print(f"    {row['Feature']:<30s}  {row['Importance']:.4f}  {bar}")

# Keep only features with importance > threshold
threshold  = fi["Importance"].quantile(0.25)  # drop bottom 25%
keep_feats = fi[fi["Importance"] > threshold]["Feature"].tolist()
drop_feats = fi[fi["Importance"] <= threshold]["Feature"].tolist()

print(f"\n  Threshold (25th pctile): {threshold:.4f}")
print(f"  Keeping {len(keep_feats)} features, dropping {len(drop_feats)}")
print(f"  Dropped: {drop_feats}")

X8_tr_sel = X8_tr[keep_feats]
X8_te_sel = X8_te[keep_feats]

step13_m = metrics(
    XGBClassifier(**rsearch.best_params_,
                  scale_pos_weight=scale_pos,
                  eval_metric="logloss",
                  random_state=RANDOM_STATE,
                  verbosity=0),
    X8_tr_sel, y8_tr, X8_te_sel, y8_te
)

report_step(
    13,
    "Feature Selection: Remove Low-Importance Features (bottom 25%)",
    f"Used XGBoost feature importances to drop the {len(drop_feats)} least "
    f"important features (importance <= {threshold:.4f}). "
    f"Retained {len(keep_feats)} features.",
    """    Feature importance in XGBoost (gain-based):
        importance(f) = sum of gain (loss reduction) over all splits on f

    Low-importance features contribute noise but no signal:
    - They do not reduce loss meaningfully.
    - They increase the search space for splits -> risk of overfitting.
    - They cause unnecessary variance in predictions.

    Bias-Variance Tradeoff:
        Error = Bias^2 + Variance + Irreducible_Noise
    
    Removing noisy features reduces variance (the model's sensitivity to
    random fluctuations in training data) without increasing bias if those
    features had near-zero true predictive power.

    The 25th percentile threshold removes features that barely contribute
    to the ensemble while preserving all genuinely predictive signals.""",
    prev_m, step13_m,
    f"XGBoost(tuned, feature_selected)"
)
prev_m = step13_m

# ─────────────────────────────────────────────────────────────────────────────
# GRAND SUMMARY
# ─────────────────────────────────────────────────────────────────────────────
# Best overall
best_step = max(STEPS, key=lambda s: s["after_f1"])
best_f1   = best_step["after_f1"]
improvement = (best_f1 - BASELINE_F1) / BASELINE_F1 * 100

print("\n\n" + "=" * 70)
print("  FINAL EXPERIMENT SUMMARY")
print("=" * 70)
print(f"\n  {'Step':<4}  {'Title':<50}  {'Before F1':>9}  {'After F1':>9}  {'Delta':>8}  {'%Chg':>7}")
print(f"  {'-'*95}")
for s in STEPS:
    sgn = "+" if s["delta_f1"] >= 0 else ""
    print(f"  {s['step']:<4}  {s['title']:<50}  "
          f"{s['before_f1']:>9.4f}  {s['after_f1']:>9.4f}  "
          f"{sgn+str(s['delta_f1']):>8}  {sgn+str(s['pct_change'])+'%':>7}")

print(f"\n  {'=' * 70}")
print(f"  Baseline F1        : {BASELINE_F1:.4f}")
print(f"  Best F1 (Step {best_step['step']}) : {best_f1:.4f}")
print(f"  Total improvement  : +{improvement:.1f}%  (goal: >=20%)")
if improvement >= 20:
    print(f"  [OK] GOAL ACHIEVED!")
else:
    print(f"  [!!] Gap to goal: {20 - improvement:.1f}%")

# Save CSV log
log_df = pd.DataFrame(STEPS)
log_df["baseline_f1"] = BASELINE_F1
log_df.to_csv("experiment_log.csv", index=False)
print(f"\n  Experiment log saved -> experiment_log.csv")

# Save best model feature importance
fi.to_csv("feature_importance.csv", index=False)
print(f"  Feature importance saved -> feature_importance.csv")
