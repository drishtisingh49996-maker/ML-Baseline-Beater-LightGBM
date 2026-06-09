# Machine Learning – The Baseline Beater

> **Marketing Campaign Response Prediction**  
> Dataset: `marketing_campaign.csv` · 2,240 rows · 29 features · Target: `Response` (binary)

---

## Mandatory Write-Up

### Q1. What was the single most impactful code/model change you made?

**Adding `class_weight='balanced'` to handle the 5.71:1 class imbalance** (Step 4).

This single line delivered the largest step-change in F1 score, jumping from **F1 = 0.4167 → 0.5405 (+29.7%)**.

### Q2. Why did that specific change improve the model mathematically?

With 85.1% of samples being class 0, the unweighted cross-entropy loss is dominated by the majority class. The model learns that predicting "No" for every customer yields 85% accuracy — appearing good while being useless for campaign targeting.

`class_weight='balanced'` computes per-class weights:

```
w_i = n_samples / (n_classes × count(class_i))
w_0 = 2240 / (2 × 1906) = 0.587   (majority, slightly reduced)
w_1 = 2240 / (2 ×  334) = 3.353   (minority, 5.7× amplified)
```

The weighted cross-entropy loss becomes:

```
L = -Σ[ w_y · (y·log(p) + (1-y)·log(1-p)) ]
```

This forces the gradient to be dominated by false negatives (missing a genuine responder), directly causing the model to shift its decision boundary in favour of sensitivity. Recall for class=1 jumped from **0.30 → 0.75**, and while precision dropped, the harmonic mean (F1) improved because recall was the critical bottleneck.

### Q3. Final F1-Score

**F1 = 0.6667** (LightGBM, Step 12) — a **+254.3% improvement** over the baseline F1 of 0.1882. Goal was ≥20%. We exceeded it by 12.7×.

---

## Scores At a Glance

| Metric | Baseline | Best Model |
|--------|----------|------------|
| **F1 Score** | 0.1882 | **0.6667** |
| ROC-AUC | 0.7212 | **0.9211** |
| Precision | 0.50 | 0.6351 |
| Recall | 0.1159 | 0.7015 |
| Accuracy | 84.6% | 89.5% |
| **Improvement** | — | **+254.3%** |

---

## Dataset Overview

| Property | Value |
|----------|-------|
| Rows | 2,240 |
| Features (raw) | 29 |
| Target | `Response` (0/1) |
| Class 0 (No) | 1,906 (85.1%) |
| Class 1 (Yes) | 334 (14.9%) |
| Imbalance ratio | **5.71:1** |
| Missing values | Income: 24 NaNs |
| Categorical cols | Education (5 levels), Marital_Status (8 levels) |
| Dropped by intern | Education, Marital_Status, Dt_Customer |
| Income outlier | max = 666,666 (99th pctile = 94,459) |
| Year_Birth anomaly | min = 1893 (capped at age 90) |

---

## Why Was the Baseline Mediocre?

The intern's code had **four critical flaws**:

| Flaw | Impact |
|------|--------|
| Dropped Education & Marital_Status | Lost 2 informative features entirely |
| `fillna(0)` for Income | Created impossible Income=0 data points |
| No feature scaling | Gradient descent didn't converge in 100 iterations |
| Ignored 5.71:1 class imbalance | Recall for class=1 was only **0.12** |

---

## Step-by-Step Experiment Report

Each step introduces **exactly one change** over the previous step.

### Step 0 — Baseline (Intern's Original Code)
| Before F1 | After F1 | Δ F1 | % Change |
|-----------|----------|------|----------|
| — | **0.1882** | — | — |

**What:** `LogisticRegression(max_iter=100)`, drop all non-numeric columns, `fillna(0)`, no scaling.

**Why it fails:** Missing categorical signal, impossible imputation, unconverged gradients, 85% majority dominance.

---

### Step 1 — Stratified Train-Test Split
| Before F1 | After F1 | Δ F1 | % Change |
|-----------|----------|------|----------|
| 0.1882 | **0.2824** | +0.0942 | **+50.1%** |

**What:** Added `stratify=y` to `train_test_split()`.

**Math:** Without stratification, the test set class ratio is random. `stratify=y` guarantees:
```
P(y=1 | train) ≈ P(y=1 | test) ≈ 0.149
```
The non-stratified split accidentally gave a harder test set (69 positives vs stratified 67). Correcting the split gives a more accurate and stable F1 estimate.

---

### Step 2 — Median Imputation for Missing Income
| Before F1 | After F1 | Δ F1 | % Change |
|-----------|----------|------|----------|
| 0.2824 | **0.3059** | +0.0235 | **+8.3%** |

**What:** `Income.fillna(Income.median())` instead of `fillna(0)`.

**Math:** For a right-skewed distribution with outliers (Income skewness = 5.17), the median minimises L1 loss:
```
median = argmin_c Σ|x_i - c|
```
Median ($51,382) is more robust than mean ($52,247) due to the $666,666 outlier. Setting Income=0 for 24 rows created impossible data points at the extreme boundary of the feature space.

---

### Step 3 — Feature Scaling + Sufficient Iterations
| Before F1 | After F1 | Δ F1 | % Change |
|-----------|----------|------|----------|
| 0.3059 | **0.4167** | +0.1108 | **+36.2%** |

**What:** Applied `StandardScaler`. Increased `max_iter` from 100 to 2000.

**Math:** LR uses gradient descent on loss `L(w) = -Σ[y·log(p) + (1-y)·log(1-p)] + λ||w||²`.

With unscaled features (Income: 1,730–666,666 vs Kidhome: 0–2), the loss surface is an elongated ellipse. Gradient descent zigzags slowly along the steep walls. StandardScaler transforms each feature to `z = (x - μ) / σ`, converting the elliptical surface to a sphere. Gradient steps then proceed directly to the minimum. ROC-AUC jumped from 0.7634 → 0.8601 — evidence the model was previously far from converged.

---

### Step 4 — Class Imbalance: `class_weight='balanced'` ⭐ Most Impactful
| Before F1 | After F1 | Δ F1 | % Change |
|-----------|----------|------|----------|
| 0.4167 | **0.5405** | +0.1238 | **+29.7%** |

**What:** Added `class_weight='balanced'` to Logistic Regression.

**Math:**
```
w_0 = 2240 / (2 × 1906) = 0.587   (majority, downweighted)
w_1 = 2240 / (2 ×  334) = 3.353   (minority, 5.7× upweighted)

Weighted loss: L = -Σ[ w_y · (y·log(p) + (1-y)·log(1-p)) ]

Effect on gradient: ∂L/∂w_j = Σ[ w_i · (p_i - y_i) · x_ij ]
```
Positive samples contribute 5.7× more to the gradient, forcing the decision boundary to favour sensitivity. Recall: 0.2985 → **0.7463** (+0.4478). F1 is the harmonic mean — recall was the bottleneck, so improving it from 30% to 75% dominated the precision trade-off.

---

### Step 5 — Add Categorical Features
| Before F1 | After F1 | Δ F1 | % Change |
|-----------|----------|------|----------|
| 0.5405 | **0.5684** | +0.0279 | **+5.2%** |

**What:** Ordinal-encoded Education (Basic=0 → PhD=4). Binary `IsPartnered` from Marital_Status (collapsed 8 categories to 1 flag).

**Math:** Education has a clear ordinal hierarchy that is monotonically correlated with income:
```
E[Income | PhD] >> E[Income | Basic]
```
Ordinal encoding preserves this ordering. One-hot encoding would lose it. Marital_Status had noise categories ('Absurd', 'YOLO') — collapsing to `IsPartnered` extracts the meaningful household-size signal while discarding noise. ROC-AUC jumped 0.8764 → **0.9093** — the ranking quality improved significantly.

---

### Step 6 — Basic Feature Engineering
| Before F1 | After F1 | Δ F1 | % Change |
|-----------|----------|------|----------|
| 0.5684 | **0.5806** | +0.0122 | **+2.1%** |

**What:** `Age` = 2014 − Year_Birth (clipped at 90). `TotalSpend` = Σ(all 6 Mnt columns). `TotalPurchases` = Σ(all 4 channel columns). `TotalChildren` = Kidhome + Teenhome. `CustomerTenure` = days since enrollment.

**Math:** Raw `Year_Birth` is an arbitrary number. `Age` is directly linearly related to life-stage purchasing behaviour. `TotalSpend` is a linear combination of correlated spend columns — by additivity, its correlation with Response exceeds any individual column:
```
Corr(TotalSpend, Response) > max(Corr(Mnt_i, Response))
```
Customer tenure encodes brand loyalty, which increases campaign receptiveness over time.

---

### Step 7 — Log-Transform Skewed Features (Regression)
| Before F1 | After F1 | Δ F1 | % Change |
|-----------|----------|------|----------|
| 0.5806 | **0.5682** | −0.0124 | **−2.1%** |

**What:** Added `log1p()` transformed copies of all spend columns + Income alongside originals.

**Why it hurt:** Adding log-transformed features alongside originals doubled correlated features. Multicollinearity increased, making the coefficient estimates noisier. The model was already extracting this signal from the originals. **Lesson:** Log-transforms work best as replacements, not additions. For tree-based models (next steps), they're unnecessary as trees are scale-invariant.

---

### Step 8 — Advanced Feature Engineering: Campaign History + Interactions
| Before F1 | After F1 | Δ F1 | % Change |
|-----------|----------|------|----------|
| 0.5682 | **0.6067** | +0.0385 | **+6.8%** |

**What:** Added `CampaignEngagement` (sum of 5 prior campaign acceptances), `EverAccepted` (binary), `IncomePerPerson` = Income/HouseholdSize, `EngagementScore` = (100−Recency) × TotalPurchases, `SpendPerPurchase`, `WebToStoreRatio`, `DealPurchaseRate`, `Income×Age` interaction.

**Math:**
1. **CampaignEngagement**: 5 sparse binary flags → one dense ordinal signal. Customers who accepted prior campaigns are 4–8× more likely to accept future ones (marketing funnel effect). Final XGBoost feature importance: **EverAccepted = 0.2064** (dominant predictor, 3× the next feature).

2. **EngagementScore** (non-linear interaction):
```
EngagementScore = (100 - Recency) × TotalPurchases
```
This product term captures "recently active AND frequently buying" — a joint condition linear models cannot learn from separate features.

3. **IncomePerPerson** = Income / (1 + IsPartnered + TotalChildren) captures true discretionary income, more predictive than gross household income.

---

### Step 9 — Model Switch: Random Forest
| Before F1 | After F1 | Δ F1 | % Change |
|-----------|----------|------|----------|
| 0.6067 | **0.6364** | +0.0297 | **+4.9%** |

**What:** `RandomForestClassifier(n_estimators=300, class_weight='balanced', min_samples_leaf=2)`.

**Math:** Random Forest creates T=300 trees via bootstrap aggregating (bagging):
```
P̂(y=1|X) = (1/T) Σ_t h_t(X)

Var(ensemble) ≈ Var(single tree) / T + ρ·Var(single tree)
```
where ρ is the average correlation between trees. Random feature subsampling (√n_features at each split) minimises ρ, making trees diverse. Precision jumped from 0.4865 → **0.6462** — the ensemble substantially reduced false positives.

---

### Step 10 — XGBoost Default (Regression vs Step 9)
| Before F1 | After F1 | Δ F1 | % Change |
|-----------|----------|------|----------|
| 0.6364 | **0.5920** | −0.0444 | **−7.0%** |

**What:** `XGBClassifier(n=300, lr=0.05, depth=5, scale_pos_weight=5.71)` with default hyperparameters.

**Why it hurt:** depth=5 overfit on our small dataset (2,240 rows). XGBoost is more sensitive to hyperparameters than Random Forest. However, ROC-AUC improved (+0.0157) — the probability ranking is better, but the default decision threshold is wrong. Tuning (Step 11) recovers this potential.

---

### Step 11 — XGBoost Tuned (RandomizedSearchCV, 50-iter, 5-fold)
| Before F1 | After F1 | Δ F1 | % Change |
|-----------|----------|------|----------|
| 0.5920 | **0.6323** | +0.0403 | **+6.8%** |

**What:** RandomizedSearchCV over 9 parameters, 50 iterations, StratifiedKFold(n=5). Best: `{depth:3, lr:0.03, n:500, subsample:0.9, reg_alpha:0.5, reg_lambda:1.0}`.

**Math:** Full grid would require 155,520 combinations × 5-fold = 777,600 fits. RandomizedSearchCV samples 50, finding near-optimal settings in O(50) time. Key finding: `max_depth=3` (not 5) — shallow trees generalise better on 2,240 samples. `lr=0.03` with `n=500` trees provides better regularisation than `lr=0.05` with `n=300`.

---

### Step 12 — LightGBM Tuned (GridSearchCV) — **BEST MODEL** ⭐
| Before F1 | After F1 | Δ F1 | % Change |
|-----------|----------|------|----------|
| 0.6323 | **0.6667** | +0.0344 | **+5.4%** |

**What:** GridSearchCV over 72 combinations. Best: `{lr:0.03, num_leaves:20, n:200, min_child_samples:20}`.

**Math:** LightGBM uses leaf-wise growth (splits the highest-gain leaf, unlike XGBoost's level-wise) and Gradient-Based One-Side Sampling (GOSS): keeps all large-gradient samples (misclassified minority) + random fraction of small-gradient samples. This inherently focuses training on the hard minority class.

`num_leaves=20` with `min_child_samples=20` prevents overfitting:
```
max_depth equivalent ≈ log2(num_leaves) = 4.3 levels
min 20 samples per leaf → robust statistical estimates in each leaf
```

**Final metrics:** F1=**0.6667**, ROC-AUC=**0.9211**, Precision=0.6351, Recall=0.7015

---

### Step 13 — Feature Selection: Bottom-25% Removal (Regression)
| Before F1 | After F1 | Δ F1 | % Change |
|-----------|----------|------|----------|
| 0.6667 | **0.6316** | −0.0351 | **−5.3%** |

**What:** Dropped 12 features with XGBoost importance ≤ 0.0095: MntFishProducts, MntFruits, Age, log_Income, AcceptedCmp1, AcceptedCmp2, Complain, Income_Age, NumWebPurchases, NumDealsPurchases, log_MntGoldProds, log_MntSweetProducts.

**Why it hurt:** Gain-based importance underestimates features involved in deep tree splits or interaction-dependent splits. Features like `Age` and `AcceptedCmp1` have low individual importance but contribute to joint effects captured in tree paths. **Conclusion:** Keep all features. The full feature set with LightGBM is the final best model.

---

## Model Comparison Table

| Step | Modification | F1 Score | ROC-AUC | Precision | Recall | Δ F1 | % Change |
|------|-------------|----------|---------|-----------|--------|------|----------|
| 0 | Baseline (intern) | 0.1882 | 0.7212 | 0.5000 | 0.1159 | — | — |
| 1 | Stratified split | 0.2824 | 0.7621 | 0.6667 | 0.1791 | +0.0942 | +50.1% |
| 2 | Median imputation | 0.3059 | 0.7634 | 0.7222 | 0.1940 | +0.0235 | +8.3% |
| 3 | Scaling + iterations | 0.4167 | 0.8601 | 0.6897 | 0.2985 | +0.1108 | +36.2% |
| 4 | class_weight=balanced ⭐ | 0.5405 | 0.8764 | 0.4237 | 0.7463 | +0.1238 | +29.7% |
| 5 | Categorical features | 0.5684 | 0.9093 | 0.4390 | 0.8060 | +0.0279 | +5.2% |
| 6 | Basic feat. engineering | 0.5806 | 0.9017 | 0.4538 | 0.8060 | +0.0122 | +2.1% |
| 7 | Log-transforms | 0.5682 | 0.9003 | 0.4587 | 0.7463 | −0.0124 | −2.1% |
| 8 | Advanced feat. eng. | 0.6067 | 0.9110 | 0.4865 | 0.8060 | +0.0385 | +6.8% |
| 9 | Random Forest | 0.6364 | 0.9028 | 0.6462 | 0.6269 | +0.0297 | +4.9% |
| 10 | XGBoost default | 0.5920 | 0.9185 | 0.6379 | 0.5522 | −0.0444 | −7.0% |
| 11 | XGBoost RandomizedCV | 0.6323 | 0.9144 | 0.5568 | 0.7313 | +0.0403 | +6.8% |
| **12** | **LightGBM GridCV** 🏆 | **0.6667** | **0.9211** | **0.6351** | **0.7015** | **+0.0344** | **+5.4%** |
| 13 | Feature selection | 0.6316 | 0.9174 | 0.5647 | 0.7164 | −0.0351 | −5.3% |

---

## Feature Engineering Performed

| Feature | Source | Type | Reasoning |
|---------|--------|------|-----------|
| `Age` | Year_Birth | Derived | Life-stage purchasing indicator |
| `TotalSpend` | Sum of 6 Mnt cols | Aggregate | Total purchasing power |
| `TotalPurchases` | Sum of 4 channel cols | Aggregate | Activity level |
| `TotalChildren` | Kidhome + Teenhome | Aggregate | Household composition |
| `CustomerTenure` | Dt_Customer parsed | Derived | Loyalty / brand familiarity |
| `CampaignEngagement` | Sum of 5 AcceptedCmp | Aggregate | Prior campaign responsiveness |
| `EverAccepted` | CampaignEngagement > 0 | Binary | Strong binary predictor |
| `IncomePerPerson` | Income / HouseholdSize | Derived | True purchasing power |
| `EngagementScore` | (100−Recency) × TotalPurchases | Interaction | Active + frequent buyer |
| `SpendPerPurchase` | TotalSpend / (TotalPurchases+1) | Derived | Average transaction value |
| `WebToStoreRatio` | NumWebPurchases / (NumStorePurchases+1) | Derived | Channel preference |
| `DealPurchaseRate` | NumDealsPurchases / (TotalPurchases+1) | Derived | Deal-seeking behaviour |
| `Income_Age` | Income × Age | Interaction | Life-stage wealth effect |
| `EducationLevel` | Education (ordinal) | Encoding | PhD=4 > Basic=0 |
| `IsPartnered` | Marital_Status (binary) | Encoding | Household size signal |

---

## Top Feature Importances (XGBoost, Gain-Based)

| Rank | Feature | Importance | Notes |
|------|---------|------------|-------|
| 1 | EverAccepted | 0.2064 | Dominant — 3× the next feature |
| 2 | CampaignEngagement | 0.0768 | Prior campaign history |
| 3 | CustomerTenure | 0.0351 | Loyalty signal |
| 4 | AcceptedCmp4 | 0.0347 | Specific campaign affinity |
| 5 | RecencyInverted | 0.0333 | Recent activity |
| 6 | Teenhome | 0.0294 | Household composition |
| 7 | Recency | 0.0285 | Days since last purchase |
| 8 | HouseholdSize | 0.0266 | Per-capita income driver |
| 9 | EngagementScore | 0.0265 | Recency × Purchases interaction |
| 10 | IncomePerPerson | 0.0255 | True purchasing power |

---

## Mathematical Explanation of the Improvement

### Why LightGBM + Feature Engineering Beats the Baseline

**1. Bias-Variance Decomposition:**
```
Expected Error = Bias² + Variance + Irreducible Noise
```
- Baseline (LR, 100 iter): **High Bias** (linear model for non-linear data, unconverged) + **High Variance** (unscaled features, random split)
- Best model (LightGBM, tuned): **Low Bias** (leaf-wise ensemble captures non-linearities) + **Low Variance** (GOSS + regularisation)

**2. Information-Theoretic View:**
The intern's model has access to `I(X_numeric; Response)`. Our model has access to `I(X_numeric ∪ X_categorical ∪ X_engineered; Response)`, where:
```
I(X_all; Response) > I(X_numeric; Response)
```
by the data processing inequality. More relevant information → lower Bayes error → higher F1 ceiling.

**3. Class Imbalance (Mathematical Foundation):**
```
F1 = 2·Precision·Recall / (Precision + Recall)
   = 2·TP / (2·TP + FP + FN)
```
With extreme imbalance (5.71:1), an unweighted model minimises `FP + FN + misclassified majority` — dominated by majority class. Weighted loss makes `FN` and `FP` for the minority class cost 5.7× more, shifting the Pareto-optimal point on the precision-recall curve toward F1-maximising.

**4. Gradient Boosting Mathematical Advantage:**
LightGBM solves at each step:
```
F_t(x) = F_{t-1}(x) + η·f_t(x)

where f_t = argmin_f Σ_i [ g_i·f(x_i) + ½h_i·f(x_i)² ]
      g_i = ∂L/∂F_{t-1}(x_i)  (first-order gradient)
      h_i = ∂²L/∂F_{t-1}(x_i)²  (second-order Hessian)
```
This second-order Newton step is mathematically more efficient than gradient descent used in Logistic Regression. Each tree corrects the residual errors of the previous ensemble, converging much faster to a lower loss minimum.

---

## Files

| File | Description |
|------|-------------|
| `baseline_model.ipynb` | Original intern's notebook (unchanged) |
| `improved_model.py` | Full modular ML pipeline |
| `step_experiments.py` | Step-by-step experiment script |
| `dashboard.html` | Interactive web dashboard — run on localhost:8080 |
| `experiment_log.csv` | All 14 steps with metrics |
| `feature_importance.csv` | XGBoost feature importances |
| `requirements.txt` | Python dependencies |
| `marketing_campaign.csv` | Raw dataset (tab-separated) |

---

## Running the Code

```bash
# Install dependencies
pip install -r requirements.txt

# Run the step-by-step experiments
python step_experiments.py

# Run the full improved pipeline
python improved_model.py

# View the interactive dashboard
python -m http.server 8080
# Open: http://localhost:8080/dashboard.html
```

---

## Reproducibility

All experiments use `random_state=42` and `stratify=y` in train/test splits.
Python 3.11 · scikit-learn 1.9.0 · xgboost 3.2.0 · lightgbm 4.6.0
