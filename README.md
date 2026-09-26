# E-Commerce Customer Intelligence

AI/ML project for customer segmentation and customer-intelligence modelling using the supplied 50,000-customer dataset.

## Models

### 1. Customer segmentation
K-Means evaluates K=2..8 using inertia and silhouette score, then selects the highest-silhouette K. The model uses behavioural variables and does not consume the dataset's precomputed segment labels.

### 2. Customer spending prediction
Target: `total_spent_usd`.

The model deliberately excludes `total_purchases` and `avg_order_value_usd` because:

`total_spent_usd = total_purchases × avg_order_value_usd`

It also excludes CLV, profitability, monetary/RFM and value-derived fields. Ridge, Random Forest and Extra Trees are compared using MAE, RMSE and R².

### 3. Customer value-category prediction
Target: `customer_value_category`.

The classifier predicts the supplied value category using independent demographic, engagement and behavioural attributes while excluding spending, CLV, profitability, RFM and value-derived fields. Logistic Regression, Random Forest and Extra Trees are compared using macro-F1 and weighted-F1.

### 4. Behavioural risk-category prediction
Target: `churn_risk_category`.

The model predicts the dataset's engineered risk category without using `churn_risk_score`, health/risk labels, RFM scores or CLV/value-derived variables.

**Important:** this is not future churn prediction. The dataset contains no future churn outcome or time horizon, so a genuine 30/60/90-day churn forecast cannot be established from this file alone.

## Training

Run from the repository root:

```powershell
Set-Location D:ecommerce_customer_intelligence
python -m src.models.segment_customers
python -m src.models.train_churn
python -m src.models.train_spending
python -m src.models.train_value_category
```

Artifacts are saved under `models/`.

## Dashboard

```powershell
python -m streamlit run app/app.py
```

The dashboard shows predicted segments, spending, value category, behavioural risk, customer lookup, country filtering and scored-data export.

## Leakage policy

Each target has an explicit feature-exclusion set. Target columns and deterministic/derived representations of the target are removed before training. Imputation, scaling and one-hot encoding are fitted inside scikit-learn pipelines.
