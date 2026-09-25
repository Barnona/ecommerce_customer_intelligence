# E-Commerce Customer Intelligence

AI/ML project for customer segmentation, churn-risk prediction, and customer value analysis.

## Workflow
1. Exploratory Data Analysis
2. Data cleaning and leakage analysis
3. Feature engineering
4. Customer segmentation
5. Churn prediction
6. Customer value/CLV modelling
7. Evaluation and explainability
8. Deployment/dashboard

## Run the training pipelines

These commands work even when Python is installed on another drive. Run them
from the project root, or use the absolute project path:

```powershell
Set-Location D:\ecommerce_customer_intelligence
python -m src.models.segment_customers
python -m src.models.train_churn
python -m src.models.train_clv
```

The model functions can also be imported directly. Churn treats `High` and
`Very High` risk as the positive class, while the feature builder removes
derived risk/CLV labels and their source columns from the corresponding model.
