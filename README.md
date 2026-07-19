# Customer Churn Prediction

End-to-end churn pipeline on the IBM Telco dataset (7,043 customers): feature engineering, SMOTE for class imbalance, and a three-model benchmark.

## Results
| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| **Logistic Regression** | 74.0% | 50.7% | **79.1%** | **61.8%** |
| Random Forest | 77.2% | 56.9% | 58.3% | 57.6% |
| XGBoost | 77.9% | 58.5% | 58.0% | 58.3% |

- **SMOTE lifted churner recall from 52.1% to 79.1%** (the metric that matters: catching customers about to leave).
- 37 features after engineering (AvgMonthlySpend, NumServices, IsMonthToMonth, HasAutoPay, tenure buckets) and one-hot encoding.
- Top churn drivers: tenure, total charges, month-to-month contracts, fiber-optic internet.
- Honest finding: simple Logistic Regression beat XGBoost on F1 here — a good interview talking point about why fancier isn't always better.

## Setup
```bash
pip install pandas scikit-learn imbalanced-learn xgboost
# Dataset included (Telco-Customer-Churn.csv) or from:
# https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv
python train.py
```
