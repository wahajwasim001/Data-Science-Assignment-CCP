# Telecom Customer Churn: EDA and Baseline Models
Dataset: IBM Telco Customer Churn (data/telco.csv, 7,043 rows).
Run: `pip install -r requirements.txt && python src/analysis.py && python src/make_report.py`
Outputs: figures/, outputs/results.json, outputs/model_comparison.csv, Churn_Analysis_Report.pdf. Seed = 42.
Models: Logistic Regression and KNN (K chosen by 5-fold CV on training data). Transforms are fit inside sklearn Pipelines after the train/test split.
