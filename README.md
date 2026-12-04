# Hidden Stockouts: Predicting Store-Level Inventory Record Errors in Fashion Retail

Machine Learning and Data Analytics (6COSC017C), Coursework 1.

## Problem

A store's system can show an item as in stock when it is not. Automatic reorders and stockout alerts trust that number, so the item silently runs out ("hidden stockout"). This project predicts, every week, which low-stock store-product records are likely to become impossible (negative on-hand quantity) within the next 14 days, so store staff can recount the riskiest items first.

- **Task:** supervised binary classification on highly imbalanced data (about 0.15% positives)
- **Models:** Logistic Regression, Random Forest, XGBoost, compared with a rule-based baseline
- **Imbalance handling:** no balancing vs class weights (cost-sensitive learning) vs SMOTE synthetic oversampling (training data only)
- **Validation:** time-based folds and a time-based train/test split with a two-week gap
- **Main metrics:** PR-AUC, ROC-AUC, TPR, TNR, precision, G-mean, precision@50 per week

## Data

Retail Transactions and Stocks Data, Version 1 (April 2026), Mendeley Data.
DOI: [10.17632/27x8mjm8k4.1](https://data.mendeley.com/datasets/27x8mjm8k4/1), licence CC BY 4.0.

Download the two CSV files from the Mendeley page and place them in `data/`:

- `data/retail_sales_ml_apl.csv` (125,751 daily sales records)
- `data/retail_inventory_ml_apl.csv` (284,755 time-valid stock records)

## Project structure

```
data/                     raw CSV files (not tracked by Git, see above)
notebooks/                Jupyter notebook with the full analysis
models/final_model.pkl    trained final pipeline (preprocessing + model)
app/app.py                Streamlit app
app/app_data/             small files exported by the notebook for the app
requirements.txt          pinned dependencies
pyproject.toml, uv.lock   locked environment (uv)
```

## How to run

Requires Python 3.12 or newer.

```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook notebooks/ml_cw1_hidden_stockouts.ipynb
streamlit run app/app.py
```

Or with uv: `uv sync` then `uv run streamlit run app/app.py`.

Running the notebook end to end takes about 10 minutes on a laptop and regenerates `models/` and `app/app_data/`.

## Deployment

Live app: *add your Streamlit Community Cloud link here*

## Licence

Code: MIT (see `LICENSE`). Data: CC BY 4.0, Jimmy Smith (2026), Mendeley Data (see DOI above).
