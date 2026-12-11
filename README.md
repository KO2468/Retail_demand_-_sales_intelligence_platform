# Store Sales Forecasting

Forecasts daily sales for 54 stores and 33 product families (Corporación Favorita data), 16 days ahead.

## Files

| File | Stage |
|---|---|
| `store_sales_project.ipynb` | Full pipeline: data cleaning, EDA, feature engineering, modeling, model evaluation and the 16-day forecast |
| `01_create_schema.sql` | SQL database: creates the `StoreSales` database, tables and views (SQL Server) |
| `02_load_data.sql` | SQL database: loads the cleaned CSV files and checks row counts |
| `03_analysis_queries.sql` | SQL database: the EDA questions answered in T-SQL |
| `Store Sales.docx` | EDA report with charts and insights |
| `raw/` | Optional: the 7 original Kaggle CSV files |
| `cleaned/` | The 7 cleaned CSV files (the notebook rewrites them when run) |
| `reports/` | `data_cleaning_report.csv`; running the notebook adds `model_evaluation.csv` and `forecast.csv` |

## How to run

1. Open `store_sales_project.ipynb` from this folder and run all cells from top to bottom. Requires pandas, numpy, matplotlib, seaborn, scikit-learn (1.4+), lightgbm and optuna. Peak memory is about 4-5 GB, and Optuna tuning is capped at 30 minutes.
2. Data: the notebook looks for the 7 original Kaggle CSV files ([download](https://www.kaggle.com/competitions/store-sales-time-series-forecasting/data)) in `raw/` or next to the notebook. If they are not there, it uses the cleaned copies in `cleaned/`, so it runs as delivered.
3. SQL: in `02_load_data.sql`, set `@folder` and `@folder2` to the full path of `cleaned\`, then run the three scripts in order in SQL Server. The cleaned files are already included, so this step does not need the notebook to be run first.

## Evaluation

Models are compared on a chronological holdout: the last 16 days of `train.csv` (2017-07-31 to 2017-08-15), matching the 16-day forecast horizon. The metric is RMSLE, and a simple baseline (each store/family's average over the previous 16 days) is included for reference. Results are saved to `reports/model_evaluation.csv`.
