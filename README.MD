# Retail Demand Forecasting

Forecasting daily product demand 28 days ahead for a Walmart store, using the M5 dataset and LightGBM.

**Business question:** how many units of each product will this store sell over the next 28 days?
Better forecasts mean less waste (fresh food that expires) and fewer empty shelves.

![Actual vs forecast](images/actual_vs_forecast.png)

## Results

Evaluated with **backtesting over 5 consecutive 28-day windows** (Dec 2015 → May 2016).
Metric: **WAPE** (sum of absolute errors / sum of actual sales), which works with zero sales.

| Level | Baseline (28-day average) | LightGBM | Change |
|---|---|---|---|
| Product-day | 63.4% | 61.4% | -2.0 pts |
| Product-week | 36.3% | 34.6% | -1.7 pts |
| **Store-day** | **13.3%** | **6.9%** | **error cut by ~48%** |

- LightGBM beats the baseline in **all 5 windows and all 3 levels** (15/15 comparisons).
- At store level, the daily error drops from ~530 to ~275 units (store sells ~4,000 units/day).
- At product-day level the gain is small: individual daily sales of slow-moving products are mostly random noise.

![Backtest store WAPE](images/backtest_store_wape.png)

### Forecast for the next 28 days

The final model, retrained on all data up to 2016-05-22, forecasts the next 28 days
(2016-05-23 → 2016-06-19), using the real calendar (events, SNAP days) and planned prices for those dates.
The band shows the average store-level backtest error (±6.9%).

![Future forecast](images/future_forecast.png)

- The forecast keeps the weekly pattern (weekend peaks, midweek dips) and the historical level (~3,400-5,250 units/day).
- The highest peak is the first weekend of June, when weekend and SNAP days overlap.
- Memorial Day (May 30) shows a lower value, as learned from past holidays.
- These future values cannot be checked (no actual sales available); their reliability comes from the backtesting above.

## Data

- **Source:** [M5 Forecasting - Accuracy](https://www.kaggle.com/competitions/m5-forecasting-accuracy) (Walmart, 2011-2016).
- **Scope:** store **CA_3** (highest-volume store) and category **FOODS** (1,437 products).
- Raw data is not stored in the repo (see *How to run*).

The pipeline is parameterized by store and category, so it can be extended to all 10 stores.

## Approach

| Phase | Notebook | What it does |
|---|---|---|
| 1. Data | `01_data_loading.ipynb` | Filter store/category, reshape wide → long, join calendar and prices, remove days when a product was not yet on sale |
| 2. EDA | `02_eda.ipynb` | Trends, weekly pattern, SNAP effect, events, intermittent demand |
| 3. Baseline | `03_baseline.ipynb` | Naive weekly and 28-day moving average |
| 4. Features | `04_features.ipynb` | Lags, rolling means, price/discount and calendar features |
| 5. Model | `05_lightgbm.ipynb` | LightGBM (Tweedie), early stopping, Optuna tuning |
| 6. Evaluation | `06_evaluation.ipynb` | Backtesting over 5 windows at 3 aggregation levels, final 28-day forecast |

## Key findings from the EDA

- **Christmas:** the store is closed on Dec 25 → sales ≈ 0 every year.
- **Weekly pattern:** Sunday sells ~35% more than Thursday.
- **SNAP days** (food assistance, first 10 days of the month in California): **+14%** sales.
- **Events** have very different effects: Thanksgiving -37%, Labor Day +29%. Some events always fall on a Sunday (Super Bowl, Easter), so part of their effect is the weekday.
- **Number of products on sale doubled** (≈640 → ≈1,430) while total sales stayed flat since 2012 → average sales per product fell.
- **Intermittent demand:** 41% of product-days have zero sales → MAPE cannot be used.

## Modelling decisions

- **No data leakage:** forecast horizon is 28 days, so every sales-based feature uses data **at least 28 days old** (`lag_28`, `lag_35`, `lag_42`, rolling means shifted 28 days).
- **Time-based split:** never random. Train on the past, test on the next 28 days.
- **Tweedie objective:** suited to non-negative data with many zeros.
- **Model selection on a validation window**, never on the test set. Optuna (20 trials) tuned `learning_rate`, `num_leaves`, `min_child_samples` and `feature_fraction` with early stopping.
- **Removing days before a product's launch:** 19% of rows had no price and zero sales (product not yet on sale). Keeping them would teach the model fake zero demand.
- **Final model retrained on all data** (same parameters) before forecasting the future, so it learns from the most recent weeks.

| Model version | Product-day WAPE | Store-day WAPE |
|---|---|---|
| v1: default params, 300 trees | 61.5% | 5.4% |
| v2: early stopping, 148 trees | 62.1% | 6.1% |
| **v3: Optuna, 44 trees (final)** | **61.8%** | **5.4%** |

*(single test window: 2016-04-25 → 2016-05-22)*

## Limitations and next steps

- **Discount feature:** "regular price" is the highest price seen so far, so a permanent price drop looks like a long discount.
- **New products** have little history and are harder to forecast.
- **End of month without SNAP:** the model tends to overestimate the last days of the month, when SNAP benefits have already been spent.
- **Forecast horizon limited to 28 days:** all sales features are lagged 28+ days. Forecasting 2-3 months ahead would need a separate model with longer lags (84+ days) and assumptions about future prices and events.
- **One store and one category** only; next step is scaling to all stores.
- Optuna's best `learning_rate` and `num_leaves` ended near the edge of the search range → wider search could help.
- Coming next: an **LLM layer** that explains forecasts in plain language and a **Streamlit app with an agent** to query forecasts.

## How to run

1. Clone the repo and create a virtual environment:
   ```bash
   python -m venv .venv
   .venv\Scripts\activate        # Windows
   pip install -r requirements.txt
   ```
2. Download the data from [Kaggle](https://www.kaggle.com/competitions/m5-forecasting-accuracy/data) (accept the competition rules first) and put the CSV files in `data/raw/`.
3. Run the notebooks in order, from `01_data_loading.ipynb` to `06_evaluation.ipynb`.

## Project structure

```
retail-demand-forecasting/
├── data/
│   ├── raw/            # M5 CSV files (not in the repo)
│   └── processed/      # cleaned data and features (not in the repo)
├── images/             # charts used in this README
├── models/             # model params (.json); trained model is regenerated
├── notebooks/          # 01 → 06
├── app/                # Streamlit app (coming next)
├── requirements.txt
└── README.md
```
