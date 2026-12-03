# Retail Demand Forecasting

Forecasting daily product demand 28 days ahead for a Walmart store with LightGBM, and explaining each forecast in plain English with an LLM.

**Business question:** how many units of each product will this store sell over the next 28 days, and why?
Better forecasts mean less waste (fresh food that expires) and fewer empty shelves.

![Actual vs forecast](images/actual_vs_forecast.png)

## Results

Evaluated with **backtesting over 5 consecutive 28-day windows** (Dec 2015 → May 2016).
Metric: **WAPE** (sum of absolute errors / sum of actual sales), which works with zero sales.

| Level | Baseline (28-day average) | LightGBM | Change |
|---|---|---|---|
| Product-day | 63.4% | 61.4% | -2.0 pts |
| Product-week | 36.3% | 34.5% | -1.8 pts |
| **Store-day** | **13.3%** | **6.5%** | **error cut by ~51%** |

- LightGBM beats the baseline at all 3 levels, consistently across the backtest windows.
- At store level, the daily error drops from ~530 to ~260 units (store sells ~4,000 units/day).
- At product-day level the gain is small: individual daily sales of slow-moving products are mostly random noise.

![Backtest store WAPE](images/backtest_store_wape.png)

### Forecast for the next 28 days

The final model, retrained on all data up to 2016-05-22, forecasts the next 28 days
(2016-05-23 → 2016-06-19), using the real calendar (events, SNAP days) and planned prices for those dates.
The band shows the average store-level backtest error (±6.5%).

![Future forecast](images/future_forecast.png)

The forecast keeps the weekly pattern (weekend peaks, midweek dips) and the historical level.
These future values cannot be checked (no actual sales available); their reliability comes from the backtesting above.

### Explaining each forecast with an LLM

Each forecast can be explained in plain English for a store manager:

> *This Sunday's forecast of about 5.6 units is 11% higher than the typical recent level of 5.0 units.
> The strongest positive association is being a Sunday (+16%). This is partially offset by the price being
> 25% below regular, which is associated with a 16% lower level, because discounts in this store signal
> slow-moving items rather than promotions.*

How it works:
1. LightGBM `pred_contrib=True` gives the contribution of each feature to a prediction (same idea as SHAP).
   With the Tweedie objective, contributions are multipliers.
2. Contributions are grouped (product level, calendar, price) and translated into plain-language facts.
   **All numbers are computed in Python**; the LLM never does arithmetic.
3. An LLM (`qwen/qwen3.8-27b` on Groq, temperature 0.2) writes the explanation under a strict prompt:
   use only the facts, no invented reasons, effects are associations (not causes).

Tested on 4 contrasting cases (discount, odd discount, events, low seller): **no hallucinated facts or numbers**.

### Streamlit app

A small app lets anyone explore the forecast without running the notebooks:

- **Whole store:** last 90 days of actual sales + 28-day forecast.
- **By product:** products sorted by forecast volume, daily forecast vs typical level, price, discount, SNAP and events.
- **Explain a forecast:** pick a product and a day, and the LLM explains the forecast in plain English.
  The exact facts sent to the LLM are shown for transparency.

The app does not load the model: `08_app_data.ipynb` precomputes everything into a DuckDB file
(`forecast`, `facts`, `store_history` tables), and the app only reads it and calls the LLM.

## The discount story: what explainability revealed

This was the most instructive part of the project.

1. **v1.0** defined the regular price as the highest price ever seen (`cummax`). A permanent price drop
   looked like a discount forever.
2. The **LLM explanations** showed something strange: a 25% discount was associated with **lower** forecasts
   (-19%), while "regular price" was associated with higher ones. The metrics had not shown any problem.
3. **v1.1** redefined the regular price as the highest price of the **last 12 weeks**, so a permanent drop
   stops counting as a discount after 12 weeks. Store-day backtest error improved (6.9% → 6.5%),
   but the negative discount effect remained.
4. A **direct check on the data** (each product compared with its own average sales) settled it:

| Discount | Rows | Sales vs product's own average |
|---|---|---|
| 0% | 2,052,006 | 1.04 |
| 0-10% | 74,758 | 0.82 |
| 10-20% | 94,115 | 0.50 |
| 20-30% | 27,034 | 0.52 |
| 30%+ | 10,123 | 0.47 |

On discount days, products sell **about half** of their usual level. In this store, discounts look like
**markdowns of slow sellers**, not promotions that boost demand (reverse causality: products are discounted
*because* they sell poorly). The model was right; the assumption "discount = promotion" was wrong.
The explanations now describe this as an association and add this context, instead of saying the discount lowers sales.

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
| 7. Explanations | `07_llm_explanations.ipynb` | Feature contributions + LLM explanations, discount analysis |
| 8. App | `08_app_data.ipynb` + `app/app.py` | Precompute forecast, facts and history into DuckDB; Streamlit app |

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
- **Regular price = highest price of the last 12 weeks**, so permanent price drops stop counting as discounts.
- **Final model retrained on all data** (same parameters) before forecasting the future, so it learns from the most recent weeks.

| Model version (v1.1 features) | Product-day WAPE | Store-day WAPE |
|---|---|---|
| Baseline MA28 | 63.2% | 12.1% |
| v1: default params, 300 trees | 61.7% | 5.4% |
| v2: early stopping, 114 trees | 62.5% | 6.6% |
| **v3: Optuna, 104 trees (final)** | **61.3%** | **4.8%** |

*(single test window: 2016-04-25 → 2016-05-22)*

## Limitations and next steps

- **Discounts are markdowns, not promotions** in this data, so the model cannot estimate how much a real promotion would lift sales.
- **Regular price window:** during the first 12 weeks after a permanent price drop, the product still counts as discounted.
- **New products** have little history and are harder to forecast.
- **End of month without SNAP:** the model tends to overestimate the last days of the month, when SNAP benefits have already been spent.
- **Forecast horizon limited to 28 days:** all sales features are lagged 28+ days. Forecasting 2-3 months ahead would need a separate model with longer lags (84+ days) and assumptions about future prices and events.
- **LLM explanations** follow the factual rules reliably, but sometimes still use causal wording ("adds", "contributes"). A word-level check could enforce it.
- **One store and one category** only; next step is scaling to all stores.
- **Agent:** add a chat where an LLM agent answers questions by querying the forecast with SQL (tool calling).

## How to run

1. Clone the repo and create a virtual environment:
   ```bash
   python -m venv .venv
   .venv\Scripts\activate        # Windows
   pip install -r requirements.txt
   ```
2. Download the data from [Kaggle](https://www.kaggle.com/competitions/m5-forecasting-accuracy/data) (accept the competition rules first) and put the CSV files in `data/raw/`.
3. For the LLM explanations, create a `.env` file in the project root with your [Groq](https://console.groq.com) API key:
   ```
   GROQ_API_KEY=your_key_here
   ```
4. Run the notebooks in order, from `01_data_loading.ipynb` to `08_app_data.ipynb`.
5. Launch the app from the project root:
   ```bash
   streamlit run app/app.py
   ```

## Project structure

```
retail-demand-forecasting/
├── data/
│   ├── raw/            # M5 CSV files (not in the repo)
│   └── processed/      # cleaned data, features and forecast (not in the repo)
├── images/             # charts used in this README
├── models/             # model params (.json); trained models are regenerated
├── notebooks/          # 01 → 08
├── app/
│   ├── app.py          # Streamlit app
│   └── forecast.duckdb # generated by 08_app_data.ipynb (not in the repo)
├── .env                # Groq API key (not in the repo)
├── requirements.txt
└── README.md
```
