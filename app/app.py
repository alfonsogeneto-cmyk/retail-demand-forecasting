import os
from pathlib import Path

import duckdb
import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from groq import Groq
import altair as alt

st.set_page_config(page_title="Demand Forecast", layout="wide")
st.title("Store CA_3 FOODS: 28-day demand forecast")

# 1. Load data from DuckDB
database_file = Path(__file__).parent / "forecast.duckdb"
connection = duckdb.connect(str(database_file), read_only=True)

forecast = connection.execute("SELECT * FROM forecast").df()
store_history = connection.execute("SELECT * FROM store_history").df()

connection.close()

# 2. Store chart: last 90 days of actual sales + 28-day forecast
store_forecast = forecast.groupby("date", as_index=False)["forecast"].sum()

store_chart = pd.concat([
    store_history.rename(columns={"sales": "Actual sales"}),
    store_forecast.rename(columns={"forecast": "Forecast"}),
]).set_index("date")

st.subheader("Whole store")
store_chart_long = store_chart.reset_index().melt(id_vars="date", var_name="series", value_name="units")

store_plot = alt.Chart(store_chart_long).mark_line().encode(
    x=alt.X("date:T", title="Date"),
    y=alt.Y("units:Q", title="Units sold per day"),
    color=alt.Color("series:N", title=None)
)
st.altair_chart(store_plot, use_container_width=True)

# 3. Product chart: choose a product and see its forecast
st.subheader("By product")

products_by_volume = (
    forecast.groupby("item_id")["forecast"].sum()
    .sort_values(ascending=False)
    .index.tolist()
)
selected_product = st.selectbox("Product (sorted by forecast volume)", products_by_volume)

product_forecast = forecast[forecast["item_id"] == selected_product].sort_values("date")

product_chart_long = product_forecast[["date", "forecast", "typical_level"]].melt(
    id_vars="date", var_name="series", value_name="units"
)

product_plot = alt.Chart(product_chart_long).mark_line().encode(
    x=alt.X("date:T", title="Date"),
    y=alt.Y("units:Q", title="Units per day"),
    color=alt.Color("series:N", title=None)
)
st.altair_chart(product_plot, use_container_width=True)
st.dataframe(
    product_forecast[["date", "weekday", "forecast", "typical_level", "difference_pct",
                      "sell_price", "discount_pct", "is_snap_day", "event"]],
    hide_index=True
)

# 4. LLM explanation for one product-day
st.subheader("Explain a forecast")

load_dotenv(Path(__file__).parent.parent / ".env")
client = Groq(api_key=os.getenv("GROQ_API_KEY"))
llm_model = "qwen/qwen3.8-27b"

system_prompt = """You are a retail demand analyst explaining forecasts to a store manager.

Rules:
- Use ONLY the facts provided. Never invent reasons (weather, competitors, marketing, etc.).
- Start by comparing the forecast with the typical recent level, using ONLY the "Difference vs typical level" given. Never calculate percentages yourself.
- Then mention the 2 or 3 drivers with the largest effect, from largest to smallest, using the exact percentages given.
- Effects are associations compared with an average product-day, not causes. Never say a factor "reduces", "causes", "drives" or "contributes" to sales; say it is "associated with" higher or lower sales.
- If there is a discount with a negative effect, explain it using the context note provided (discounted products in this store historically sell below their usual level). Never say the discount itself lowers sales.
- Never mention a promotion or discount if the facts say "regular price".
- Use the numbers exactly as written in the facts. Never add decimals.
- Write 3 or 4 short sentences in plain English, no jargon, no technical feature names.
"""

available_dates = product_forecast["date"].dt.date.tolist()
selected_date = st.selectbox("Day", available_dates)

if st.button("Explain this forecast"):
    connection = duckdb.connect(str(database_file), read_only=True)
    facts = connection.execute(
        "SELECT facts FROM facts WHERE item_id = ? AND CAST(date AS DATE) = ?",
        [selected_product, selected_date]
    ).fetchone()[0]
    connection.close()

    with st.spinner("Asking the LLM..."):
        response = client.chat.completions.create(
            model=llm_model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Explain this forecast:\n\n{facts}"}
            ],
            temperature=0.2,
            reasoning_format="hidden"
        )

    st.success(response.choices[0].message.content)

    with st.expander("Facts sent to the LLM"):
        st.text(facts)