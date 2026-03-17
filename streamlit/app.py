"""
A Streamlit app for loading MLflow models and making forecasts.

This keeps the same core idea as your current UI:
- load latest model artifacts from MLflow / MinIO-backed storage
- accept CSV, manual values, or sample data
- run prediction
- show a basic chart and let user download the forecast

It intentionally skips extra UI stuff so the code is easier to read/maintain.
"""

from __future__ import annotations

from datetime import datetime, timedelta
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from simple_model_loader import SimpleModelLoader
from simple_predictor import SimplePredictor


st.set_page_config(page_title="Sales Forecast", page_icon="📈", layout="centered")


# keep these objects in session_state so they dont reset on every rerun
if "loader" not in st.session_state:
    st.session_state.loader = SimpleModelLoader()
    st.session_state.predictor = SimplePredictor(st.session_state.loader)
    st.session_state.models_loaded = False
    st.session_state.run_id = None
    st.session_state.input_df = None
    st.session_state.result = None



def make_sample_data(days: int = 60, avg_sales: int = 800, volatility: int = 15) -> pd.DataFrame:
    """Create sunthetic history data for quick testing."""
    dates = pd.date_range(end=datetime.now(), periods=days, freq="D")

    trend = np.linspace(0, avg_sales * 0.08, days)
    weekly = avg_sales * 0.18 * np.sin(2 * np.pi * np.arange(days) / 7)
    noise = np.random.normal(0, avg_sales * volatility / 100, days)

    sales = np.maximum(avg_sales + trend + weekly + noise, 0)

    return pd.DataFrame(
        {
            "date": dates,
            "store_id": "store_001",
            "sales": sales,
        }
    )



def build_chart(history_df: pd.DataFrame, forecast_df: pd.DataFrame) -> go.Figure:
    """Simple history + forecast chart."""
    fig = go.Figure()

    # fig.add_trace(
    #     go.Scatter(
    #         x=pd.to_datetime(history_df["date"]),
    #         y=history_df["sales"],
    #         mode="lines",
    #         name="History",
    #     )
    # )

    fig.add_trace(
        go.Scatter(
            x=pd.to_datetime(forecast_df["date"]),
            y=forecast_df["predicted_sales"],
            mode="lines",
            name="Forecast",
        )
    )

    # confidence band is very basic, but its enough for a lightweight UI
    # fig.add_trace(
    #     go.Scatter(
    #         x=pd.to_datetime(forecast_df["date"]),
    #         y=forecast_df["upper_bound"],
    #         mode="lines",
    #         line=dict(width=0),
    #         showlegend=False,
    #         hoverinfo="skip",
    #     )
    # )
    # fig.add_trace(
    #     go.Scatter(
    #         x=pd.to_datetime(forecast_df["date"]),
    #         y=forecast_df["lower_bound"],
    #         mode="lines",
    #         fill="tonexty",
    #         line=dict(width=0),
    #         name="Confidence band",
    #         hoverinfo="skip",
    #     )
    # )

    fig.update_layout(
        title="Sales forecast",
        xaxis_title="Date",
        yaxis_title="Sales",
        hovermode="x unified",
        height=450,
        margin=dict(l=10, r=10, t=50, b=10),
    )
    return fig



def load_models() -> None:
    """Load the latest finished run from MLflow."""
    with st.spinner("Loading models..."):
        run_id = st.session_state.loader.get_latest_run()        
        st.write(run_id)

        # keeping a fallback here becasue it can save time during local testing
        if not run_id:
            fallback_run = "f4b632f644f742ceab8397bccac14da8"
            run_id = fallback_run
            st.info(f"Using fallback run: {fallback_run[:8]}...")

        ok = run_id and st.session_state.loader.load_models_from_run(run_id)
        if ok:
            st.session_state.models_loaded = True
            st.session_state.run_id = run_id
            st.success("Models loaded.")
        else:
            st.session_state.models_loaded = False
            st.error("Could not load models.")


st.title("📈 Sales Forecast UI")
st.caption("Minimal Streamlit app for MLflow/MinIO-backed forecasting")

st.subheader("1) Load models")
col_a, col_b = st.columns([1, 1])
with col_a:
    if st.button("Load latest models", use_container_width=True):
        load_models()
with col_b:
    st.metric("Status", "Loaded" if st.session_state.models_loaded else "Not loaded")

if st.session_state.run_id:
    st.caption(f"Run ID: {st.session_state.run_id}")

st.divider()

st.subheader("2) Prepare input data")
input_mode = st.radio("Input method", ["Sample data", "Upload CSV", "Manual entry"], horizontal=True)

if input_mode == "Sample data":
    # c1= st.columns(1)
    # with c1:
    sample_days = st.number_input("History days", min_value=7, value=60)
    # with c2:
    avg_sales = 200 #st.number_input("Average sales", min_value=100, value=200)
    # with c3:
    volatility = 10 #st.slider("Volatility %", min_value=0, max_value=50, value=10)

    if st.button("Generate sample data"):
        st.session_state.input_df = make_sample_data(sample_days, avg_sales, volatility)
        st.session_state.result = None

elif input_mode == "Upload CSV":
    uploaded_file = st.file_uploader("Upload CSV", type=["csv"])
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        needed = {"date", "sales"}
        if not needed.issubset(df.columns):
            st.error("CSV must include at least: date, sales")
        else:
            if "store_id" not in df.columns:
                df["store_id"] = "store_001"  # tiny fallback so the rest of the code stays happy
            st.session_state.input_df = df
            st.session_state.result = None

else:
    st.caption("Enter 7 recent daily sales values.")
    store_id = st.text_input("Store ID", value="store_001")
    cols = st.columns(7)
    rows = []
    for i in range(7):
        day = datetime.now() - timedelta(days=6 - i)
        with cols[i]:
            value = st.number_input(day.strftime("%m/%d"), min_value=0, value=5000, key=f"manual_{i}")
        rows.append({"date": day, "store_id": store_id, "sales": value})

    if st.button("Use manual data"):
        st.session_state.input_df = pd.DataFrame(rows)
        st.session_state.result = None


if st.session_state.input_df is not None:
    st.write("Current input preview")
    st.dataframe(st.session_state.input_df.tail(10), use_container_width=True)

st.divider()

st.subheader("3) Run forecast")
left, right = st.columns(2)
with left:
    model_type = st.selectbox("Model", ["ensemble", "xgboost", "lightgbm"])
with right:
    forecast_days = st.number_input("Forecast days", min_value=1, max_value=90, value=30)

if st.button("Run prediction", type="primary", use_container_width=True):
    if not st.session_state.models_loaded:
        st.error("Load models first.")
    elif st.session_state.input_df is None:
        st.error("Prepare some input data first.")
    else:
        with st.spinner("Making forecast..."):
            result = st.session_state.predictor.predict(
                st.session_state.input_df,
                model_type=model_type,
                forecast_days=forecast_days,
            )
            st.session_state.result = result


if st.session_state.result:
    result = st.session_state.result

    if result["success"]:
        forecast_df = result["predictions"]
        summary = result["summary"]

        st.divider()
        st.subheader("4) Results")

        m1, m2, m3 = st.columns(3)
        m1.metric("Total forecast", f"${summary['total_predicted_sales']:,.0f}")
        m2.metric("Average / day", f"${summary['average_daily_sales']:,.0f}")
        m3.metric("Model used", model_type)
        st.write("Forecast preview")
        st.write(forecast_df.drop(columns=["lower_bound", "upper_bound"]).head())

        chart = build_chart(st.session_state.input_df, forecast_df)
        st.plotly_chart(chart, use_container_width=True)

        csv_bytes = forecast_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download forecast CSV",
            data=csv_bytes,
            file_name=f"forecast_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv",
        )
    else:
        st.error(f"Prediction failed: {result['error']}")
