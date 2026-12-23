import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

import altair as alt
import joblib
import pandas as pd
import streamlit as st

from src.config import MODELS_DIR, PROCESSED_DIR, ROOT
from src.split import split_cells

st.set_page_config(page_title="EV Battery Intelligence", page_icon="🔋", layout="wide")


@st.cache_data
def load_data():
    data = pd.read_csv(PROCESSED_DIR / "features.csv")
    metrics = pd.read_csv(ROOT / "reports" / "metrics.csv")
    return data, metrics


@st.cache_resource
def load_model(target):
    return joblib.load(MODELS_DIR / f"{target}_model.joblib")


def predict(rows, target):
    bundle = load_model(target)
    values = bundle["model"].predict(rows[bundle["features"]])
    return values.clip(min=0)


def status(soh):
    if soh >= 90:
        return "🟢 Healthy"
    if soh >= 80:
        return "🟡 Ageing"
    return "🔴 End of life"


def line(frame, columns, y_title):
    """Draw a fixed line chart whose axes fit the data."""
    long = frame.melt(id_vars="cycle", value_vars=columns,
                      var_name="series", value_name="value")
    legend = alt.Legend(title=None, orient="top") if len(columns) > 1 else None
    chart = alt.Chart(long).mark_line().encode(
        x=alt.X("cycle:Q", title="Cycle"),
        y=alt.Y("value:Q", title=y_title, scale=alt.Scale(zero=False)),
        color=alt.Color("series:N", legend=legend,
                        scale=alt.Scale(range=["#5DADE2", "#2ECC71"])),
    )
    st.altair_chart(chart)


data, metrics = load_data()
_, test_ids = split_cells()

st.title("🔋 EV Battery Intelligence")
st.caption("LFP cells under laboratory fast charging. Not validated for vehicle use.")
monitor, compare, upload = st.tabs(["Battery monitor", "Model comparison", "Upload CSV"])

with monitor:
    show_all = st.toggle("Include training cells")
    ids = sorted(data["cell_id"].unique() if show_all else test_ids)
    cell_id = st.selectbox("Battery", ids)
    if cell_id not in test_ids:
        st.warning("The models trained on this cell, so predictions look better than reality.")

    cell = data[data["cell_id"] == cell_id].copy()
    cell["soh_pred"] = predict(cell, "soh")
    cell["rul_pred"] = predict(cell, "rul")

    first, last = int(cell["cycle"].min()), int(cell["cycle"].max())
    cycle = st.slider("Cycle", first, last, (first + last) // 2)
    now = cell[cell["cycle"] <= cycle].iloc[-1]

    a, b, c, d = st.columns(4)
    a.metric("Measured SOH", f"{now['soh']:.1f}%")
    b.metric("Predicted SOH", f"{now['soh_pred']:.1f}%")
    c.metric("Predicted RUL", f"{now['rul_pred']:.0f} cycles",
             help=f"Actual: {now['rul']:.0f} cycles")
    d.metric("Status", status(now["soh"]))

    st.subheader("State of Health")
    line(cell.rename(columns={"soh": "Measured", "soh_pred": "Predicted"}),
         ["Measured", "Predicted"], "SOH (%)")
    st.subheader("Remaining Useful Life")
    line(cell.rename(columns={"rul": "Actual", "rul_pred": "Predicted"}),
         ["Actual", "Predicted"], "Cycles")
    st.subheader("Degradation signals")
    signals = {"ir": "Internal resistance (ohm)", "t_max": "Max temperature (°C)",
               "charge_time": "Charge time (min)"}
    for (column, title), col in zip(signals.items(), st.columns(3)):
        with col:
            line(cell, [column], title)

with compare:
    st.write("Scores on unseen cells. Models were chosen by cross-validation.")
    for target, unit in [("SOH", "percentage points"), ("RUL", "cycles")]:
        table = metrics[metrics["task"] == target].drop(columns="task")
        st.subheader(f"{target} (errors in {unit})")
        st.dataframe(table.round(3), hide_index=True)
        st.altair_chart(alt.Chart(table).mark_bar().encode(
            x=alt.X("model:N", sort=None, title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("test_mae:Q", title="Test MAE")))

with upload:
    st.write("Upload a CSV of engineered features, using the template's columns.")
    template = data[data["cell_id"] == sorted(test_ids)[0]].drop(columns=["soh", "rul"])
    st.download_button("Download example CSV", template.to_csv(index=False),
                       "example_battery.csv", "text/csv")
    file = st.file_uploader("CSV file", type="csv")
    if file:
        try:
            new = pd.read_csv(file)
            new["predicted_soh"] = predict(new, "soh")
            new["predicted_rul"] = predict(new, "rul")
        except (KeyError, ValueError) as error:
            st.error(f"Could not use this file: {error}")
        else:
            result = new[["cycle", "predicted_soh", "predicted_rul"]]
            st.dataframe(result, hide_index=True)
            st.download_button("Download predictions", result.to_csv(index=False),
                               "predictions.csv", "text/csv")