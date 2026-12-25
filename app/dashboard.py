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


TEAL, AMBER, CORAL, WHITE = "#3DD6B0", "#F2B441", "#F26B5E", "#E8EEF6"


def status(soh):
    """Return a label and colour for a State of Health value."""
    if soh >= 90:
        return "Healthy", TEAL
    if soh >= 80:
        return "Ageing", AMBER
    return "End of life", CORAL


def battery(soh):
    """Draw a battery filled to the measured SOH, with the 80% limit marked."""
    label, colour = status(soh)
    fill = min(max(soh, 0), 100)
    st.html(f"""
    <div style="display:flex;align-items:center">
      <div style="position:relative;flex:1;height:56px;border:3px solid {WHITE};
                  border-radius:12px;padding:4px">
        <div style="width:{fill}%;height:100%;border-radius:8px;background:{colour}"></div>
        <div style="position:absolute;left:80%;top:0;bottom:0;
                    border-left:3px dashed {WHITE}"></div>
      </div>
      <div style="width:12px;height:24px;background:{WHITE};border-radius:0 6px 6px 0"></div>
    </div>
    <div style="display:flex;justify-content:space-between;flex-wrap:wrap;margin-top:8px">
      <span style="font-size:1.6rem;font-weight:700;color:{colour}">{soh:.1f}% {label}</span>
      <span style="align-self:center;opacity:.7">Dashed line: 80% end of life</span>
    </div>""")


def line(frame, columns, y_title, cycle, height=280):
    """Line chart with a marker at the selected cycle."""
    long = frame.melt(id_vars="cycle", value_vars=columns,
                      var_name="series", value_name="value")
    legend = alt.Legend(title=None, orient="top") if len(columns) > 1 else None
    colours = [WHITE, TEAL] if len(columns) > 1 else [TEAL]
    chart = alt.Chart(long).mark_line(strokeWidth=2.5).encode(
        x=alt.X("cycle:Q", title="Cycle"),
        y=alt.Y("value:Q", title=y_title, scale=alt.Scale(zero=False)),
        color=alt.Color("series:N", legend=legend,
                        scale=alt.Scale(domain=columns, range=colours)),
    )
    marker = alt.Chart(pd.DataFrame({"cycle": [cycle]})).mark_rule(
        color=AMBER, strokeDash=[5, 4]).encode(x="cycle:Q")
    st.altair_chart((chart + marker).properties(height=height), width="stretch")


data, metrics = load_data()
_, test_ids = split_cells()

st.html("<style>.block-container{padding:3.5rem 3rem 2rem}</style>")
st.title("EV Battery Intelligence")
st.caption("State of Health and Remaining Useful Life for LFP cells under "
           "laboratory fast charging. Not validated for vehicle use.")
monitor, compare, upload = st.tabs(["Battery monitor", "Model comparison", "Upload CSV"])

with monitor:
    panel, charts = st.columns([1, 2.4], gap="large")
    with panel:
        show_all = st.toggle("Include training cells")
        ids = sorted(data["cell_id"].unique() if show_all else test_ids)
        cell_id = st.selectbox("Battery", ids)
        cell = data[data["cell_id"] == cell_id].copy()
        first, last = int(cell["cycle"].min()), int(cell["cycle"].max())
        cycle = st.slider("Cycle", first, last, (first + last) // 2)
        if cell_id not in test_ids:
            st.warning("The models trained on this cell, so predictions look better than reality.")

        cell["soh_pred"] = predict(cell, "soh")
        cell["rul_pred"] = predict(cell, "rul")
        now = cell[cell["cycle"] <= cycle].iloc[-1]

        st.space("small")
        battery(now["soh"])
        st.space("small")
        st.metric("Predicted SOH", f"{now['soh_pred']:.1f}%")
        a, b = st.columns(2)
        a.metric("Predicted RUL", f"{now['rul_pred']:.0f} cycles")
        b.metric("Actual RUL", f"{now['rul']:.0f} cycles")

    with charts:
        health, life, signs = st.tabs(["Health", "Remaining life", "Degradation signals"])
        with health:
            line(cell.rename(columns={"soh": "Measured", "soh_pred": "Predicted"}),
                 ["Measured", "Predicted"], "SOH (%)", cycle, height=500)
        with life:
            line(cell.rename(columns={"rul": "Actual", "rul_pred": "Predicted"}),
                 ["Actual", "Predicted"], "Cycles", cycle, height=500)
        with signs:
            signals = {"ir": "Internal resistance (ohm)", "t_max": "Max temperature (°C)",
                       "charge_time": "Charge time (min)"}
            for column, title in signals.items():
                line(cell, [column], title, cycle, height=170)

with compare:
    st.write("Scores on unseen cells. Models were chosen by cross-validation.")
    for target, unit in [("SOH", "percentage points"), ("RUL", "cycles")]:
        table = metrics[metrics["task"] == target].drop(columns="task")
        st.subheader(f"{target} (errors in {unit})")
        st.dataframe(table.round(3), hide_index=True)
        st.altair_chart(alt.Chart(table).mark_bar().encode(
            x=alt.X("model:N", sort=None, title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("test_mae:Q", title="Test MAE")).mark_bar(
            color=TEAL, cornerRadiusEnd=6), width="stretch")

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