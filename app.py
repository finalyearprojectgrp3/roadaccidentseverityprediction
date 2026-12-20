"""
Road Accident Severity Prediction Dashboard
-------------------------------------------
Streamlit app that wraps the trained XGBoost model + preprocessing pipeline.

Run locally:   streamlit run app.py
"""
import streamlit as st
import datetime as dt
import io
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import xgboost as xgb

warnings.filterwarnings("ignore")

# ──────────────────────────────────────────────────────────────────────────────
# Page config & styling
# ──────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Road Accident Severity Predictor",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE = Path(__file__).parent

SEVERITY_COLORS = {
    "Fatal injury": "#D62839",
    "Serious Injury": "#F29E02",
    "Slight Injury": "#2BA84A",
}
SEVERITY_ICONS = {"Fatal injury": "🔴", "Serious Injury": "🟠", "Slight Injury": "🟢"}

st.markdown(
    """
    <style>
      .block-container {padding-top: 1.5rem; padding-bottom: 3rem; max-width: 1280px;}
      .hero {
        background: linear-gradient(120deg, #0b1f3a 0%, #17406e 55%, #1f6fb2 100%);
        border-radius: 18px; padding: 28px 34px; margin-bottom: 18px; color: #fff;
        box-shadow: 0 8px 24px rgba(11,31,58,.25);
      }
      .hero h1 {margin: 0 0 6px 0; font-size: 2.0rem; color: #fff; padding: 0;}
      .hero p  {margin: 0; font-size: 1.0rem; opacity: .88; color: #fff;}
      .hero .chip {
        display: inline-block; background: rgba(255,255,255,.15); border-radius: 999px;
        padding: 3px 12px; font-size: .78rem; margin: 12px 8px 0 0; color: #fff;
      }
      .card {
        border: 1px solid rgba(128,128,128,.28); border-radius: 14px; padding: 16px 18px;
        background: rgba(128,128,128,.06); height: 100%;
      }
      .card .label {font-size: .78rem; text-transform: uppercase; letter-spacing: .06em; opacity: .7;}
      .card .value {font-size: 1.9rem; font-weight: 700; line-height: 1.2;}
      .card .sub   {font-size: .8rem; opacity: .65;}
      .result-badge {
        border-radius: 16px; padding: 22px 24px; color: #fff; margin-bottom: 14px;
        box-shadow: 0 6px 18px rgba(0,0,0,.18);
      }
      .result-badge .small {font-size: .8rem; text-transform: uppercase; letter-spacing: .08em; opacity: .9;}
      .result-badge .big   {font-size: 2.2rem; font-weight: 800; line-height: 1.15;}
      .result-badge .conf  {font-size: .95rem; opacity: .95; margin-top: 4px;}
      .prob-card {
        border-radius: 12px; padding: 12px 14px; text-align: center;
        border: 1px solid rgba(128,128,128,.28); background: rgba(128,128,128,.06);
      }
      .prob-card .pname {font-size: .78rem; opacity: .75;}
      .prob-card .pval  {font-size: 1.5rem; font-weight: 700;}
      .placeholder {
        border: 2px dashed rgba(128,128,128,.4); border-radius: 16px; padding: 48px 24px;
        text-align: center; opacity: .75;
      }
      div[data-testid="stTabs"] button[role="tab"] {font-size: 1rem; font-weight: 600;}
      .stButton > button, .stFormSubmitButton > button {border-radius: 10px; font-weight: 600;}
    </style>
    """,
    unsafe_allow_html=True,
)


# ──────────────────────────────────────────────────────────────────────────────
# Load artifacts
# ──────────────────────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading model…")
def load_artifacts():
    model = xgb.XGBClassifier()
    model.load_model(BASE / "xgb_model.json") 
    pre = joblib.load(BASE / "preprocessor.pkl")
    le = joblib.load(BASE / "label_encoder.pkl")
    cols = joblib.load(BASE / "input_columns.pkl")

    # Categories learnt by the OneHotEncoder, per column
    num_cols = list(pre.transformers_[0][2])
    cat_cols = list(pre.transformers_[1][2])
    ohe = pre.named_transformers_["cat"].named_steps["encoder"]
    categories = {c: [str(x) for x in cats] for c, cats in zip(cat_cols, ohe.categories_)}

    # Map each encoded column back to its original input column
    owners = list(num_cols)
    for c, cats in zip(cat_cols, ohe.categories_):
        owners += [c] * len(cats)
    return model, pre, le, list(cols), categories, np.array(owners)


model, preprocessor, label_encoder, INPUT_COLS, CATEGORIES, FEATURE_OWNER = load_artifacts()
# Verify model and preprocessing compatibility
expected_features = model.get_booster().num_features()
actual_features = len(preprocessor.get_feature_names_out())

if expected_features != actual_features:
    st.error(
        f"Feature mismatch: Model expects {expected_features}, "
        f"but preprocessor generates {actual_features}."
    )
    st.stop()

if len(INPUT_COLS) != 22:
    st.error(f"Expected 22 input columns, found {len(INPUT_COLS)}.")
    st.stop()
CLASSES = list(label_encoder.classes_)

PRETTY = {
    "Time": "Time of accident",
    "Day_of_week": "Day of week",
    "Age_band_of_driver": "Driver age band",
    "Sex_of_driver": "Driver sex",
    "Educational_level": "Driver education",
    "Vehicle_driver_relation": "Driver–vehicle relation",
    "Driving_experience": "Driving experience",
    "Type_of_vehicle": "Vehicle type",
    "Owner_of_vehicle": "Vehicle owner",
    "Service_year_of_vehicle": "Vehicle service years",
    "Defect_of_vehicle": "Vehicle defect",
    "Area_accident_occured": "Accident area",
    "Lanes_or_Medians": "Lanes / medians",
    "Road_allignment": "Road alignment",
    "Types_of_Junction": "Junction type",
    "Road_surface_type": "Road surface type",
    "Road_surface_conditions": "Road surface condition",
    "Light_conditions": "Light conditions",
    "Weather_conditions": "Weather",
    "Type_of_collision": "Collision type",
    "Number_of_vehicles_involved": "Vehicles involved",
    "Vehicle_movement": "Vehicle movement",
}


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────
def sorted_options(col):
    """Real values first (alphabetical); Missing / Unknown / Other last."""
    tail = {"missing", "unknown", "other", "na"}
    opts = CATEGORIES[col]
    return sorted(opts, key=lambda x: (x.strip().lower() in tail, x.lower()))


def display_label(value):
    v = str(value).replace("?", "–")
    if v in {"5", "7"}:
        return f"Defect code {v}"
    return v


def to_time_str(t: dt.time) -> str:
    """datetime.time → the model's category format, e.g. 9:05 → '9.05.00'."""
    return f"{t.hour}.{t.minute:02d}.00"


def normalise_time_str(s) -> str:
    """Accept '17:02:00', '17.02.00', '07:02' … → '17.02.00' (no leading zero on hour)."""
    s = str(s).strip().replace(":", ".")
    parts = s.split(".")
    try:
        h = int(parts[0])
        m = int(parts[1]) if len(parts) > 1 else 0
        sec = int(parts[2]) if len(parts) > 2 else 0
        return f"{h}.{m:02d}.{sec:02d}"
    except (ValueError, IndexError):
        return s


def _minutes(tstr):
    h, m, *_ = tstr.split(".")
    return int(h) * 60 + int(m)


KNOWN_TIMES = CATEGORIES["Time"]
KNOWN_MINUTES = np.array([_minutes(t) for t in KNOWN_TIMES])


def snap_time(tstr: str):
    """Return (time_str_used, was_snapped, minutes_off). Snaps to nearest time seen in training."""
    if tstr in KNOWN_TIMES:
        return tstr, False, 0
    mins = _minutes(tstr)
    diff = np.abs(KNOWN_MINUTES - mins)
    diff = np.minimum(diff, 1440 - diff)  # wrap around midnight
    i = int(diff.argmin())
    return KNOWN_TIMES[i], True, int(diff[i])


def predict_frame(df: pd.DataFrame):
    """Run the preprocessor + XGBoost model. Returns (proba[n,3], X_encoded)."""
    X = preprocessor.transform(df[INPUT_COLS])
    return model.predict_proba(X), X


def explain(X_row):
    """Per-input-feature contribution to each class (XGBoost pred_contribs, log-odds space)."""
    contribs = model.get_booster().predict(xgb.DMatrix(X_row), pred_contribs=True)[0]  # (classes, feats+1)
    out = {}
    for k, cls in enumerate(CLASSES):
        s = pd.Series(contribs[k, :-1]).groupby(FEATURE_OWNER).sum()
        out[cls] = s
    return out


@st.cache_data
def global_importance():
    imp = pd.Series(model.feature_importances_).groupby(FEATURE_OWNER).sum()
    imp = (imp / imp.sum() * 100).sort_values(ascending=True)
    imp.index = [PRETTY.get(i, i) for i in imp.index]
    return imp


# ──────────────────────────────────────────────────────────────────────────────
# Defaults & presets
# ──────────────────────────────────────────────────────────────────────────────
DEFAULTS = {
    "Time": dt.time(14, 30),
    "Day_of_week": "Friday",
    "Age_band_of_driver": "18-30",
    "Sex_of_driver": "Male",
    "Educational_level": "Junior high school",
    "Vehicle_driver_relation": "Owner",
    "Driving_experience": "5-10yr",
    "Type_of_vehicle": "Automobile",
    "Owner_of_vehicle": "Owner",
    "Service_year_of_vehicle": "2-5yrs",
    "Defect_of_vehicle": "No defect",
    "Area_accident_occured": "Residential areas",
    "Lanes_or_Medians": "Two-way (divided with broken lines road marking)",
    "Road_allignment": "Tangent road with flat terrain",
    "Types_of_Junction": "No junction",
    "Road_surface_type": "Asphalt roads",
    "Road_surface_conditions": "Dry",
    "Light_conditions": "Daylight",
    "Weather_conditions": "Normal",
    "Type_of_collision": "Vehicle with vehicle collision",
    "Number_of_vehicles_involved": 2,
    "Vehicle_movement": "Going straight",
}

PRESETS = {
    "☀️ Routine daytime collision": {},
    "🌙 Night-time motorcycle vs pedestrian": {
        "Time": dt.time(21, 15),
        "Age_band_of_driver": "18-30",
        "Driving_experience": "Below 1yr",
        "Type_of_vehicle": "Motorcycle",
        "Light_conditions": "Darkness - lights lit",
        "Type_of_collision": "Collision with pedestrians",
        "Number_of_vehicles_involved": 1,
    },
    "🌫️ Rural rollover in fog": {
        "Time": dt.time(6, 30),
        "Age_band_of_driver": "Over 51",
        "Driving_experience": "Above 10yr",
        "Type_of_vehicle": "Long lorry",
        "Area_accident_occured": "Outside rural areas",
        "Road_allignment": "Steep grade downward with mountainous terrain",
        "Weather_conditions": "Fog or mist",
        "Light_conditions": "Darkness - no lighting",
        "Type_of_collision": "Rollover",
        "Vehicle_movement": "Overtaking",
        "Number_of_vehicles_involved": 1,
    },
}


def init_state():
    for col, val in DEFAULTS.items():
        st.session_state.setdefault(f"in_{col}", val)


def apply_preset(name):
    values = {**DEFAULTS, **PRESETS[name]}
    for col, val in values.items():
        st.session_state[f"in_{col}"] = val
    st.session_state.pop("result", None)


init_state()


# ──────────────────────────────────────────────────────────────────────────────
# Sidebar
# ──────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 🚦 Severity Predictor")
    st.caption("XGBoost · 22 input features · 3 severity classes")

    st.markdown("#### Quick scenarios")
    for name in PRESETS:
        st.button(name, on_click=apply_preset, args=(name,), width="stretch")

    st.divider()
    st.markdown("#### Settings")
    snap = st.toggle(
        "Snap time to nearest known value",
        value=True,
        help=(
            "The model one-hot encodes the exact time string (1,044 values seen in training). "
            "A time never seen in training would be ignored, so by default it's snapped to the closest "
            "time the model knows."
        ),
    )

    st.divider()
    st.markdown("#### Model performance")
    st.caption("Held-out test set (2,464 records)")
    c1, c2 = st.columns(2)
    c1.metric("Accuracy", "73.0%")
    c2.metric("Bal. acc.", "57.7%")
    c1.metric("Macro F1", "0.51")
    c2.metric("Fatal recall", "0.52")

    st.divider()
    st.warning(
        "**Not for safety-critical use.** The model classifies severity from *recorded* accident "
        "details — it does not predict whether an accident will happen.",
        icon="⚠️",
    )

# ──────────────────────────────────────────────────────────────────────────────
# Hero
# ──────────────────────────────────────────────────────────────────────────────
st.markdown(
    """
    <div class="hero">
      <h1>🚦 Road Accident Severity Prediction</h1>
      <p>Enter the details of an accident and the model estimates whether it is a
         <b>Slight</b>, <b>Serious</b> or <b>Fatal</b> injury accident.</p>
      <span class="chip">XGBoost classifier</span>
      <span class="chip">12,316 historical records</span>
      <span class="chip">Class-weighted training</span>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_predict, tab_batch, tab_insights, tab_about = st.tabs(
    ["🎯 Predict", "📂 Batch Prediction", "📊 Model Insights", "ℹ️ About"]
)

# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 – Single prediction
# ══════════════════════════════════════════════════════════════════════════════
with tab_predict:
    left, right = st.columns([3, 2], gap="large")

    with left:
        with st.form("predict_form"):
            t_driver, t_vehicle, t_road, t_env = st.tabs(
                ["👤 Driver", "🚗 Vehicle", "🛣️ Road", "🌦️ Circumstances"]
            )

            def select(col, container):
                return container.selectbox(
                    PRETTY[col],
                    sorted_options(col),
                    key=f"in_{col}",
                    format_func=display_label,
                )

            with t_driver:
                a, b = st.columns(2)
                select("Age_band_of_driver", a)
                select("Sex_of_driver", b)
                select("Educational_level", a)
                select("Driving_experience", b)
                select("Vehicle_driver_relation", a)

            with t_vehicle:
                a, b = st.columns(2)
                select("Type_of_vehicle", a)
                select("Owner_of_vehicle", b)
                select("Service_year_of_vehicle", a)
                select("Defect_of_vehicle", b)
                select("Vehicle_movement", a)
                b.number_input(
                    PRETTY["Number_of_vehicles_involved"],
                    min_value=1, max_value=10, step=1,
                    key="in_Number_of_vehicles_involved",
                )

            with t_road:
                a, b = st.columns(2)
                select("Area_accident_occured", a)
                select("Lanes_or_Medians", b)
                select("Road_allignment", a)
                select("Types_of_Junction", b)
                select("Road_surface_type", a)
                select("Road_surface_conditions", b)

            with t_env:
                a, b = st.columns(2)
                a.time_input(PRETTY["Time"], key="in_Time", step=60)
                select("Day_of_week", b)
                select("Light_conditions", a)
                select("Weather_conditions", b)
                select("Type_of_collision", a)

            submitted = st.form_submit_button(
                "🔮 Predict severity", type="primary", width="stretch"
            )

    if submitted:
        row = {c: st.session_state[f"in_{c}"] for c in INPUT_COLS}
        t_str = to_time_str(row["Time"])
        t_used, snapped, off = snap_time(t_str) if snap else (t_str, False, 0)
        row["Time"] = t_used
        frame = pd.DataFrame([row])[INPUT_COLS]
        proba, X = predict_frame(frame)
        st.session_state["result"] = {
            "proba": proba[0],
            "contribs": explain(X),
            "frame": frame,
            "time_entered": t_str,
            "time_used": t_used,
            "snapped": snapped,
            "off": off,
            "time_known": t_used in KNOWN_TIMES,
        }

    with right:
        res = st.session_state.get("result")
        if res is None:
            st.markdown(
                """
                <div class="placeholder">
                  <div style="font-size:2.6rem">🎯</div>
                  <h4>Your prediction will appear here</h4>
                  <p>Fill in the accident details, or pick a <b>quick scenario</b> from the sidebar,
                     then press <b>Predict severity</b>.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            proba = res["proba"]
            top = int(np.argmax(proba))
            top_cls = CLASSES[top]
            color = SEVERITY_COLORS[top_cls]

            st.markdown(
                f"""
                <div class="result-badge" style="background:linear-gradient(135deg,{color},{color}cc)">
                  <div class="small">Predicted severity</div>
                  <div class="big">{SEVERITY_ICONS[top_cls]} {top_cls}</div>
                  <div class="conf">Model score: {proba[top]*100:.1f}%</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            cols = st.columns(3)
            for i, cls in enumerate(CLASSES):
                cols[i].markdown(
                    f"""<div class="prob-card" style="border-top:4px solid {SEVERITY_COLORS[cls]}">
                          <div class="pname">{cls}</div>
                          <div class="pval">{proba[i]*100:.1f}%</div>
                        </div>""",
                    unsafe_allow_html=True,
                )

            fig = go.Figure(
                go.Bar(
                    x=proba * 100,
                    y=CLASSES,
                    orientation="h",
                    marker_color=[SEVERITY_COLORS[c] for c in CLASSES],
                    text=[f"{p*100:.1f}%" for p in proba],
                    textposition="outside",
                )
            )
            fig.update_layout(
                height=190, margin=dict(l=0, r=30, t=10, b=0),
                xaxis=dict(range=[0, 115], title=None, showgrid=False, visible=False),
                yaxis=dict(autorange="reversed", title=None),
                showlegend=False,
            )
            st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

            if res["snapped"]:
                st.info(
                    f"⏱️ Time {res['time_entered'].replace('.', ':')} was not seen in training; "
                    f"used nearest known time **{res['time_used'].replace('.', ':')}** "
                    f"({res['off']} min away)."
                )
            elif not res["time_known"]:
                st.warning(
                    f"⏱️ Time {res['time_entered'].replace('.', ':')} was not seen in training, "
                    "so the model ignores the time input for this prediction."
                )

            st.caption(
                "Probabilities come from a class-weighted model, so minority classes "
                "(Fatal / Serious) are boosted — read them as relative risk signals, not "
                "calibrated real-world likelihoods."
            )

    # ── Explanation (full width, below) ─────────────────────────────────────
    res = st.session_state.get("result")
    if res is not None:
        st.divider()
        top_cls = CLASSES[int(np.argmax(res["proba"]))]
        st.subheader(f"🔍 Why “{top_cls}”?")
        st.caption(
            "Contribution of each input to the predicted class (XGBoost log-odds). "
            "Positive pushes toward this class, negative pushes away. Associations, not causes."
        )
        contrib = res["contribs"][top_cls].copy()
        contrib.index = [PRETTY.get(i, i) for i in contrib.index]
        contrib = contrib[contrib.abs() > 1e-6]
        contrib = contrib.reindex(contrib.abs().sort_values(ascending=False).index).head(10)
        contrib = contrib.sort_values()
        fig = go.Figure(
            go.Bar(
                x=contrib.values,
                y=contrib.index,
                orientation="h",
                marker_color=["#2E86DE" if v < 0 else SEVERITY_COLORS[top_cls] for v in contrib.values],
                text=[f"{v:+.2f}" for v in contrib.values],
                textposition="outside",
            )
        )
        fig.update_layout(
            height=380, margin=dict(l=0, r=30, t=10, b=0),
            xaxis_title=f"Influence toward “{top_cls}”", yaxis_title=None, showlegend=False,
        )
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

        with st.expander("📋 Inputs sent to the model"):
            show = res["frame"].T.rename(columns={0: "Value"})
            show.index = [PRETTY.get(i, i) for i in show.index]
            st.dataframe(show.astype(str), width="stretch")
            out = res["frame"].copy()
            for cls, p in zip(CLASSES, res["proba"]):
                out[f"P({cls})"] = round(float(p), 4)
            out["Predicted_severity"] = top_cls
            st.download_button(
                "⬇️ Download this prediction (CSV)",
                out.to_csv(index=False).encode(),
                file_name="prediction.csv",
                mime="text/csv",
            )

# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 – Batch prediction
# ══════════════════════════════════════════════════════════════════════════════
with tab_batch:
    st.subheader("Predict many accidents at once")
    st.write(
        "Upload a CSV containing the 22 input columns (same names as in *Road.csv*). "
        "Extra columns such as `Accident_severity` are ignored."
    )

    template = pd.DataFrame([{**{c: DEFAULTS[c] for c in INPUT_COLS}, "Time": "14.30.00"}])
    st.download_button(
        "⬇️ Download CSV template",
        template.to_csv(index=False).encode(),
        file_name="template.csv",
        mime="text/csv",
    )

    up = st.file_uploader("Upload CSV", type=["csv"])
    if up is not None:
        try:
            raw = pd.read_csv(up)
            raw.columns = raw.columns.str.strip()
            missing_cols = [c for c in INPUT_COLS if c not in raw.columns]
            if missing_cols:
                st.error(f"Missing required columns: {', '.join(missing_cols)}")
            else:
                df = raw[INPUT_COLS].copy()
                for c in INPUT_COLS:
                    if c != "Number_of_vehicles_involved":
                        df[c] = df[c].astype("string").str.strip().fillna("Missing").astype(str)
                df["Time"] = df["Time"].map(normalise_time_str)
                if snap:
                    df["Time"] = df["Time"].map(lambda t: snap_time(t)[0])
                df["Number_of_vehicles_involved"] = pd.to_numeric(
                    df["Number_of_vehicles_involved"], errors="coerce"
                )

                proba, _ = predict_frame(df)
                result = raw.copy()
                result["Predicted_severity"] = [CLASSES[i] for i in proba.argmax(axis=1)]
                for i, cls in enumerate(CLASSES):
                    result[f"P({cls})"] = proba[:, i].round(4)

                counts = result["Predicted_severity"].value_counts().reindex(CLASSES).fillna(0).astype(int)
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Records", f"{len(result):,}")
                for m, cls in zip((m2, m3, m4), CLASSES):
                    m.metric(f"{SEVERITY_ICONS[cls]} {cls}", f"{counts[cls]:,}")

                fig = px.pie(
                    names=counts.index, values=counts.values, hole=0.55,
                    color=counts.index, color_discrete_map=SEVERITY_COLORS,
                )
                fig.update_layout(height=300, margin=dict(l=0, r=0, t=10, b=0))
                st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

                st.dataframe(result, width="stretch", height=360)
                st.download_button(
                    "⬇️ Download predictions (CSV)",
                    result.to_csv(index=False).encode(),
                    file_name="predictions.csv",
                    mime="text/csv",
                    type="primary",
                )
        except Exception as e:  # noqa: BLE001
            st.error(f"Could not process the file: {e}")

# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 – Model insights
# ══════════════════════════════════════════════════════════════════════════════
with tab_insights:
    st.subheader("How well does the model work?")
    k = st.columns(4)
    cards = [
        ("Accuracy", "73.01%", "Overall correct predictions"),
        ("Balanced accuracy", "57.65%", "Average recall across 3 classes"),
        ("Macro F1", "0.51", "Best of all models tried"),
        ("Fatal recall", "0.52", "16 of 31 fatal cases found"),
    ]
    for col, (lab, val, sub) in zip(k, cards):
        col.markdown(
            f'<div class="card"><div class="label">{lab}</div>'
            f'<div class="value">{val}</div><div class="sub">{sub}</div></div>',
            unsafe_allow_html=True,
        )
    st.write("")

    c1, c2 = st.columns(2, gap="large")

    with c1:
        st.markdown("##### Model comparison")
        comp = pd.DataFrame(
            {
                "Model": ["Random Forest", "Regularized RF", "RF + SMOTENC", "XGBoost", "Logistic Reg. v1", "Logistic Reg. v2"],
                "Balanced accuracy": [33.33, 41.81, 33.33, 57.65, 55.82, 51.89],
                "Macro F1 (×100)": [31, 41, 31, 51, 35, 42],
            }
        ).melt("Model", var_name="Metric", value_name="Score")
        fig = px.bar(
            comp, x="Model", y="Score", color="Metric", barmode="group",
            color_discrete_sequence=["#1f6fb2", "#F29E02"],
        )
        fig.update_layout(height=360, margin=dict(l=0, r=0, t=10, b=0), legend=dict(orientation="h", y=1.12, x=0))
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
        st.caption(
            "Plain accuracy is misleading here: the original Random Forest scores 84.6% by predicting "
            "*Slight Injury* for everything."
        )

    with c2:
        st.markdown("##### XGBoost per-class performance")
        pc = pd.DataFrame(
            {
                "Class": ["Fatal injury", "Serious Injury", "Slight Injury"] * 3,
                "Metric": ["Precision"] * 3 + ["Recall"] * 3 + ["F1-score"] * 3,
                "Value": [0.29, 0.26, 0.89, 0.52, 0.43, 0.78, 0.37, 0.32, 0.83],
            }
        )
        fig = px.bar(
            pc, x="Class", y="Value", color="Metric", barmode="group",
            color_discrete_sequence=["#17406e", "#1f6fb2", "#8ec5f0"],
        )
        fig.update_layout(height=360, margin=dict(l=0, r=0, t=10, b=0), legend=dict(orientation="h", y=1.12, x=0), yaxis_range=[0, 1])
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
        st.caption("Test set: 31 fatal, 349 serious, ~2,084 slight cases. Fatal-class figures are based on very few samples.")

    c3, c4 = st.columns([3, 2], gap="large")

    with c3:
        st.markdown("##### Which inputs does the model rely on most?")
        imp = global_importance()
        fig = go.Figure(
            go.Bar(
                x=imp.values, y=imp.index, orientation="h",
                marker=dict(color=imp.values, colorscale="Blues"),
                text=[f"{v:.1f}%" for v in imp.values], textposition="outside",
            )
        )
        fig.update_layout(
            height=560, margin=dict(l=0, r=30, t=10, b=0),
            xaxis_title="Share of total model importance (%)", yaxis_title=None,
        )
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
        st.caption(
            "One-hot encoded columns are summed back into their original input. "
            "Importance shows what the model uses, not what causes severity."
        )

    with c4:
        st.markdown("##### Class balance in the dataset")
        dist = pd.DataFrame(
            {"Severity": ["Slight Injury", "Serious Injury", "Fatal injury"], "Records": [10415, 1743, 158]}
        )
        fig = px.pie(
            dist, names="Severity", values="Records", hole=0.55,
            color="Severity", color_discrete_map=SEVERITY_COLORS,
        )
        fig.update_layout(height=330, margin=dict(l=0, r=0, t=10, b=0), legend=dict(orientation="h", y=-0.05))
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
        st.caption("Fatal injuries are only 1.28% of records, which makes them hard to learn.")

# ══════════════════════════════════════════════════════════════════════════════
# TAB 4 – About
# ══════════════════════════════════════════════════════════════════════════════
with tab_about:
    a, b = st.columns(2, gap="large")
    with a:
        st.markdown(
            """
            ### About the project
            This app classifies a road accident into one of three severity levels using
            historical accident records (*Road.csv*, 12,316 rows).

            | Item | Detail |
            |---|---|
            | Target | `Accident_severity` (Fatal / Serious / Slight) |
            | Inputs | 22 features (driver, vehicle, road, environment, circumstances) |
            | Preprocessing | Median-impute + scale (numeric), most-frequent impute + one-hot (categorical) → 1,204 features |
            | Model | XGBoost, 300 trees, depth 5, learning rate 0.05, class-weighted |
            | Split | 80 / 20 stratified, random state 42 |

            ### Pipeline
            `Inputs → ColumnTransformer → XGBoost → class probabilities → label decoder`
            """
        )
    with b:
        st.markdown(
            """
            ### Limitations
            - **Post-accident information.** Features like collision type and vehicle movement are only
              known *after* an accident, so this is a severity **classifier**, not an accident **predictor**.
            - **Few fatal cases.** Only 31 fatal cases in the test set, so fatal-class metrics are uncertain.
            - **Modest performance.** The model misses many serious and fatal cases and over-flags others.
            - **Exact-time encoding.** Time is one-hot encoded as an exact value, which is noisy; the app can
              snap to the nearest known time (sidebar setting).
            - **Single dataset.** Generalisation to other regions or reporting systems is untested.
            - **Associations ≠ causes.** Importance and contribution charts describe model behaviour only.

            ### Future improvements
            Collect more fatal cases · cross-validation · threshold tuning and probability calibration ·
            better time features · testing on external datasets.
            """
        )
    st.caption("Built with Streamlit, scikit-learn, XGBoost and Plotly.")