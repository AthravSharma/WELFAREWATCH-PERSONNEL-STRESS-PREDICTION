"""WelfareWatch - Personnel Stress Prediction dashboard.

Run with:  streamlit run app.py
"""
import inspect
import time

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from PIL import Image

from src.config import (ASSETS_DIR, CATEGORY_ORDER, FEATURE_DESCRIPTIONS, FEATURES,
                        MODEL_DESCRIPTIONS, NUMERIC_FEATURES, STRESS_LABELS, TARGET)
from src.data_preprocessing import load_dataset
from src.prediction import (RESULT_TEXT, SUGGESTIONS, explain_inputs, history_record,
                            load_metrics, load_trained_models, models_ready,
                            predict_stress, validate_inputs)

LOGO = ASSETS_DIR / "logo.png"
st.set_page_config(page_title="WelfareWatch", page_icon=Image.open(LOGO), layout="wide",
                   initial_sidebar_state="expanded")

NAVY, TEAL = "#0B1F3A", "#14B8A6"
COLORS = {"Low": "#2E9E6B", "Medium": "#F29F05", "High": "#D64545"}
TINTS = {"Low": "#EAF6F0", "Medium": "#FEF4E0", "High": "#FBEAEA"}

PAGES = [
    ("Home Dashboard", ":material/space_dashboard:"),
    ("Stress Prediction", ":material/psychology:"),
    ("Employee Analytics", ":material/monitoring:"),
    ("Dataset Explorer", ":material/table_chart:"),
    ("Model Performance", ":material/model_training:"),
    ("About WelfareWatch", ":material/info:"),
]
ICONS = {  # simple line icons (inner SVG markup)
    "database": '<ellipse cx="12" cy="5" rx="9" ry="3"/><path d="M21 12c0 1.66-4 3-9 3s-9-1.34-9-3"/><path d="M3 5v14c0 1.66 4 3 9 3s9-1.34 9-3V5"/>',
    "cpu": '<rect x="4" y="4" width="16" height="16" rx="2"/><rect x="9" y="9" width="6" height="6"/><path d="M9 1v3M15 1v3M9 20v3M15 20v3M20 9h3M20 14h3M1 9h3M1 14h3"/>',
    "award": '<circle cx="12" cy="8" r="7"/><polyline points="8.21 13.89 7 23 12 20 17 23 15.79 13.88"/>',
    "target": '<circle cx="12" cy="12" r="10"/><circle cx="12" cy="12" r="6"/><circle cx="12" cy="12" r="2"/>',
}
FORM_DEFAULTS = {"in_age": 30, "in_hours": 8.0, "in_sleep": 7.0, "in_workload": 5,
                 "in_pressure": 5, "in_satisfaction": 6, "in_activity": "Moderate",
                 "in_wlb": "Average"}

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');
:root{--navy:#0B1F3A;--teal:#14B8A6;--teal-dark:#0E8A7F;--muted:#5B6B82;--line:#E3E8EF;}
.stApp{background:#EEF1F5;font-family:'Plus Jakarta Sans',-apple-system,'Segoe UI',sans-serif;}
.stApp h1,.stApp h2,.stApp h3,.stApp h4,.stApp p,.stApp label,.stApp li,.stApp button,.stApp input,.stApp textarea{font-family:'Plus Jakarta Sans',-apple-system,'Segoe UI',sans-serif;}
header[data-testid="stHeader"]{background:transparent;}
#MainMenu,footer{visibility:hidden;}
.block-container{padding-top:1.6rem;padding-bottom:3rem;max-width:1280px;}

/* sidebar */
section[data-testid="stSidebar"]{background:var(--navy);}
section[data-testid="stSidebar"] *{color:#DCE6F5;}
section[data-testid="stSidebar"] div[role="radiogroup"]{gap:.2rem;}
section[data-testid="stSidebar"] div[role="radiogroup"] label{padding:.6rem .85rem;border-radius:12px;width:100%;cursor:pointer;}
section[data-testid="stSidebar"] div[role="radiogroup"] label:hover{background:rgba(255,255,255,.08);}
section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked){background:var(--teal);}
section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) *{color:#06201D;font-weight:700;}
section[data-testid="stSidebar"] div[role="radiogroup"] label > div:first-child{display:none;}
.ww-brand{display:flex;align-items:center;gap:.7rem;margin:.2rem 0 1rem;}
.ww-brand-name{font-size:1.25rem;font-weight:800;color:#fff;line-height:1.1;}
.ww-brand-tag{font-size:.75rem;color:#9FB3D1;}
.ww-side-note{font-size:.78rem;line-height:1.45;color:#9FB3D1;border-top:1px solid rgba(255,255,255,.12);padding-top:.9rem;margin-top:1rem;}

/* cards */
div[class*="st-key-card"]{background:#fff;border:1px solid var(--line);border-radius:16px;box-shadow:0 4px 18px rgba(11,31,58,.06);padding:1.1rem 1.3rem;}
div[data-testid="stPlotlyChart"],div[data-testid="stDataFrame"]{background:#fff;border-radius:16px;box-shadow:0 4px 18px rgba(11,31,58,.06);padding:.4rem;overflow:hidden;}
.ww-title{font-size:1.75rem;font-weight:800;color:var(--navy);letter-spacing:-.01em;margin-bottom:.15rem;}
.ww-sub{color:var(--muted);margin-bottom:1.1rem;max-width:70ch;}
.ww-hero{background:var(--navy);border-radius:20px;padding:2rem 2.4rem;position:relative;overflow:hidden;margin-bottom:1rem;}
.ww-hero-title{font-size:2rem;font-weight:800;color:#fff;letter-spacing:-.01em;}
.ww-hero-text{color:#C5D3E8;margin-top:.5rem;max-width:62ch;line-height:1.6;}
.ww-hero svg{position:absolute;right:1.5rem;bottom:1rem;width:340px;max-width:40%;opacity:.9;}
.ww-metric{display:flex;gap:.9rem;align-items:center;background:#fff;border:1px solid var(--line);border-radius:16px;box-shadow:0 4px 18px rgba(11,31,58,.06);padding:1.05rem 1.2rem;height:100%;}
.ww-icon{width:46px;height:46px;border-radius:12px;background:#DDF4F0;display:flex;align-items:center;justify-content:center;flex:none;}
.ww-icon svg{width:22px;height:22px;stroke:var(--teal-dark);fill:none;stroke-width:2;stroke-linecap:round;stroke-linejoin:round;}
.ww-metric-label{font-size:.8rem;color:var(--muted);font-weight:600;}
.ww-metric-value{font-size:1.55rem;font-weight:800;color:var(--navy);line-height:1.2;}
.ww-metric-note{font-size:.75rem;color:var(--muted);}
.ww-result{border-left:8px solid;border-radius:16px;padding:1.2rem 1.4rem;margin-bottom:.8rem;}
.ww-result-kicker{font-size:.82rem;color:var(--muted);font-weight:600;}
.ww-result-label{font-size:2.1rem;font-weight:800;line-height:1.2;margin:.15rem 0 .6rem;}
.ww-chip{display:inline-block;background:#fff;border:1px solid var(--line);border-radius:999px;padding:.25rem .8rem;font-size:.8rem;font-weight:600;color:var(--navy);margin-right:.4rem;}
.ww-empty{color:var(--muted);text-align:center;padding:2.5rem 1rem;}
.stButton>button,.stDownloadButton>button{border-radius:12px;font-weight:600;padding:.55rem 1.2rem;}
@media (max-width:900px){.ww-hero svg{display:none;}.ww-hero-title{font-size:1.5rem;}}
</style>
"""


# ---------------------------------------------------------------- helpers
_PLOTLY_HAS_WIDTH = "width" in inspect.signature(st.plotly_chart).parameters


def show_chart(fig):
    """Plotly chart that fills its column (works across Streamlit versions)."""
    if _PLOTLY_HAS_WIDTH:
        st.plotly_chart(fig, width="stretch")
    else:
        st.plotly_chart(fig, use_container_width=True)


def show_table(data, height=None):
    """Table that fills its column. Height is passed only when given (None is rejected)."""
    extra = {} if height is None else {"height": height}
    try:
        st.dataframe(data, width="stretch", hide_index=True, **extra)
    except Exception:
        st.dataframe(data, use_container_width=True, hide_index=True, **extra)


def card(name):
    """A white rounded card (styled by the CSS above via its key)."""
    return st.container(key=f"card_{name}")


def page_header(title, subtitle):
    st.markdown(f'<div class="ww-title">{title}</div><div class="ww-sub">{subtitle}</div>',
                unsafe_allow_html=True)


def metric_card(label, value, note, icon):
    return ('<div class="ww-metric"><div class="ww-icon"><svg viewBox="0 0 24 24">'
            + ICONS[icon] + '</svg></div><div><div class="ww-metric-label">' + label
            + '</div><div class="ww-metric-value">' + str(value)
            + '</div><div class="ww-metric-note">' + note + '</div></div></div>')


def style_fig(fig, title=None, height=340):
    fig.update_layout(
        title=dict(text=title, x=0.02, font=dict(size=16, color=NAVY)) if title else None,
        height=height, margin=dict(l=24, r=16, t=56 if title else 16, b=24),
        paper_bgcolor="white", plot_bgcolor="white",
        font=dict(family="Plus Jakarta Sans, Arial, sans-serif", color=NAVY), legend_title_text="")
    fig.update_xaxes(gridcolor="#EEF1F5")
    fig.update_yaxes(gridcolor="#EEF1F5")
    return fig


def go_to(page):
    st.session_state["nav"] = page


def reset_form():
    for key, value in FORM_DEFAULTS.items():
        st.session_state[key] = value
    st.session_state["last_result"] = None


def clear_history():
    st.session_state["history"] = []


def init_state(best_model):
    st.session_state.setdefault("nav", PAGES[0][0])
    st.session_state.setdefault("history", [])
    st.session_state.setdefault("last_result", None)
    st.session_state.setdefault("in_model", best_model)
    for key, value in FORM_DEFAULTS.items():
        st.session_state.setdefault(key, value)


def pretty(name):
    return name.replace("_", " ")


@st.cache_resource(show_spinner=False)
def get_models():
    return load_trained_models()


@st.cache_data(show_spinner=False)
def get_data():
    return load_dataset()


@st.cache_data(show_spinner=False)
def get_metrics():
    return load_metrics()


def filter_controls(df, prefix, extended=False):
    """Filter widgets shared by Analytics and Dataset Explorer. Returns the filtered data."""
    cols = st.columns(4 if extended else 2)
    levels = cols[0].multiselect("Stress level", STRESS_LABELS, default=STRESS_LABELS, key=f"{prefix}_levels")
    age_lo, age_hi = int(df["Age"].min()), int(df["Age"].max())
    ages = cols[1].slider("Age range", age_lo, age_hi, (age_lo, age_hi), key=f"{prefix}_age")
    mask = df[TARGET].isin(levels) & (df["Age"].between(*ages) | df["Age"].isna())
    if extended:
        acts = cols[2].multiselect("Physical activity", CATEGORY_ORDER["Physical_Activity"],
                                   default=CATEGORY_ORDER["Physical_Activity"], key=f"{prefix}_act")
        wlbs = cols[3].multiselect("Work-life balance", CATEGORY_ORDER["Work_Life_Balance"],
                                   default=CATEGORY_ORDER["Work_Life_Balance"], key=f"{prefix}_wlb")
        mask &= (df["Physical_Activity"].isin(acts) | df["Physical_Activity"].isna())
        mask &= (df["Work_Life_Balance"].isin(wlbs) | df["Work_Life_Balance"].isna())
    return df[mask]


def stress_counts(data):
    return data[TARGET].value_counts().reindex(STRESS_LABELS, fill_value=0)


def feature_vs_stress(data, feature, title=None):
    data = data.dropna(subset=[feature])
    if feature in CATEGORY_ORDER:
        fig = px.histogram(data, x=feature, color=TARGET, barmode="group",
                           category_orders={feature: CATEGORY_ORDER[feature], TARGET: STRESS_LABELS},
                           color_discrete_map=COLORS)
        fig.update_yaxes(title="Employees")
    else:
        fig = px.box(data, x=TARGET, y=feature, color=TARGET, points=False,
                     category_orders={TARGET: STRESS_LABELS}, color_discrete_map=COLORS)
        fig.update_layout(showlegend=False)
    fig.update_xaxes(title_text=pretty(feature) if feature in CATEGORY_ORDER else "Stress level")
    fig.update_yaxes(title_text=None if feature in CATEGORY_ORDER else pretty(feature))
    return style_fig(fig, title or f"{pretty(feature)} vs stress")


# ---------------------------------------------------------------- pages
def page_home(df, metrics):
    best = metrics["best_model"]
    best_acc = metrics["models"][best]["accuracy"]
    st.markdown(
        '<div class="ww-hero"><div class="ww-hero-title">Welcome to WelfareWatch</div>'
        '<div class="ww-hero-text">An employee well-being screening dashboard. Four supervised '
        'machine learning models learn from labelled examples of working habits and predict whether '
        'a person is likely to be under Low, Medium or High stress.</div>'
        '<svg viewBox="0 0 340 90" fill="none" stroke="#14B8A6" stroke-width="4" stroke-linecap="round" '
        'stroke-linejoin="round"><polyline points="0,50 90,50 115,12 150,80 180,30 200,50 340,50"/></svg></div>',
        unsafe_allow_html=True)
    st.button("Predict a stress level", key="home_cta", type="primary", on_click=go_to, args=("Stress Prediction",))
    st.write("")

    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(metric_card("Dataset records", f"{len(df):,}", "Synthetic, labelled", "database"), unsafe_allow_html=True)
    c2.markdown(metric_card("ML algorithms", len(metrics["models"]), "Supervised classifiers", "cpu"), unsafe_allow_html=True)
    c3.markdown(metric_card("Best algorithm", best, "Highest test accuracy", "award"), unsafe_allow_html=True)
    c4.markdown(metric_card("Best accuracy", f"{best_acc:.1%}", "On 20% unseen test data", "target"), unsafe_allow_html=True)
    st.write("")

    left, right = st.columns(2, gap="large")
    with left:
        counts = stress_counts(df)
        fig = px.pie(names=counts.index, values=counts.values, hole=0.6, color=counts.index,
                     color_discrete_map=COLORS, category_orders={"names": STRESS_LABELS})
        fig.update_traces(textinfo="label+percent", sort=False)
        fig.update_layout(showlegend=False)
        show_chart(style_fig(fig, "Stress distribution in the dataset", 330))
    with right:
        names = list(metrics["models"])
        accs = [metrics["models"][n]["accuracy"] * 100 for n in names]
        fig = go.Figure(go.Bar(x=names, y=accs, text=[f"{a:.1f}%" for a in accs], textposition="outside",
                               marker_color=[TEAL if n == best else "#9FB3D1" for n in names]))
        fig.update_yaxes(range=[0, 100], title="Test accuracy (%)")
        show_chart(style_fig(fig, "Model accuracy comparison", 330))

    with card("recent"):
        st.markdown("#### Recent predictions")
        if st.session_state["history"]:
            show_table(pd.DataFrame(st.session_state["history"][-5:][::-1]))
        else:
            st.markdown('<div class="ww-empty">No predictions yet. Open <b>Stress Prediction</b> '
                        'to make your first one.</div>', unsafe_allow_html=True)


def page_predict(metrics):
    page_header("Stress prediction",
                "Enter workplace and lifestyle details. The chosen trained model predicts a stress category.")
    models = get_models()
    left, right = st.columns([1, 1.1], gap="large")

    with left:
        with card("form"):
            st.markdown("#### Employee details")
            c1, c2 = st.columns(2)
            age = c1.number_input("Age (years)", min_value=18, max_value=70, step=1, key="in_age")
            algo = c2.selectbox("Algorithm", list(models), key="in_model")
            hours = st.slider("Daily working hours", 2.0, 16.0, step=0.5, key="in_hours")
            sleep = st.slider("Daily sleep hours", 3.0, 10.0, step=0.5, key="in_sleep")
            workload = st.slider("Workload (1 light, 10 overwhelming)", 1, 10, key="in_workload")
            pressure = st.slider("Work pressure (1 none, 10 extreme)", 1, 10, key="in_pressure")
            satisfaction = st.slider("Job satisfaction (1 low, 10 high)", 1, 10, key="in_satisfaction")
            c3, c4 = st.columns(2)
            activity = c3.selectbox("Physical activity", CATEGORY_ORDER["Physical_Activity"], key="in_activity")
            wlb = c4.selectbox("Work-life balance", CATEGORY_ORDER["Work_Life_Balance"], key="in_wlb")

            b1, b2 = st.columns(2)
            predict_clicked = b1.button("Predict stress", type="primary", key="btn_predict")
            b2.button("Reset form", key="btn_reset", on_click=reset_form)

            inputs = {"Age": age, "Working_Hours": hours, "Sleep_Hours": sleep, "Workload": workload,
                      "Work_Pressure": pressure, "Job_Satisfaction": satisfaction,
                      "Physical_Activity": activity, "Work_Life_Balance": wlb}
            errors, warnings = validate_inputs(inputs)
            for message in warnings:
                st.warning(message)
            if predict_clicked:
                if errors:
                    for message in errors:
                        st.error(message)
                else:
                    with st.spinner("Analysing the inputs..."):
                        time.sleep(0.5)
                        result = predict_stress(models[algo], inputs)
                    st.session_state["history"].append(history_record(inputs, algo, result))
                    st.session_state["last_result"] = {"result": result, "algo": algo, "inputs": dict(inputs)}
                    st.success("Prediction complete and saved to history.")

    with right:
        saved = st.session_state["last_result"]
        if not saved:
            with card("placeholder"):
                st.markdown('<div class="ww-empty">Your result will appear here.<br>Fill in the form and '
                            'select <b>Predict stress</b>.</div>', unsafe_allow_html=True)
        else:
            result, label = saved["result"], saved["result"]["label"]
            st.markdown(
                f'<div class="ww-result" style="border-color:{COLORS[label]};background:{TINTS[label]}">'
                f'<div class="ww-result-kicker">Predicted stress category</div>'
                f'<div class="ww-result-label" style="color:{COLORS[label]}">{label} Stress</div>'
                f'<span class="ww-chip">Algorithm: {saved["algo"]}</span>'
                f'<span class="ww-chip">Confidence: {result["confidence"]:.0%}</span></div>',
                unsafe_allow_html=True)
            probs = result["probabilities"]
            fig = go.Figure(go.Bar(x=[probs[k] * 100 for k in STRESS_LABELS], y=STRESS_LABELS, orientation="h",
                                   marker_color=[COLORS[k] for k in STRESS_LABELS],
                                   text=[f"{probs[k]:.0%}" for k in STRESS_LABELS], textposition="auto"))
            fig.update_xaxes(range=[0, 100], title="Model probability (%)")
            fig.update_yaxes(autorange="reversed")
            show_chart(style_fig(fig, "How sure is the model?", 220))
            with card("explain"):
                st.markdown("#### Why this result?")
                st.write(RESULT_TEXT[label])
                risks, helps = explain_inputs(saved["inputs"])
                if risks:
                    st.markdown("**Inputs that raise strain:** " + ", ".join(risks) + ".")
                if helps:
                    st.markdown("**Inputs that protect well-being:** " + ", ".join(helps) + ".")
                st.markdown("#### General well-being suggestions")
                st.markdown("\n".join(f"- {s}" for s in SUGGESTIONS[label]))
                st.caption("Educational screening only, not a medical diagnosis. Confidence is the model's "
                           "own estimate, not a guarantee.")

    st.write("")
    with card("history"):
        st.markdown("#### Prediction history (this session)")
        history = st.session_state["history"]
        if history:
            hist_df = pd.DataFrame(history)
            show_table(hist_df)
            d1, d2 = st.columns([1, 1])
            d1.download_button("Download history as CSV", hist_df.to_csv(index=False).encode("utf-8"),
                               file_name="welfarewatch_prediction_history.csv", mime="text/csv", key="dl_history")
            d2.button("Clear history", key="btn_clear", on_click=clear_history)
        else:
            st.markdown('<div class="ww-empty">No predictions yet.</div>', unsafe_allow_html=True)


def page_analytics(df):
    page_header("Employee analytics", "See how each factor relates to stress. Use the filters to focus on a group.")
    data = filter_controls(df, "an")
    if data.empty:
        st.warning("No employees match these filters. Widen the stress levels or age range.")
        return
    st.caption(f"Showing {len(data):,} of {len(df):,} employees.")

    left, right = st.columns(2, gap="large")
    with left:
        counts = stress_counts(data)
        fig = px.bar(x=counts.index, y=counts.values, color=counts.index, color_discrete_map=COLORS,
                     text=counts.values, labels={"x": "Stress level", "y": "Employees"})
        fig.update_layout(showlegend=False)
        show_chart(style_fig(fig, "Stress distribution"))
    with right:
        show_chart(feature_vs_stress(data, "Working_Hours", "Working hours vs stress"))
    left, right = st.columns(2, gap="large")
    with left:
        show_chart(feature_vs_stress(data, "Sleep_Hours", "Sleep hours vs stress"))
    with right:
        show_chart(feature_vs_stress(data, "Workload", "Workload vs stress"))
    left, right = st.columns(2, gap="large")
    with left:
        show_chart(feature_vs_stress(data, "Work_Pressure", "Work pressure vs stress"))
    with right:
        show_chart(feature_vs_stress(data, "Job_Satisfaction", "Job satisfaction vs stress"))
    left, right = st.columns(2, gap="large")
    with left:
        show_chart(feature_vs_stress(data, "Work_Life_Balance", "Work-life balance vs stress"))
    with right:
        show_chart(feature_vs_stress(data, "Physical_Activity", "Physical activity vs stress"))

    with card("deepdive"):
        st.markdown("#### Explore one factor in detail")
        c1, c2 = st.columns(2)
        feature = c1.selectbox("Factor", FEATURES, format_func=pretty, key="an_feature")
        if feature in NUMERIC_FEATURES:
            view = c2.selectbox("Chart type", ["Histogram", "Average by stress level"], key="an_view")
            plot_data = data.dropna(subset=[feature])
            if view == "Histogram":
                fig = px.histogram(plot_data, x=feature, color=TARGET, barmode="overlay", opacity=0.7,
                                   category_orders={TARGET: STRESS_LABELS}, color_discrete_map=COLORS)
            else:
                means = plot_data.groupby(TARGET)[feature].mean().reindex(STRESS_LABELS).dropna()
                fig = px.bar(x=means.index, y=means.values, color=means.index, color_discrete_map=COLORS,
                             labels={"x": "Stress level", "y": f"Average {pretty(feature).lower()}"})
                fig.update_layout(showlegend=False)
            show_chart(style_fig(fig, f"{pretty(feature)}", 340))
        else:
            show_chart(feature_vs_stress(data, feature, pretty(feature)))


def page_explorer(df):
    page_header("Dataset explorer", "Browse the labelled data the models learn from. This dataset is synthetic.")
    data = filter_controls(df, "ex", extended=True)
    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(metric_card("Rows", f"{len(df):,}", "Whole dataset", "database"), unsafe_allow_html=True)
    c2.markdown(metric_card("Columns", df.shape[1], "8 features + 1 target", "cpu"), unsafe_allow_html=True)
    c3.markdown(metric_card("Missing cells", int(df.isna().sum().sum()), "Filled in by the pipeline", "target"), unsafe_allow_html=True)
    c4.markdown(metric_card("Rows after filters", f"{len(data):,}", "Shown below", "award"), unsafe_allow_html=True)
    st.write("")

    if data.empty:
        st.warning("No rows match these filters. Widen a filter to see data.")
    else:
        show_table(data, height=360)
        st.download_button("Download filtered data as CSV", data.to_csv(index=False).encode("utf-8"),
                           file_name="welfarewatch_filtered_data.csv", mime="text/csv", key="dl_filtered")
    st.write("")

    left, right = st.columns(2, gap="large")
    with left:
        with card("missing"):
            st.markdown("#### Missing values")
            missing = df.isna().sum()
            show_table(pd.DataFrame({"Column": missing.index, "Missing": missing.values,
                                     "Missing (%)": (missing.values / len(df) * 100).round(1)}))
            st.caption("Numbers are filled with the median and categories with the most common value, "
                       "learned from training data only.")
    with right:
        counts = stress_counts(data) if not data.empty else stress_counts(df)
        fig = px.bar(x=counts.index, y=counts.values, color=counts.index, color_discrete_map=COLORS,
                     text=counts.values, labels={"x": "Stress level", "y": "Employees"})
        fig.update_layout(showlegend=False)
        show_chart(style_fig(fig, "Stress distribution (filtered rows)", 330))

    with card("features"):
        st.markdown("#### Feature descriptions")
        rows = []
        for name, text in FEATURE_DESCRIPTIONS.items():
            kind = "Target" if name == TARGET else ("Numeric" if name in NUMERIC_FEATURES else "Categorical")
            rows.append({"Column": name, "Type": kind, "Description": text})
        show_table(pd.DataFrame(rows))


def page_performance(metrics):
    page_header("Model performance",
                "Every number here comes from scoring each trained model on the 20% test set it never saw.")
    best = metrics["best_model"]
    models = metrics["models"]
    info = metrics["dataset"]
    st.success(f"Best model: {best} with {models[best]['accuracy']:.1%} test accuracy "
               f"(trained on {info['train_size']} rows, tested on {info['test_size']} rows).")

    rows = [{"Algorithm": name, "Accuracy": m["accuracy"], "Precision": m["precision"], "Recall": m["recall"],
             "F1-score": m["f1_score"], "Cross-validation accuracy": m["cv_accuracy_mean"],
             "Best": "Best" if name == best else ""} for name, m in models.items()]
    table = pd.DataFrame(rows)
    show_table(table.round(3))
    st.caption("Precision, recall and F1-score are macro averages: Low, Medium and High count equally.")

    names = list(models)
    for first, second in [("Accuracy", "Precision"), ("Recall", "F1-score")]:
        left, right = st.columns(2, gap="large")
        for col, metric in ((left, first), (right, second)):
            with col:
                values = table[metric].tolist()
                top = max(values)
                fig = go.Figure(go.Bar(x=names, y=values, text=[f"{v:.3f}" for v in values],
                                       textposition="outside",
                                       marker_color=[TEAL if v == top else "#9FB3D1" for v in values]))
                fig.update_yaxes(range=[0, 1.1])
                show_chart(style_fig(fig, f"{metric} comparison", 320))

    st.markdown("#### Confusion matrices")
    st.caption("Rows are the true stress level and columns are the predicted one. Numbers on the diagonal are correct predictions.")
    left, right = st.columns(2, gap="large")
    for i, name in enumerate(names):
        with (left if i % 2 == 0 else right):
            fig = px.imshow(models[name]["confusion_matrix"], x=metrics["labels"], y=metrics["labels"],
                            text_auto=True, color_continuous_scale="GnBu",
                            labels=dict(x="Predicted", y="Actual", color="Count"))
            fig.update_coloraxes(showscale=False)
            show_chart(style_fig(fig, name + (" (best)" if name == best else ""), 340))

    with st.expander("How to read these results"):
        st.markdown(
            "- **Accuracy**: share of all test employees whose stress level was predicted correctly.\n"
            "- **Precision**: when the model says a level, how often it is right.\n"
            "- **Recall**: of the employees who truly have a level, how many the model finds.\n"
            "- **F1-score**: balance of precision and recall.\n"
            "- **Cross-validation accuracy**: average accuracy on 5 splits of the training data. If it is "
            "much lower than test accuracy, the test result may be a little lucky.")


def page_about(metrics):
    page_header("About WelfareWatch", "What this project is, how it works, and what it cannot do.")
    with card("about1"):
        st.markdown("#### Introduction")
        st.write("WelfareWatch is a university machine learning project. It predicts whether an employee's "
                 "stress is Low, Medium or High from eight workplace and lifestyle factors.")
        st.markdown("#### Problem statement")
        st.write("Workplace stress often goes unnoticed until it harms health and performance. A simple "
                 "data-driven screening tool can show which working conditions are linked to higher stress.")
        st.markdown("#### Objectives")
        st.markdown("- Build a labelled dataset of working and lifestyle factors.\n"
                    "- Train and compare four supervised classification algorithms.\n"
                    "- Evaluate them fairly on unseen test data.\n"
                    "- Offer an interactive dashboard for prediction and analysis.")
    st.write("")
    with card("about2"):
        st.markdown("#### How supervised learning works here")
        st.write("Each training example has inputs (X) such as sleep and workload, and a known label (y), the "
                 "stress level. The algorithm studies 800 labelled examples to find patterns. We then test it "
                 "on 200 examples it has never seen and compare its answers with the true labels. For a new "
                 "person, the trained model applies the same patterns to predict a label.")
        st.markdown("#### Algorithms")
        for name, text in MODEL_DESCRIPTIONS.items():
            st.markdown(f"- **{name}**: {text}")
        st.markdown("#### Technologies")
        st.write("Python, Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn, Plotly, Streamlit, Joblib and custom CSS.")
    st.write("")
    with card("about3"):
        st.markdown("#### Limitations")
        st.markdown("- The dataset is **synthetic**. Results show the method works, not how real employees behave.\n"
                    "- Stress labels follow a rule plus noise, so real-world accuracy would differ.\n"
                    "- Only eight factors are used. Health, finances and personality are not included.\n"
                    "- This is an educational screening tool, **not a medical diagnosis**.")
        st.markdown("#### Future scope")
        st.markdown("- Train on a real, consented employee well-being survey.\n"
                    "- Add hyperparameter tuning and more algorithms.\n"
                    "- Add model explanations such as feature importance.\n"
                    "- Save history to a database and add team-level reports.")


# ---------------------------------------------------------------- main
st.markdown(CSS, unsafe_allow_html=True)

if not models_ready():
    with st.spinner("First run: training the four models (about 15 seconds)..."):
        from src.train_model import train_and_save
        train_and_save(verbose=False)

DATA, METRICS = get_data(), get_metrics()
init_state(METRICS["best_model"])

with st.sidebar:
    st.image(str(LOGO), width=56)
    st.markdown('<div class="ww-brand-name">WelfareWatch</div>'
                '<div class="ww-brand-tag">Personnel stress prediction</div>', unsafe_allow_html=True)
    st.write("")
    icon_of = dict(PAGES)
    page = st.radio("Navigation", [p for p, _ in PAGES], key="nav", label_visibility="collapsed",
                    format_func=lambda p: f"{icon_of[p]}  {p}")
    st.markdown('<div class="ww-side-note">Educational screening tool, not a medical diagnosis. '
                'Trained on a synthetic dataset.</div>', unsafe_allow_html=True)

if page == "Home Dashboard":
    page_home(DATA, METRICS)
elif page == "Stress Prediction":
    page_predict(METRICS)
elif page == "Employee Analytics":
    page_analytics(DATA)
elif page == "Dataset Explorer":
    page_explorer(DATA)
elif page == "Model Performance":
    page_performance(METRICS)
else:
    page_about(METRICS)
