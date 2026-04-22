import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_auc_score, confusion_matrix, roc_curve, accuracy_score

# ─────────────────────────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="ChurnGuard | Customer Retention Intelligence",
    layout="wide",
    page_icon="🏦",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────────────────────────────────────────
# THEME
# ─────────────────────────────────────────────────────────────────────────────
NAVY   = "#1A3C5E"
TEAL   = "#2E86AB"
GREEN  = "#1B6B3A"
RED    = "#C0392B"
AMBER  = "#B7770D"
PURPLE = "#6C3483"
LIGHT  = "#EAF4FB"

st.markdown(f"""
<style>
  .block-container {{ padding-top: 1.2rem; padding-bottom: 2rem; }}
  h1, h2, h3 {{ color: {NAVY}; }}

  .kpi {{
      padding: 1rem 1.2rem; border-radius: 12px; color: white;
      text-align: center; box-shadow: 0 4px 14px rgba(0,0,0,0.12);
  }}
  .kpi-navy   {{ background: linear-gradient(135deg,{NAVY},{TEAL}); }}
  .kpi-danger {{ background: linear-gradient(135deg,#922B21,{RED}); }}
  .kpi-safe   {{ background: linear-gradient(135deg,#1B6B3A,#27AE60); }}
  .kpi-amber  {{ background: linear-gradient(135deg,#7D6608,{AMBER}); }}
  .kpi-purple {{ background: linear-gradient(135deg,#4A235A,{PURPLE}); }}
  .kpi-label  {{ font-size:0.72rem; opacity:.85; letter-spacing:.07em; text-transform:uppercase; margin-bottom:4px; }}
  .kpi-value  {{ font-size:1.85rem; font-weight:800; line-height:1.1; }}
  .kpi-sub    {{ font-size:0.72rem; opacity:.75; margin-top:3px; }}

  .sec {{ font-size:1.05rem; font-weight:700; color:{NAVY};
          border-left:4px solid {TEAL}; padding-left:10px; margin:1.5rem 0 .8rem; }}

  .ibox {{ border-radius:0 8px 8px 0; padding:.85rem 1.1rem; margin:.35rem 0;
           font-size:.91rem; line-height:1.55; }}
  .ibox-info    {{ background:#EAF4FB; border-left:4px solid {TEAL};   color:#154360; }}
  .ibox-danger  {{ background:#FDEDEC; border-left:4px solid {RED};    color:#922B21; }}
  .ibox-warning {{ background:#FEF9E7; border-left:4px solid {AMBER};  color:#7D6608; }}
  .ibox-success {{ background:#EAFAF1; border-left:4px solid {GREEN};  color:#1B6B3A; }}
  .ibox-paradox {{ background:#F4ECF7; border-left:4px solid {PURPLE}; color:{PURPLE}; }}

  section[data-testid="stSidebar"] {{ background:#F0F5FA; }}

  .stTabs [data-baseweb="tab-list"] {{ gap:8px; }}
  .stTabs [data-baseweb="tab"] {{
      background:#F0F5FA; border-radius:8px 8px 0 0;
      padding:.4rem 1.1rem; font-weight:600; color:{NAVY};
  }}
  .stTabs [aria-selected="true"] {{
      background:{NAVY} !important; color:white !important;
  }}
  .divider {{ height:2px; background:linear-gradient(90deg,{TEAL},transparent);
              margin:1rem 0; border:none; }}
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# FEATURE ENGINEERING HELPER  (used both at train time and prediction time)
# ─────────────────────────────────────────────────────────────────────────────
def engineer_features(df, balance_median=None):
    df = df.copy()
    df["BalanceSalaryRatio"]  = df["Balance"]     / (df["EstimatedSalary"] + 1)
    df["TenureByAge"]         = df["Tenure"]      /  df["Age"]
    df["CreditScoreGivenAge"] = df["CreditScore"] /  df["Age"]
    df["IsZeroBalance"]       = (df["Balance"] == 0).astype(int)
    df["ProductRisk"]         = (df["NumOfProducts"] >= 3).astype(int)
    df["GermanyFlag"]         = (df["Geography"] == "Germany").astype(int)
    df["OlderInactive"]       = ((df["Age"] > 40) & (df["IsActiveMember"] == 0)).astype(int)
    med = balance_median if balance_median is not None else df["Balance"].median()
    df["InactiveHighBalance"] = ((df["IsActiveMember"] == 0) & (df["Balance"] > med)).astype(int)
    df["AgeGroup"]            = pd.cut(df["Age"], bins=[0,30,40,50,60,100],
                                       labels=["<30","30-40","40-50","50-60","60+"])
    df["CreditScoreBand"]     = pd.cut(df["CreditScore"], bins=[0,500,600,700,850],
                                       labels=["Poor","Fair","Good","Excellent"])
    return df


# ─────────────────────────────────────────────────────────────────────────────
# MODEL TRAINING  — cached, runs once
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="🔄  Training ChurnGuard model on 10,000 customers…")
def build_model():
    df_raw = pd.read_csv("European_Bank.csv")
    bal_med = df_raw["Balance"].median()

    df = engineer_features(df_raw, bal_med)
    X  = df.drop(["Year","CustomerId","Surname","Exited"], axis=1, errors="ignore")
    y  = df_raw["Exited"]

    cat_cols = ["Geography","Gender","AgeGroup","CreditScoreBand"]
    num_cols = [c for c in X.columns if c not in cat_cols]

    pre = ColumnTransformer([
        ("num", StandardScaler(),                                     num_cols),
        ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), cat_cols),
    ])
    pipe = Pipeline([
        ("pre", pre),
        ("clf", GradientBoostingClassifier(
            n_estimators=200, learning_rate=0.08,
            max_depth=4, subsample=0.85, random_state=42
        )),
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    pipe.fit(X_train, y_train)

    y_prob = pipe.predict_proba(X_test)[:, 1]
    y_pred = pipe.predict(X_test)
    auc    = roc_auc_score(y_test, y_prob)
    acc    = accuracy_score(y_test, y_pred)
    cm     = confusion_matrix(y_test, y_pred)
    fpr, tpr, _ = roc_curve(y_test, y_prob)

    # Live feature importance — NOT hardcoded
    cat_names  = list(pipe.named_steps["pre"]
                      .transformers_[1][1]
                      .get_feature_names_out(cat_cols))
    feat_names = num_cols + cat_names
    fi_df = (pd.DataFrame({
                "Feature":    feat_names,
                "Importance": pipe.named_steps["clf"].feature_importances_
             })
             .sort_values("Importance", ascending=False)
             .reset_index(drop=True))

    benchmarks = {
        "germany_churn":        df_raw[df_raw.Geography=="Germany"]["Exited"].mean(),
        "france_churn":         df_raw[df_raw.Geography=="France"]["Exited"].mean(),
        "spain_churn":          df_raw[df_raw.Geography=="Spain"]["Exited"].mean(),
        "product3plus_churn":   df_raw[df_raw.NumOfProducts >= 3]["Exited"].mean(),
        "older_inactive_churn": df[df.OlderInactive == 1]["Exited"].mean() if "Exited" in df.columns
                                else (df_raw[(df_raw.Age>40)&(df_raw.IsActiveMember==0)]["Exited"].mean()),
        "female_churn":         df_raw[df_raw.Gender=="Female"]["Exited"].mean(),
        "male_churn":           df_raw[df_raw.Gender=="Male"]["Exited"].mean(),
        "overall_churn":        df_raw["Exited"].mean(),
    }

    # Store test predictions for distribution plot
    test_probs_df = pd.DataFrame({"Probability": y_prob, "Actual": y_test.values})

    return pipe, auc, acc, cm, fpr, tpr, fi_df, df_raw, benchmarks, bal_med, test_probs_df


pipe, auc, acc, cm, fpr, tpr, fi_df, df_full, bench, bal_med, test_probs_df = build_model()


# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────
def predict_single(credit_score, geography, gender, age, tenure,
                   balance, num_products, has_cc, is_active, salary):
    row = pd.DataFrame({
        "CreditScore":     [credit_score],
        "Geography":       [geography],
        "Gender":          [gender],
        "Age":             [age],
        "Tenure":          [tenure],
        "Balance":         [balance],
        "NumOfProducts":   [num_products],
        "HasCrCard":       [has_cc],
        "IsActiveMember":  [is_active],
        "EstimatedSalary": [salary],
    })
    row = engineer_features(row, bal_med)
    row = row.drop(["Exited"], axis=1, errors="ignore")
    return pipe.predict_proba(row)[0][1]


def risk_tier(p):
    if p > 0.75: return "Critical",  "danger", "🔴"
    if p > 0.50: return "High",      "danger", "🟠"
    if p > 0.30: return "Moderate",  "amber",  "🟡"
    return               "Low",      "safe",   "🟢"


def insight_bullets(geography, gender, age, is_active, num_products, balance, churn_prob):
    bullets = []
    if geography == "Germany":
        bullets.append(("danger",
            f"🇩🇪  German customers churn at <b>{bench['germany_churn']:.0%}</b> — "
            f"nearly 2× the {bench['france_churn']:.0%} rate in France."))
    if num_products >= 3:
        bullets.append(("paradox",
            f"⚠️  Customers with {num_products} products churn at <b>{bench['product3plus_churn']:.0%}</b>. "
            "More products signals complexity, not loyalty — this is the strongest paradox in the dataset."))
    if age > 40 and is_active == 0:
        bullets.append(("danger",
            f"🎯  Older inactive customers (40+) churn at <b>{bench['older_inactive_churn']:.0%}</b> — "
            "the single strongest combined risk signal."))
    if gender == "Female":
        bullets.append(("warning",
            f"👤  Female customers churn at <b>{bench['female_churn']:.0%}</b> vs "
            f"{bench['male_churn']:.0%} for males — a consistent gap."))
    if is_active == 0 and balance > bal_med:
        bullets.append(("warning",
            "💰  Inactive with above-average balance: high-value but disengaged — priority for outreach."))
    if not bullets:
        if churn_prob < 0.30:
            bullets.append(("success",
                "✅  No major risk flags. Customer profile is stable across all key indicators."))
        else:
            bullets.append(("info",
                "ℹ️  Moderate risk from combination of factors. Review age, activity, and product count."))
    return bullets


# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown(f"<h2 style='color:{NAVY};margin-bottom:0'>🏦 ChurnGuard</h2>", unsafe_allow_html=True)
    st.markdown(f"<p style='color:{TEAL};font-size:.85rem;margin-top:2px'>Customer Profile Simulator</p>",
                unsafe_allow_html=True)
    st.markdown("<hr style='margin:.5rem 0 1rem'>", unsafe_allow_html=True)

    st.markdown("**Demographics**")
    geography        = st.selectbox("Geography", ("France", "Spain", "Germany"))
    gender           = st.selectbox("Gender",    ("Male", "Female"))
    age              = st.slider("Age", 18, 92, 40)

    st.markdown("<br>**Financial Profile**", unsafe_allow_html=True)
    balance          = st.number_input("Account Balance (€)",  0.0, 250000.0, 60000.0, step=5000.0, format="%.0f")
    estimated_salary = st.number_input("Estimated Salary (€)", 0.0, 200000.0, 50000.0, step=5000.0, format="%.0f")
    credit_score     = st.slider("Credit Score", 300, 850, 650)

    st.markdown("<br>**Banking Behaviour**", unsafe_allow_html=True)
    tenure           = st.slider("Tenure (Years)", 0, 10, 5)
    num_of_products  = st.slider("Number of Products", 1, 4, 2,
                                  help="⚠️ 3+ products is a HIGH churn signal")
    has_cr_card      = st.selectbox("Has Credit Card?", (1, 0), format_func=lambda x: "Yes" if x else "No")
    is_active_member = st.selectbox("Active Member?",   (1, 0), format_func=lambda x: "Yes" if x else "No")

    st.markdown("<hr style='margin:1rem 0 .5rem'>", unsafe_allow_html=True)
    st.markdown(f"""
    <div style='font-size:.75rem;color:#666;line-height:1.7'>
      Model: <b>Gradient Boosting (GBM)</b><br>
      Split: <b>80 / 20  stratified</b><br>
      AUC-ROC: <b>{auc:.4f}</b><br>
      Accuracy: <b>{acc:.2%}</b><br>
      n_estimators: <b>200</b>  |  max_depth: <b>4</b>
    </div>""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# PREDICTION
# ─────────────────────────────────────────────────────────────────────────────
churn_prob = predict_single(
    credit_score, geography, gender, age, tenure,
    balance, num_of_products, has_cr_card, is_active_member, estimated_salary
)
tier_label, tier_cls, tier_icon = risk_tier(churn_prob)
is_churn = churn_prob > 0.5


# ─────────────────────────────────────────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────────────────────────────────────────
st.markdown(f"<h1 style='margin-bottom:0'>🏦 ChurnGuard Analytics</h1>", unsafe_allow_html=True)
st.markdown(
    f"<p style='color:{TEAL};font-size:.95rem;margin-top:2px'>"
    "Real-time customer churn prediction  •  Gradient Boosting  •  10,000 European bank customers"
    "</p>", unsafe_allow_html=True
)
st.markdown("<hr class='divider'>", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# KPI ROW
# ─────────────────────────────────────────────────────────────────────────────
k1, k2, k3, k4, k5 = st.columns(5)

with k1:
    c = "danger" if is_churn else "safe"
    st.markdown(f"""
    <div class='kpi kpi-{c}'>
      <div class='kpi-label'>Churn Probability</div>
      <div class='kpi-value'>{churn_prob:.1%}</div>
      <div class='kpi-sub'>{"Above" if is_churn else "Below"} 50% threshold</div>
    </div>""", unsafe_allow_html=True)

with k2:
    c = "danger" if is_churn else "safe"
    st.markdown(f"""
    <div class='kpi kpi-{c}'>
      <div class='kpi-label'>Prediction</div>
      <div class='kpi-value' style='font-size:1.3rem'>{"⚠️ Churn" if is_churn else "✅ Retain"}</div>
      <div class='kpi-sub'>{"Act now" if is_churn else "Stable"}</div>
    </div>""", unsafe_allow_html=True)

with k3:
    c = "danger" if tier_cls == "danger" else ("amber" if tier_cls == "amber" else "safe")
    st.markdown(f"""
    <div class='kpi kpi-{c}'>
      <div class='kpi-label'>Risk Tier</div>
      <div class='kpi-value' style='font-size:1.3rem'>{tier_icon} {tier_label}</div>
      <div class='kpi-sub'>4-tier classification</div>
    </div>""", unsafe_allow_html=True)

with k4:
    st.markdown(f"""
    <div class='kpi kpi-navy'>
      <div class='kpi-label'>Model AUC-ROC</div>
      <div class='kpi-value'>{auc:.4f}</div>
      <div class='kpi-sub'>Test set  •  2,000 customers</div>
    </div>""", unsafe_allow_html=True)

with k5:
    st.markdown(f"""
    <div class='kpi kpi-purple'>
      <div class='kpi-label'>Model Accuracy</div>
      <div class='kpi-value'>{acc:.1%}</div>
      <div class='kpi-sub'>Stratified 80/20 split</div>
    </div>""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# TABS
# ─────────────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs([
    "🎯  Risk Analysis",
    "📊  Data Explorer",
    "🤖  Model Performance",
    "💡  Retention Playbook"
])


# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — RISK ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════
with tab1:
    col_left, col_right = st.columns([1, 1])

    with col_left:
        st.markdown("<div class='sec'>Live Risk Gauge</div>", unsafe_allow_html=True)
        gauge_color = RED if churn_prob > 0.5 else ("#27AE60" if churn_prob < 0.3 else AMBER)

        fig_gauge = go.Figure(go.Indicator(
            mode  = "gauge+number",
            value = churn_prob * 100,
            title = {"text": f"Churn Risk Score  •  {tier_icon} {tier_label}",
                     "font": {"size": 14, "color": NAVY}},
            number= {"suffix": "%", "font": {"size": 42, "color": gauge_color}},
            gauge = {
                "axis":    {"range": [0, 100], "tickwidth": 1, "tickcolor": "#CCC"},
                "bar":     {"color": gauge_color, "thickness": 0.28},
                "bgcolor": "white",
                "steps": [
                    {"range": [0,  30], "color": "#EAFAF1"},
                    {"range": [30, 50], "color": "#FEF9E7"},
                    {"range": [50, 75], "color": "#FDEDEC"},
                    {"range": [75,100], "color": "#F1948A"},
                ],
                "threshold": {
                    "line": {"color": NAVY, "width": 3},
                    "thickness": 0.75, "value": 50
                },
            }
        ))
        fig_gauge.update_layout(
            height=280, margin=dict(t=40,b=10,l=20,r=20),
            paper_bgcolor="white", plot_bgcolor="white"
        )
        st.plotly_chart(fig_gauge, use_container_width=True)

        fig_bar = px.bar(
            x=[churn_prob, 1 - churn_prob], y=["Churn", "Retain"],
            orientation="h",
            color=["Churn","Retain"],
            color_discrete_map={"Churn": RED, "Retain": "#27AE60"},
            text=[f"{churn_prob:.1%}", f"{1-churn_prob:.1%}"],
        )
        fig_bar.update_traces(textposition="inside", textfont_size=13)
        fig_bar.update_layout(
            height=110, showlegend=False, margin=dict(t=5,b=5,l=5,r=5),
            xaxis=dict(range=[0,1], showticklabels=False, showgrid=False),
            yaxis=dict(showgrid=False),
            paper_bgcolor="white", plot_bgcolor="white"
        )
        st.plotly_chart(fig_bar, use_container_width=True)

    with col_right:
        st.markdown("<div class='sec'>Why Is This Customer at Risk?</div>", unsafe_allow_html=True)
        st.markdown(
            "<p style='font-size:.85rem;color:#555;margin-bottom:.8rem'>"
            "Key risk signals identified for this specific profile:</p>",
            unsafe_allow_html=True
        )
        for style, text in insight_bullets(geography, gender, age,
                                            is_active_member, num_of_products, balance, churn_prob):
            st.markdown(f"<div class='ibox ibox-{style}'>{text}</div>", unsafe_allow_html=True)

        st.markdown("<div class='sec' style='margin-top:1.2rem'>Benchmark Comparison</div>",
                    unsafe_allow_html=True)
        bm_df = pd.DataFrame({
            "Segment": ["This Customer", "Overall Average",
                        f"{geography} Average",
                        "Inactive Members" if is_active_member == 0 else "Active Members"],
            "Churn Rate": [
                churn_prob,
                bench["overall_churn"],
                bench[f"{geography.lower()}_churn"],
                0.269 if is_active_member == 0 else 0.143
            ]
        })
        fig_bm = px.bar(
            bm_df, x="Churn Rate", y="Segment", orientation="h",
            color="Churn Rate",
            color_continuous_scale=[[0,"#27AE60"],[0.5,AMBER],[1,RED]],
            range_color=[0,1],
            text=bm_df["Churn Rate"].map(lambda x: f"{x:.1%}"),
        )
        fig_bm.update_traces(textposition="outside", textfont_size=12)
        fig_bm.update_layout(
            height=220, showlegend=False, coloraxis_showscale=False,
            margin=dict(t=10,b=10,l=10,r=60),
            xaxis=dict(tickformat=".0%", range=[0,1.15], showgrid=True, gridcolor="#EEE"),
            yaxis=dict(showgrid=False),
            paper_bgcolor="white", plot_bgcolor="white"
        )
        st.plotly_chart(fig_bm, use_container_width=True)

    # ── Feature Importance ────────────────────────────────────────────────────
    st.markdown("<hr class='divider'>", unsafe_allow_html=True)
    st.markdown("<div class='sec'>Top Churn Drivers  —  Live from Model (not hardcoded)</div>",
                unsafe_allow_html=True)

    top_n   = st.slider("Show top N features", 5, 15, 10, key="fi_n")
    fi_plot = fi_df.head(top_n).sort_values("Importance")

    bar_colors = []
    for f in fi_plot["Feature"]:
        if any(k in f for k in ["Age","OlderInactive"]) and (age > 40 or (age > 40 and is_active_member == 0)):
            bar_colors.append(RED)
        elif "NumOfProducts" in f and num_of_products >= 3:
            bar_colors.append(RED)
        elif "ProductRisk" in f and num_of_products >= 3:
            bar_colors.append(RED)
        elif "Germany" in f and geography == "Germany":
            bar_colors.append(AMBER)
        elif "IsActiveMember" in f and is_active_member == 0:
            bar_colors.append(AMBER)
        else:
            bar_colors.append(TEAL)

    fig_fi = px.bar(
        fi_plot, x="Importance", y="Feature", orientation="h",
        text=fi_plot["Importance"].map(lambda x: f"{x:.3f}"),
    )
    fig_fi.update_traces(textposition="outside", textfont_size=11,
                         marker_color=bar_colors)
    fig_fi.update_layout(
        height=380, showlegend=False,
        margin=dict(t=10,b=10,l=10,r=70),
        xaxis=dict(showgrid=True, gridcolor="#EEE", title="Importance Score"),
        yaxis=dict(showgrid=False, title=""),
        paper_bgcolor="white", plot_bgcolor="white"
    )
    st.plotly_chart(fig_fi, use_container_width=True)
    st.markdown(
        "<p style='font-size:.8rem;color:#888'>"
        "🔴 Red = active risk signal for this profile  "
        "🟠 Amber = moderate signal  🔵 Teal = neutral</p>",
        unsafe_allow_html=True
    )


# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — DATA EXPLORER
# ══════════════════════════════════════════════════════════════════════════════
with tab2:
    st.markdown("<div class='sec'>Interactive Dataset Explorer</div>", unsafe_allow_html=True)

    f1, f2, f3, f4 = st.columns(4)
    with f1:
        geo_f  = st.multiselect("Geography", ["France","Germany","Spain"],
                                default=["France","Germany","Spain"])
    with f2:
        gen_f  = st.multiselect("Gender", ["Male","Female"], default=["Male","Female"])
    with f3:
        age_r  = st.slider("Age Range", 18, 92, (18,92))
    with f4:
        prod_f = st.multiselect("Products", [1,2,3,4], default=[1,2,3,4])

    fdf = df_full[
        df_full["Geography"].isin(geo_f) &
        df_full["Gender"].isin(gen_f) &
        df_full["Age"].between(*age_r) &
        df_full["NumOfProducts"].isin(prod_f)
    ]
    total  = len(fdf)
    churns = int(fdf["Exited"].sum())
    rate   = churns / total if total > 0 else 0

    m1, m2, m3 = st.columns(3)
    m1.metric("Customers in Filter", f"{total:,}")
    m2.metric("Churned",             f"{churns:,}")
    m3.metric("Churn Rate",          f"{rate:.1%}")

    st.markdown("<hr class='divider'>", unsafe_allow_html=True)

    c1, c2 = st.columns(2)

    with c1:
        st.markdown("<div class='sec'>Churn by Geography & Activity</div>", unsafe_allow_html=True)
        geo_act = fdf.groupby(["Geography","IsActiveMember"])["Exited"].mean().reset_index()
        geo_act["Status"] = geo_act["IsActiveMember"].map({1:"Active",0:"Inactive"})
        fig = px.bar(geo_act, x="Geography", y="Exited", color="Status", barmode="group",
                     color_discrete_map={"Active":TEAL,"Inactive":RED},
                     labels={"Exited":"Churn Rate"},
                     text=geo_act["Exited"].map(lambda x: f"{x:.1%}"))
        fig.update_traces(textposition="outside")
        fig.update_layout(height=320, margin=dict(t=20,b=20), yaxis_tickformat=".0%",
                          paper_bgcolor="white", plot_bgcolor="white",
                          yaxis_showgrid=True, yaxis_gridcolor="#EEE")
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        st.markdown("<div class='sec'>The Product Paradox ⚠️</div>", unsafe_allow_html=True)
        prod_churn = fdf.groupby("NumOfProducts")["Exited"].mean().reset_index()
        fig = px.bar(prod_churn, x="NumOfProducts", y="Exited",
                     color="NumOfProducts",
                     color_discrete_map={1:TEAL,2:"#27AE60",3:AMBER,4:RED},
                     labels={"Exited":"Churn Rate","NumOfProducts":"No. of Products"},
                     text=prod_churn["Exited"].map(lambda x: f"{x:.1%}"))
        fig.update_traces(textposition="outside")
        fig.update_layout(height=320, margin=dict(t=20,b=20), yaxis_tickformat=".0%",
                          showlegend=False, paper_bgcolor="white", plot_bgcolor="white",
                          yaxis_showgrid=True, yaxis_gridcolor="#EEE")
        st.plotly_chart(fig, use_container_width=True)
        st.markdown(
            "<div class='ibox ibox-paradox'>"
            "⚠️ <b>The Product Paradox:</b> 3–4 product customers churn at 83–100%. "
            "More products = complexity, not loyalty."
            "</div>", unsafe_allow_html=True
        )

    c3, c4 = st.columns(2)

    with c3:
        st.markdown("<div class='sec'>Age Distribution by Churn Status</div>", unsafe_allow_html=True)
        fig = px.histogram(fdf, x="Age", color="Exited",
                           color_discrete_map={0:TEAL, 1:RED},
                           barmode="overlay", nbins=30, opacity=0.72,
                           labels={"Exited":"Churned"})
        fig.update_layout(height=300, margin=dict(t=20,b=20),
                          paper_bgcolor="white", plot_bgcolor="white",
                          legend=dict(title="Churned",y=0.95),
                          yaxis_showgrid=True, yaxis_gridcolor="#EEE")
        st.plotly_chart(fig, use_container_width=True)

    with c4:
        st.markdown("<div class='sec'>Balance vs Salary — Churn Scatter</div>", unsafe_allow_html=True)
        sample = fdf.sample(min(1000, len(fdf)), random_state=42)
        fig = px.scatter(sample, x="EstimatedSalary", y="Balance",
                         color=sample["Exited"].map({0:"Retained",1:"Churned"}),
                         color_discrete_map={"Retained":TEAL,"Churned":RED},
                         opacity=0.55,
                         labels={"EstimatedSalary":"Estimated Salary (€)","Balance":"Balance (€)"})
        fig.update_layout(height=300, margin=dict(t=20,b=20),
                          paper_bgcolor="white", plot_bgcolor="white", legend_title="")
        st.plotly_chart(fig, use_container_width=True)

    # ── What-If Simulator ─────────────────────────────────────────────────────
    st.markdown("<hr class='divider'>", unsafe_allow_html=True)
    st.markdown("<div class='sec'>🔬  What-If Simulator</div>", unsafe_allow_html=True)
    st.markdown(
        "<p style='font-size:.85rem;color:#555'>"
        "Pick a variable and see how changing it alone moves the churn probability for the current profile.</p>",
        unsafe_allow_html=True
    )

    sim_var = st.selectbox(
        "Variable to simulate",
        ["Age","NumOfProducts","Balance","CreditScore","Tenure"]
    )
    sim_ranges = {
        "Age":           np.arange(18, 93, 2),
        "NumOfProducts": np.array([1,2,3,4]),
        "Balance":       np.linspace(0, 250000, 40),
        "CreditScore":   np.arange(350, 851, 20),
        "Tenure":        np.arange(0, 11, 1),
    }
    sim_kwarg_map = {
        "Age":"age","NumOfProducts":"num_products","Balance":"balance",
        "CreditScore":"credit_score","Tenure":"tenure"
    }

    sim_probs = []
    for val in sim_ranges[sim_var]:
        kwargs = dict(
            credit_score=credit_score, geography=geography, gender=gender,
            age=age, tenure=tenure, balance=balance,
            num_products=num_of_products, has_cc=has_cr_card,
            is_active=is_active_member, salary=estimated_salary
        )
        kwargs[sim_kwarg_map[sim_var]] = val
        sim_probs.append(predict_single(**kwargs))

    current_val = {"Age":age,"NumOfProducts":num_of_products,"Balance":balance,
                   "CreditScore":credit_score,"Tenure":tenure}[sim_var]

    sim_df = pd.DataFrame({sim_var: sim_ranges[sim_var], "Churn Probability": sim_probs})
    fig_sim = px.line(sim_df, x=sim_var, y="Churn Probability",
                      line_shape="spline", color_discrete_sequence=[TEAL])
    fig_sim.add_hline(y=0.5, line_dash="dash", line_color=RED,
                      annotation_text="Decision boundary (50%)",
                      annotation_position="right")
    fig_sim.add_vline(x=current_val, line_dash="dot", line_color=NAVY,
                      annotation_text=f"Current: {current_val}",
                      annotation_position="top right")
    fig_sim.update_layout(
        height=300, margin=dict(t=20,b=20),
        yaxis=dict(tickformat=".0%", range=[0,1], showgrid=True, gridcolor="#EEE"),
        paper_bgcolor="white", plot_bgcolor="white"
    )
    st.plotly_chart(fig_sim, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 — MODEL PERFORMANCE
# ══════════════════════════════════════════════════════════════════════════════
with tab3:
    st.markdown("<div class='sec'>Model Validation — Test Set (2,000 customers, unseen during training)</div>",
                unsafe_allow_html=True)

    tn, fp, fn, tp = cm.ravel()
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1_score  = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

    p1, p2, p3, p4, p5 = st.columns(5)
    p1.metric("AUC-ROC",   f"{auc:.4f}")
    p2.metric("Accuracy",  f"{acc:.2%}")
    p3.metric("Precision", f"{precision:.2%}")
    p4.metric("Recall",    f"{recall:.2%}")
    p5.metric("F1-Score",  f"{f1_score:.2%}")

    st.markdown("<hr class='divider'>", unsafe_allow_html=True)

    col_roc, col_cm = st.columns(2)

    with col_roc:
        st.markdown("<div class='sec'>ROC Curve</div>", unsafe_allow_html=True)
        fig_roc = go.Figure()
        fig_roc.add_trace(go.Scatter(
            x=fpr, y=tpr, mode="lines",
            name=f"GBM  (AUC = {auc:.4f})",
            line=dict(color=TEAL, width=2.5)
        ))
        fig_roc.add_trace(go.Scatter(
            x=[0,1], y=[0,1], mode="lines", name="Random",
            line=dict(color="#CCC", dash="dash", width=1.5)
        ))
        fig_roc.update_layout(
            height=360, margin=dict(t=20,b=40,l=40,r=20),
            xaxis=dict(title="False Positive Rate", showgrid=True, gridcolor="#EEE"),
            yaxis=dict(title="True Positive Rate",  showgrid=True, gridcolor="#EEE"),
            legend=dict(x=0.55, y=0.08),
            paper_bgcolor="white", plot_bgcolor="white"
        )
        fig_roc.add_annotation(
            x=0.65, y=0.38,
            text=f"<b>AUC = {auc:.4f}</b>",
            showarrow=False, font=dict(size=14, color=NAVY)
        )
        st.plotly_chart(fig_roc, use_container_width=True)

    with col_cm:
        st.markdown("<div class='sec'>Confusion Matrix</div>", unsafe_allow_html=True)
        fig_cm = px.imshow(
            cm, text_auto=True,
            x=["Predicted: Retain","Predicted: Churn"],
            y=["Actual: Retain","Actual: Churn"],
            color_continuous_scale=[[0,"#EAF4FB"],[1,NAVY]],
            aspect="auto"
        )
        fig_cm.update_traces(textfont_size=20)
        fig_cm.update_layout(
            height=360, margin=dict(t=30,b=40,l=80,r=20),
            coloraxis_showscale=False,
            paper_bgcolor="white"
        )
        st.plotly_chart(fig_cm, use_container_width=True)
        st.markdown(f"""
        <div class='ibox ibox-info'>
          ✅ <b>True Negatives</b> (correctly predicted retain): <b>{tn:,}</b><br>
          ✅ <b>True Positives</b> (correctly predicted churn):  <b>{tp:,}</b><br>
          ⚠️ <b>False Positives</b> (predicted churn, stayed): <b>{fp:,}</b><br>
          ⚠️ <b>False Negatives</b> (predicted retain, left):  <b>{fn:,}</b>
        </div>""", unsafe_allow_html=True)

    # Probability distribution
    st.markdown("<hr class='divider'>", unsafe_allow_html=True)
    st.markdown("<div class='sec'>Predicted Probability Distribution — Test Set</div>",
                unsafe_allow_html=True)

    fig_dist = px.histogram(
        test_probs_df, x="Probability",
        color=test_probs_df["Actual"].map({0:"Retained",1:"Churned"}),
        color_discrete_map={"Retained":TEAL,"Churned":RED},
        barmode="overlay", nbins=40, opacity=0.72,
        labels={"Probability":"Predicted Churn Probability","color":"Actual Outcome"}
    )
    fig_dist.add_vline(x=0.5, line_dash="dash", line_color=NAVY,
                       annotation_text="Decision Boundary  (50%)")
    fig_dist.update_layout(
        height=300, margin=dict(t=20,b=20),
        paper_bgcolor="white", plot_bgcolor="white",
        xaxis_tickformat=".0%", legend_title="",
        yaxis_showgrid=True, yaxis_gridcolor="#EEE"
    )
    st.plotly_chart(fig_dist, use_container_width=True)
    st.markdown(
        "<p style='font-size:.82rem;color:#888'>"
        "Well-separated distributions = strong model discrimination. "
        "Ideal: retained customers cluster near 0%, churned near 100%.</p>",
        unsafe_allow_html=True
    )


# ══════════════════════════════════════════════════════════════════════════════
# TAB 4 — RETENTION PLAYBOOK
# ══════════════════════════════════════════════════════════════════════════════
with tab4:
    st.markdown("<div class='sec'>Retention Playbook — What To Do With This Score</div>",
                unsafe_allow_html=True)

    st.markdown("#### For This Specific Customer Profile")

    if churn_prob > 0.75:
        st.markdown(f"""
        <div class='ibox ibox-danger'>
          <b>🔴 Critical Risk — Immediate Intervention Required</b><br><br>
          Churn probability: <b>{churn_prob:.1%}</b>. Every day without action increases loss likelihood.<br><br>
          <b>Recommended actions:</b><br>
          • Assign to a senior relationship manager today<br>
          • Offer a personalised retention package (fee waiver, rate upgrade, or product simplification)<br>
          • Schedule a direct call within 48 hours — do not rely on digital outreach alone<br>
          • {"Review product portfolio — " + str(num_of_products) + " products may signal complexity overload; consider consolidation" if num_of_products >= 3 else "Review engagement history and identify last meaningful interaction"}
        </div>""", unsafe_allow_html=True)

    elif churn_prob > 0.50:
        st.markdown(f"""
        <div class='ibox ibox-warning'>
          <b>🟠 High Risk — Proactive Outreach Needed</b><br><br>
          Churn probability: <b>{churn_prob:.1%}</b> — above the decision threshold.<br><br>
          <b>Recommended actions:</b><br>
          • Trigger an automated re-engagement sequence this week<br>
          • Offer a relevant product upgrade or loyalty reward<br>
          • {"Germany-specific retention programme recommended — regional churn is nearly 2× the baseline" if geography=="Germany" else "Inactive customer — engagement incentive (cashback, rate offer) typically effective"}<br>
          • Flag for follow-up in 14 days if no engagement detected
        </div>""", unsafe_allow_html=True)

    elif churn_prob > 0.30:
        st.markdown(f"""
        <div class='ibox ibox-warning'>
          <b>🟡 Moderate Risk — Monitor Closely</b><br><br>
          Churn probability: <b>{churn_prob:.1%}</b> — below threshold but above baseline average of {bench['overall_churn']:.1%}.<br><br>
          <b>Recommended actions:</b><br>
          • Add to monthly relationship health monitoring list<br>
          • Send satisfaction survey in the next 30 days<br>
          • Ensure enrolment in loyalty programme<br>
          • No immediate escalation — standard cadence applies
        </div>""", unsafe_allow_html=True)

    else:
        st.markdown(f"""
        <div class='ibox ibox-success'>
          <b>🟢 Low Risk — Stable Customer</b><br><br>
          Churn probability: <b>{churn_prob:.1%}</b> — well below the {bench['overall_churn']:.1%} dataset average.<br><br>
          <b>Recommended actions:</b><br>
          • Maintain standard relationship management cadence<br>
          • Good candidate for cross-sell — low churn risk = high receptivity<br>
          • Use as a benchmark profile for identifying healthy customer attributes<br>
          • No retention spend required at this stage
        </div>""", unsafe_allow_html=True)

    st.markdown("<hr class='divider'>", unsafe_allow_html=True)
    st.markdown("#### General Playbook by Risk Tier")

    playbook_df = pd.DataFrame({
        "Risk Tier":    ["🔴 Critical (>75%)", "🟠 High (50–75%)", "🟡 Moderate (30–50%)", "🟢 Low (<30%)"],
        "Priority":     ["Immediate",           "This Week",         "This Month",            "Quarterly"],
        "Action":       [
            "Direct call + personalised retention offer",
            "Automated sequence + loyalty reward",
            "Satisfaction survey + loyalty check",
            "Standard cadence + cross-sell evaluation"
        ],
        "Expected ROI": [
            "High — preventing high-value churn",
            "Medium — early intervention",
            "Low-Medium — preventive",
            "Low — maintenance"
        ],
    })
    st.dataframe(playbook_df, use_container_width=True, hide_index=True)

    st.markdown("<hr class='divider'>", unsafe_allow_html=True)
    st.markdown("#### Key Findings From the Dataset")

    findings = [
        ("paradox", f"<b>The Product Paradox:</b> 3–4 product customers churn at 83–100%. Avoid over-bundling. The sweet spot is 1–2 products."),
        ("danger",  f"<b>Germany Alert:</b> German customers churn at {bench['germany_churn']:.0%} — nearly 2× France/Spain. A dedicated regional retention programme is warranted."),
        ("warning", f"<b>Age + Inactivity:</b> Customers aged 40+ who are inactive churn at {bench['older_inactive_churn']:.0%}. The single most actionable at-risk segment."),
        ("warning", f"<b>Gender Gap:</b> Female customers churn at {bench['female_churn']:.0%} vs {bench['male_churn']:.0%} for males. Gender-specific engagement may narrow this."),
        ("info",    f"<b>Zero Balance ≠ High Risk:</b> Zero-balance customers churn at just 13.8% — below the {bench['overall_churn']:.0%} average. Balance is not the primary churn driver."),
    ]
    for style, text in findings:
        st.markdown(f"<div class='ibox ibox-{style}'>{text}</div>", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# FOOTER
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("<hr class='divider'>", unsafe_allow_html=True)
st.markdown(f"""
<div style='text-align:center;font-size:.78rem;color:#888;padding:.4rem 0'>
  ChurnGuard Analytics  •  Gradient Boosting + Streamlit  •
  Arvind K  |  PES University, Bengaluru  •
  <span style='color:{TEAL}'>AUC-ROC: {auc:.4f}</span>  •
  <span style='color:{TEAL}'>Accuracy: {acc:.1%}</span>
</div>
""", unsafe_allow_html=True)
