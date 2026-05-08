"""
app.py
======
Phase 4: Interactive Streamlit dashboard for the PSX AI Quality Filter.

Run with:  streamlit run app.py
"""

import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ==============================================================================
# PAGE CONFIG
# ==============================================================================

st.set_page_config(
    page_title="PSX ML ROIC Analysis & Forecast",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── THEME TOGGLE ─────────────────────────────────────────────────────────────
col_toggle1, col_toggle2 = st.columns([5, 1])
with col_toggle2:
    dark_mode = st.toggle("🌙 Dark Mode", value=True)

theme_template = "plotly_dark" if dark_mode else "plotly_white"

# ==============================================================================
# CUSTOM CSS
# ==============================================================================

if dark_mode:
    bg_color = "#0e1117"
    text_color = "#fafafa"
    header_bg = "linear-gradient(135deg, #0f0c29 0%, #302b63 50%, #24243e 100%)"
    header_title = "linear-gradient(90deg, #f8f8f8, #a78bfa)"
    header_p = "#c4b5fd"
    card_bg = "linear-gradient(135deg, #1e1b4b 0%, #312e81 100%)"
    card_border = "rgba(139,92,246,0.2)"
    card_label = "#c4b5fd"
    tab_bg = "#1e1b4b"
    tab_color = "#c4b5fd"
    tab_sel_bg = "#4c1d95"
    tab_sel_color = "white"
else:
    bg_color = "#ffffff"
    text_color = "#0f172a"
    # Keep tiles dark even in light mode for the premium aesthetic
    header_bg = "linear-gradient(135deg, #0f0c29 0%, #302b63 50%, #24243e 100%)"
    header_title = "linear-gradient(90deg, #f8f8f8, #a78bfa)"
    header_p = "#c4b5fd"
    card_bg = "linear-gradient(135deg, #1e1b4b 0%, #312e81 100%)"
    card_border = "rgba(139,92,246,0.2)"
    card_label = "#c4b5fd"
    # Tabs stay light
    tab_bg = "#f1f5f9"
    tab_color = "#64748b"
    tab_sel_bg = "#6366f1"
    tab_sel_color = "white"

st.markdown(f"""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    
    /* Aggressively force background and text colors to override native Streamlit themes */
    .stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"], [data-testid="stToolbar"] {{
        background-color: {bg_color} !important;
        color: {text_color} !important;
    }}
    
    html, body, [class*="css"] {{
        font-family: 'Inter', sans-serif;
    }}
    
    .main-header {{
        background: {header_bg};
        padding: 2rem 2.5rem;
        border-radius: 16px;
        margin-bottom: 1.5rem;
        color: #fafafa !important;
        box-shadow: 0 8px 32px rgba(0,0,0,0.1);
    }}
    .main-header h1 {{
        font-size: 2.2rem;
        font-weight: 700;
        margin: 0;
        background: {header_title};
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }}
    .main-header p {{
        color: {header_p} !important;
        margin: 0.5rem 0 0 0;
        font-size: 1rem;
    }}
    
    .metric-card {{
        background: {card_bg};
        padding: 1.25rem 1.5rem;
        border-radius: 12px;
        color: #fafafa !important;
        text-align: center;
        box-shadow: 0 4px 16px rgba(0,0,0,0.05);
        border: 1px solid {card_border};
    }}
    .metric-card .value {{
        font-size: 2rem;
        font-weight: 700;
        color: #a78bfa;
    }}
    .metric-card .label {{
        font-size: 0.85rem;
        color: {card_label};
        margin-top: 0.25rem;
    }}
    
    .compounder-badge {{
        background: linear-gradient(135deg, #059669, #10b981);
        color: white;
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 0.8rem;
        font-weight: 600;
    }}
    .valuetrap-badge {{
        background: linear-gradient(135deg, #dc2626, #ef4444);
        color: white;
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 0.8rem;
        font-weight: 600;
    }}
    
    .stTabs [data-baseweb="tab-list"] {{
        gap: 8px;
    }}
    .stTabs [data-baseweb="tab"] {{
        background-color: {tab_bg};
        color: {tab_color};
        border-radius: 8px;
        padding: 8px 16px;
    }}
    .stTabs [aria-selected="true"] {{
        background-color: {tab_sel_bg};
        color: {tab_sel_color};
    }}
    
    /* Adapt Streamlit native markdown to current text color */
    .stMarkdown, p, span, label, .stRadio, .stSelectbox {{
        color: {text_color} !important;
    }}
</style>
""", unsafe_allow_html=True)


# ==============================================================================
# DATA LOADING
# ==============================================================================

@st.cache_data
def load_data():
    predictions = pd.read_csv("predictions.csv")
    shap_data = pd.read_csv("shap_explanations.csv")
    walk_forward = pd.read_csv("walk_forward_results.csv")
    model_ready = pd.read_csv("model_ready_data(clean).csv")
    ml_full = pd.read_csv("ml_dataset.csv")
    forecasts_2024 = pd.read_csv("forecasts_2024.csv")
    return predictions, shap_data, walk_forward, model_ready, ml_full, forecasts_2024


try:
    predictions, shap_data, walk_forward, model_ready, ml_full, forecasts_2024 = load_data()
except FileNotFoundError as e:
    st.error(f"Missing data file: {e}. Please run pipeline.py, train_model.py, and explain_model.py first.")
    st.stop()


# ==============================================================================
# HEADER
# ==============================================================================

st.markdown("""
<div class="main-header">
    <h1>PSX ML ROIC Analysis & Forecast</h1>
</div>
""", unsafe_allow_html=True)


# ==============================================================================
# SIDEBAR
# ==============================================================================

with st.sidebar:
    st.markdown("### 🎯 Filters")
    
    all_sectors = sorted(predictions["Sector"].unique())
    selected_sectors = st.multiselect(
        "Sectors",
        options=all_sectors,
        default=all_sectors,
    )
    
    all_years = sorted(predictions["Year"].unique())
    year_range = st.select_slider(
        "Year Range",
        options=all_years,
        value=(min(all_years), max(all_years)),
    )
    
    classification_filter = st.radio(
        "Classification",
        options=["All", "Compounders Only", "Value Traps Only"],
        index=0,
    )
    
    st.markdown("---")
    st.markdown("### 📋 About")
    st.markdown("""
    This dashboard uses **Machine Learning** to predict future value creation 
    for PSX-listed companies.
    
    - **Compounder**: Predicted ROIC > Cost of Capital (KIBOR)
    - **Value Trap**: Predicted ROIC < Cost of Capital (KIBOR)
    """)

# Apply filters
df_filtered = predictions[
    (predictions["Sector"].isin(selected_sectors)) &
    (predictions["Year"] >= year_range[0]) &
    (predictions["Year"] <= year_range[1])
].copy()

if classification_filter == "Compounders Only":
    df_filtered = df_filtered[df_filtered["Classification"] == "Compounder"]
elif classification_filter == "Value Traps Only":
    df_filtered = df_filtered[df_filtered["Classification"] == "Value Trap"]




# ==============================================================================
# TABS
# ==============================================================================

tab1, tab2, tab3, tab5 = st.tabs([
    "📊 Sector Overview",
    "🔍 Company Drill-Down",
    "📋 Predictions Table",
    "🧠 Feature Importance",
])

# ── Tab 1: Sector Overview ───────────────────────────────────────────────────
with tab1:
    st.markdown("### Compounders vs Value Traps by Sector")
    
    sector_counts = (
        df_filtered.groupby(["Sector", "Classification"])
        .size()
        .reset_index(name="Count")
    )
    
    fig = px.bar(
        sector_counts,
        x="Sector",
        y="Count",
        color="Classification",
        color_discrete_map={"Compounder": "#34d399", "Value Trap": "#f87171"},
        barmode="group",
        template=theme_template,
    )
    fig.update_layout(
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter", color=text_color),
        xaxis_tickangle=-45,
        height=500,
        margin=dict(t=30, b=100),
    )
    st.plotly_chart(fig, width="stretch")
    
    # Year-over-year trend
    st.markdown("### Classification Trend Over Time")
    yearly = (
        df_filtered.groupby(["Year", "Classification"])
        .size()
        .reset_index(name="Count")
    )
    fig2 = px.area(
        yearly,
        x="Year",
        y="Count",
        color="Classification",
        color_discrete_map={"Compounder": "#34d399", "Value Trap": "#f87171"},
        template=theme_template,
    )
    fig2.update_layout(
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter", color=text_color),
        height=400,
    )
    st.plotly_chart(fig2, width="stretch")


# ── Tab 2: Company Drill-Down ────────────────────────────────────────────────
with tab2:
    st.markdown("### Company Analysis")
    
    companies = sorted(df_filtered["Company"].unique())
    selected_company = st.selectbox("Select a Company", companies)
    
    if selected_company:
        comp_data = model_ready[model_ready["Company"] == selected_company].sort_values("Year")
        comp_pred = df_filtered[df_filtered["Company"] == selected_company].sort_values("Year")
        comp_shap = shap_data[shap_data["Company"] == selected_company].sort_values("Year")
        
        if len(comp_data) > 0:
            col_a, col_b = st.columns(2)
            
            with col_a:
                st.markdown("#### ROIC & Economic Spread Over Time")
                fig3 = make_subplots(specs=[[{"secondary_y": True}]])
                fig3.add_trace(
                    go.Scatter(x=comp_data["Year"], y=comp_data["ROIC"],
                               name="ROIC", line=dict(color="#a78bfa", width=3)),
                    secondary_y=False,
                )
                fig3.add_trace(
                    go.Scatter(x=comp_data["Year"], y=comp_data["Economic_Spread"],
                               name="Economic Spread", line=dict(color="#34d399", width=3)),
                    secondary_y=False,
                )
                fig3.add_trace(
                    go.Scatter(x=comp_data["Year"], y=comp_data["KIBOR"],
                               name="KIBOR (Cost of Capital)", line=dict(color="#f87171", width=2, dash="dash")),
                    secondary_y=False,
                )
                fig3.add_hline(y=0, line_dash="dot", line_color="gray", opacity=0.5)
                fig3.update_layout(
                    template=theme_template,
                    plot_bgcolor="rgba(0,0,0,0)",
                    paper_bgcolor="rgba(0,0,0,0)",
                    height=400,
                    font=dict(family="Inter"),
                )
                st.plotly_chart(fig3, width="stretch")
            
            with col_b:
                st.markdown("#### SHAP Feature Drivers (Latest Year)")
                if len(comp_shap) > 0:
                    latest = comp_shap.iloc[-1]
                    shap_features = [
                        "SHAP_NOPAT_Margin", "SHAP_Asset_Turnover",
                        "SHAP_NOPAT_Margin_Z", "SHAP_Asset_Turnover_Z",
                        "SHAP_ROIC", "SHAP_Economic_Spread", "SHAP_KIBOR",
                    ]
                    available_shap = [f for f in shap_features if f in latest.index]
                    shap_vals = [latest[f] for f in available_shap]
                    feat_names = [f.replace("SHAP_", "") for f in available_shap]
                    
                    colors = ["#34d399" if v > 0 else "#f87171" for v in shap_vals]
                    
                    fig4 = go.Figure(go.Bar(
                        x=shap_vals,
                        y=feat_names,
                        orientation="h",
                        marker_color=colors,
                    ))
                    fig4.update_layout(
                        template=theme_template,
                        plot_bgcolor="rgba(0,0,0,0)",
                        paper_bgcolor="rgba(0,0,0,0)",
                        height=400,
                        font=dict(family="Inter"),
                        xaxis_title="SHAP Value (impact on prediction)",
                    )
                    st.plotly_chart(fig4, width="stretch")
            
            # Company details table
            st.markdown("#### Historical Data")
            display_cols = ["Year", "ROIC", "KIBOR", "Economic_Spread",
                           "NOPAT_Margin", "Asset_Turnover"]
            available_display = [c for c in display_cols if c in comp_data.columns]
            st.dataframe(
                comp_data[available_display].style.format({
                    c: "{:.4f}" for c in available_display if c != "Year"
                }),
                width="stretch",
                hide_index=True,
            )


# ── Tab 3: Predictions & 2024 Forecast ──────────────────────────────────────
with tab3:
    st.markdown("### 2024 Forecast & Company Analysis")

    # ── Company Selector ─────────────────────────────────────────────────
    forecast_companies = sorted(forecasts_2024["Company"].unique())
    selected_pred_company = st.selectbox(
        "Select a Company to Forecast",
        options=["-- Show All Companies --"] + forecast_companies,
        key="pred_company_select",
    )

    if selected_pred_company != "-- Show All Companies --":
        # Historical data (all years)
        hist_data = ml_full[ml_full["Company"] == selected_pred_company].sort_values("Year")
        # 2024 forecast
        fc_row = forecasts_2024[forecasts_2024["Company"] == selected_pred_company]
        # SHAP data
        pc_shap = shap_data[shap_data["Company"] == selected_pred_company].sort_values("Year")

        if len(fc_row) > 0:
            fc = fc_row.iloc[0]
            classification = fc["Classification_2024"]
            badge_class = "compounder-badge" if classification == "Compounder" else "valuetrap-badge"

            st.markdown(f'#### {selected_pred_company} &nbsp; <span class="{badge_class}">{classification}</span>',
                        unsafe_allow_html=True)

            # ── 2024 Forecast Summary Cards ──────────────────────────
            st.markdown("##### 2024 Forecasted Values")
            fc_c1, fc_c2, fc_c3 = st.columns(3)
            with fc_c1:
                xgb_spread = fc["Pred_Spread_XGB_2024"]
                color = "#34d399" if xgb_spread > 0 else "#f87171"
                st.markdown(f"""<div class="metric-card">
                    <div class="value" style="color: {color};">{xgb_spread * 100:.2f}%</div>
                    <div class="label">XGBoost Spread</div>
                </div>""", unsafe_allow_html=True)
            with fc_c2:
                rf_spread = fc["Pred_Spread_RF_2024"]
                color = "#34d399" if rf_spread > 0 else "#f87171"
                st.markdown(f"""<div class="metric-card">
                    <div class="value" style="color: {color};">{rf_spread * 100:.2f}%</div>
                    <div class="label">Random Forest Spread</div>
                </div>""", unsafe_allow_html=True)
            with fc_c3:
                avg_roic = (fc["Pred_ROIC_XGB_2024"] + fc["Pred_ROIC_RF_2024"]) / 2
                st.markdown(f"""<div class="metric-card">
                    <div class="value" style="color: #a78bfa;">{avg_roic * 100:.2f}%</div>
                    <div class="label">Avg Predicted ROIC</div>
                </div>""", unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)

            # ── Historical Trend + 2024 Forecast Chart ───────────────
            col_chart1, col_chart2 = st.columns(2)

            with col_chart1:
                st.markdown("##### Historical Trend + 2024 Forecast")
                fig_fc = go.Figure()

                # Historical ROIC line
                if len(hist_data) > 0:
                    fig_fc.add_trace(go.Scatter(
                        x=hist_data["Year"], y=hist_data["ROIC"],
                        name="ROIC (Historical)", line=dict(color="#a78bfa", width=2),
                        mode="lines+markers",
                    ))
                    fig_fc.add_trace(go.Scatter(
                        x=hist_data["Year"], y=hist_data["Economic_Spread"],
                        name="Spread (Historical)", line=dict(color="#34d399", width=2),
                        mode="lines+markers",
                    ))
                    fig_fc.add_trace(go.Scatter(
                        x=hist_data["Year"], y=hist_data["KIBOR"],
                        name="KIBOR", line=dict(color="#f87171", width=1.5, dash="dash"),
                        mode="lines",
                    ))

                # 2024 forecast points (large star markers)
                fig_fc.add_trace(go.Scatter(
                    x=[2024], y=[avg_roic],
                    name="ROIC (2024 Forecast)",
                    mode="markers",
                    marker=dict(size=16, color="#a78bfa", symbol="star", line=dict(width=2, color="white")),
                ))
                fig_fc.add_trace(go.Scatter(
                    x=[2024], y=[fc["Avg_Pred_Spread_2024"]],
                    name="Spread (2024 Forecast)",
                    mode="markers",
                    marker=dict(size=16, color="#34d399", symbol="star", line=dict(width=2, color="white")),
                ))

                fig_fc.add_hline(y=0, line_dash="dot", line_color="gray", opacity=0.4)
                fig_fc.add_vrect(x0=2023.5, x1=2024.5, fillcolor="rgba(167,139,250,0.1)",
                                 line_width=0, annotation_text="Forecast",
                                 annotation_position="top")
                fig_fc.update_layout(
                    template=theme_template,
                    plot_bgcolor="rgba(0,0,0,0)",
                    paper_bgcolor="rgba(0,0,0,0)",
                    height=420,
                    font=dict(family="Inter"),
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                )
                st.plotly_chart(fig_fc, width="stretch")

            with col_chart2:
                st.markdown("##### Why This Forecast? (SHAP Drivers)")
                if len(pc_shap) > 0:
                    latest_s = pc_shap.iloc[-1]
                    shap_feat_list = [
                        "SHAP_NOPAT_Margin", "SHAP_Asset_Turnover",
                        "SHAP_NOPAT_Margin_Z", "SHAP_Asset_Turnover_Z",
                        "SHAP_ROIC", "SHAP_Economic_Spread", "SHAP_KIBOR",
                    ]
                    avail_s = [f for f in shap_feat_list if f in latest_s.index]
                    s_vals = [latest_s[f] for f in avail_s]
                    s_names = [f.replace("SHAP_", "") for f in avail_s]
                    s_colors = ["#34d399" if v > 0 else "#f87171" for v in s_vals]

                    fig_shap = go.Figure(go.Bar(
                        x=s_vals, y=s_names, orientation="h", marker_color=s_colors,
                    ))
                    fig_shap.update_layout(
                        template=theme_template,
                        plot_bgcolor="rgba(0,0,0,0)",
                        paper_bgcolor="rgba(0,0,0,0)",
                        height=420,
                        font=dict(family="Inter"),
                        xaxis_title="SHAP Value (pushes prediction up/down)",
                    )
                    st.plotly_chart(fig_shap, width="stretch")
                    st.caption("Green bars push the forecast toward **Compounder**. "
                               "Red bars push toward **Value Trap**.")
                else:
                    st.info("No SHAP data available for this company.")

            # ── Model Accuracy Comparison ────────────────────────────
            st.markdown("##### Model Accuracy (tested on historical data)")

            pc_pred = predictions[predictions["Company"] == selected_pred_company]
            if len(pc_pred) > 0 and "Target_Economic_Spread_t1" in pc_pred.columns:
                pc_with_actual = pc_pred.dropna(subset=["Target_Economic_Spread_t1"])
                if len(pc_with_actual) > 0:
                    actual_vals = pc_with_actual["Target_Economic_Spread_t1"].values
                    xgb_vals = pc_with_actual["Pred_Spread_XGBoost"].values
                    rf_vals = pc_with_actual["Pred_Spread_RF"].values

                    # Direction Accuracy: did the model correctly predict
                    # Compounder (spread > 0) vs Value Trap (spread <= 0)?
                    xgb_acc = ((actual_vals > 0) == (xgb_vals > 0)).mean() * 100
                    rf_acc = ((actual_vals > 0) == (rf_vals > 0)).mean() * 100

                    col_a1, col_a2 = st.columns(2)
                    with col_a1:
                        st.markdown(f"""<div class="metric-card" style="border-left: 4px solid #a78bfa;">
                            <div class="value" style="color: #a78bfa;">{xgb_acc:.1f}%</div>
                            <div class="label">XGBoost Accuracy</div>
                        </div>""", unsafe_allow_html=True)
                    with col_a2:
                        st.markdown(f"""<div class="metric-card" style="border-left: 4px solid #34d399;">
                            <div class="value" style="color: #34d399;">{rf_acc:.1f}%</div>
                            <div class="label">Random Forest Accuracy</div>
                        </div>""", unsafe_allow_html=True)
                    st.caption("Accuracy = how often the model correctly classified this company as a Compounder or Value Trap across all historical years.")

        st.markdown("---")

    # ── Full Predictions Table ───────────────────────────────────────────
    st.markdown("### Full Predictions Table")

    display_df = df_filtered[[
        "Ticker", "Company", "Sector", "Year",
        "ROIC", "KIBOR", "Economic_Spread",
        "Pred_Spread_XGBoost", "Pred_Spread_RF",
        "Sustainability_Score", "Classification",
    ]].copy()

    display_df = display_df.sort_values("Sustainability_Score", ascending=False)

    st.dataframe(
        display_df.style.format({
            "ROIC": "{:.4f}",
            "KIBOR": "{:.4f}",
            "Economic_Spread": "{:.4f}",
            "Pred_Spread_XGBoost": "{:.4f}",
            "Pred_Spread_RF": "{:.4f}",
            "Sustainability_Score": "{:.4f}",
        }).apply(
            lambda row: [
                "background-color: rgba(52,211,153,0.15)" if row["Classification"] == "Compounder"
                else "background-color: rgba(248,113,113,0.15)"
            ] * len(row),
            axis=1,
        ),
        width="stretch",
        hide_index=True,
        height=600,
    )

    # Download button
    csv = display_df.to_csv(index=False)
    st.download_button(
        "Download Predictions CSV",
        csv,
        "psx_predictions.csv",
        "text/csv",
    )





# ── Tab 5: Feature Importance ────────────────────────────────────────────────
with tab5:
    st.markdown("### SHAP Feature Importance")
    st.markdown("Which financial metrics drive the AI's predictions the most?")
    
    col_f1, col_f2 = st.columns(2)
    
    with col_f1:
        st.markdown("#### XGBoost SHAP Summary")
        try:
            st.image("shap_xgb_summary.png", width="stretch")
        except Exception:
            st.info("Run explain_model.py to generate SHAP plots.")
    
    with col_f2:
        st.markdown("#### Random Forest SHAP Summary")
        try:
            st.image("shap_rf_summary.png", width="stretch")
        except Exception:
            st.info("Run explain_model.py to generate SHAP plots.")
    
    # Global importance bar chart
    st.markdown("#### Global Feature Importance (Mean |SHAP|)")
    shap_cols = [c for c in shap_data.columns if c.startswith("SHAP_") and c != "SHAP_base_value"]
    if shap_cols:
        mean_abs_shap = shap_data[shap_cols].abs().mean().sort_values(ascending=True)
        feat_names = [c.replace("SHAP_", "") for c in mean_abs_shap.index]
        
        fig7 = go.Figure(go.Bar(
            x=mean_abs_shap.values,
            y=feat_names,
            orientation="h",
            marker_color="#a78bfa",
        ))
        fig7.update_layout(
            template=theme_template,
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            font=dict(family="Inter"),
            height=400,
            xaxis_title="Mean |SHAP Value|",
        )
        st.plotly_chart(fig7, width="stretch")


# ==============================================================================
# FOOTER
# ==============================================================================

st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #6b7280; font-size: 0.85rem;">
    PSX AI Quality Filter | Data: SBP Balance Sheet Analysis (2014-2023) | 
    Models: XGBoost + Random Forest | Built with Streamlit
</div>
""", unsafe_allow_html=True)
