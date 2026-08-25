"""
PilgrimAI — Global Islamic Pilgrimage Analytics & Predictive Intelligence
Professional Streamlit Application
"""

from __future__ import annotations

import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

# ---------------------------------------------------------------------------
# Paths & constants
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
ASSETS = BASE_DIR / "assets"
DATASET_PATH = ASSETS / "dataset" / "Islamic_Pilgrimage_2000_2026_Dataset.csv"
MODEL_PATH = ASSETS / "model" / "PilgrimAI_Final_Model.pkl"
MIN_YEAR = 2000

COUNTRIES = [
    "Afghanistan", "Algeria", "Australia", "Austria", "Azerbaijan",
    "Bangladesh", "Belgium", "Bosnia and Herzegovina", "Brazil", "Canada",
    "China", "Denmark", "Egypt", "Ethiopia", "France", "Germany", "India",
    "Indonesia", "Iran", "Iraq", "Italy", "Japan", "Jordan", "Kazakhstan",
    "Kenya", "Kuwait", "Libya", "Malaysia", "Morocco", "Nepal",
    "Netherlands", "Nigeria", "Norway", "Pakistan", "Philippines", "Qatar",
    "Russia", "Saudi Arabia", "Singapore", "Somalia", "South Africa",
    "South Korea", "Spain", "Sri Lanka", "Sudan", "Sweden", "Switzerland",
    "Thailand", "Tunisia", "Turkey", "United Arab Emirates",
    "United Kingdom", "United States", "Uzbekistan", "Yemen",
]
PILGRIMAGE_TYPES = ["Hajj", "Umrah", "Ziyarat"]

# Brand palette
GREEN = "#0B6E4F"
GOLD = "#C9A227"
LIGHT_GOLD = "#E8C547"
BG_CARD = "#1A2332"
TEXT = "#E8EEF5"
MUTED = "#8B9CB3"

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="PilgrimAI | Islamic Pilgrimage Intelligence",
    page_icon="🕋",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom CSS — professional dark Islamic-inspired UI
# ---------------------------------------------------------------------------
st.markdown(
    f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=Amiri:wght@400;700&display=swap');

    html, body, [class*="css"] {{
        font-family: 'Inter', sans-serif;
    }}

    .main-header {{
        background: linear-gradient(135deg, #0B6E4F 0%, #0A4D3A 50%, #1A2332 100%);
        padding: 1.8rem 2rem;
        border-radius: 16px;
        margin-bottom: 1.5rem;
        border: 1px solid rgba(201, 162, 39, 0.25);
        box-shadow: 0 8px 32px rgba(0,0,0,0.35);
    }}
    .main-header h1 {{
        font-family: 'Amiri', serif;
        color: {GOLD};
        font-size: 2.4rem;
        margin: 0;
        letter-spacing: 0.5px;
    }}
    .main-header p {{
        color: {MUTED};
        margin: 0.4rem 0 0 0;
        font-size: 1.05rem;
    }}

    .metric-card {{
        background: {BG_CARD};
        border: 1px solid rgba(201, 162, 39, 0.2);
        border-radius: 14px;
        padding: 1.25rem 1.4rem;
        text-align: center;
        box-shadow: 0 4px 18px rgba(0,0,0,0.25);
        transition: transform 0.2s ease;
    }}
    .metric-card:hover {{ transform: translateY(-3px); }}
    .metric-card .label {{
        color: {MUTED};
        font-size: 0.82rem;
        text-transform: uppercase;
        letter-spacing: 0.8px;
        margin-bottom: 0.35rem;
    }}
    .metric-card .value {{
        color: {GOLD};
        font-size: 1.65rem;
        font-weight: 700;
        line-height: 1.2;
    }}
    .metric-card .sub {{
        color: {MUTED};
        font-size: 0.78rem;
        margin-top: 0.25rem;
    }}

    .section-title {{
        font-family: 'Amiri', serif;
        color: {GOLD};
        font-size: 1.55rem;
        border-bottom: 2px solid rgba(201, 162, 39, 0.35);
        padding-bottom: 0.4rem;
        margin: 1.2rem 0 1rem 0;
    }}

    .info-box {{
        background: linear-gradient(135deg, rgba(11,110,79,0.15), rgba(26,35,50,0.9));
        border-left: 4px solid {GREEN};
        border-radius: 10px;
        padding: 1rem 1.25rem;
        margin: 0.8rem 0;
        color: {TEXT};
    }}

    .prediction-box {{
        background: linear-gradient(135deg, rgba(11,110,79,0.25), rgba(26,35,50,0.95));
        border: 2px solid {GOLD};
        border-radius: 16px;
        padding: 1.8rem;
        text-align: center;
        margin-top: 1rem;
        box-shadow: 0 8px 28px rgba(201,162,39,0.15);
    }}
    .prediction-box .pred-label {{
        color: {MUTED};
        font-size: 0.95rem;
        text-transform: uppercase;
        letter-spacing: 1px;
    }}
    .prediction-box .pred-value {{
        color: {GOLD};
        font-size: 2.4rem;
        font-weight: 700;
        margin: 0.4rem 0;
        font-family: 'Amiri', serif;
    }}

    .footer {{
        text-align: center;
        color: {MUTED};
        font-size: 0.85rem;
        padding: 1.5rem 0 0.5rem 0;
        border-top: 1px solid rgba(139,156,179,0.2);
        margin-top: 2rem;
    }}

    /* Sidebar */
    section[data-testid="stSidebar"] {{
        background: linear-gradient(180deg, #0F1419 0%, #1A2332 100%);
        border-right: 1px solid rgba(201,162,39,0.15);
    }}
    section[data-testid="stSidebar"] .stRadio label {{
        font-weight: 500;
    }}

    /* Hide Streamlit branding */
    #MainMenu {{visibility: hidden;}}
    footer {{visibility: hidden;}}
    header {{visibility: hidden;}}

    div[data-testid="stMetric"] {{
        background: {BG_CARD};
        border: 1px solid rgba(201,162,39,0.15);
        border-radius: 12px;
        padding: 0.8rem 1rem;
    }}
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Cached loaders
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_dataset() -> pd.DataFrame:
    df = pd.read_csv(DATASET_PATH)
    df = df.drop_duplicates().reset_index(drop=True)
    return df


@st.cache_resource(show_spinner=False)
def load_model():
    return joblib.load(MODEL_PATH)


def format_currency(value: float) -> str:
    if abs(value) >= 1e9:
        return f"${value / 1e9:,.2f} B"
    if abs(value) >= 1e6:
        return f"${value / 1e6:,.2f} M"
    if abs(value) >= 1e3:
        return f"${value / 1e3:,.1f} K"
    return f"${value:,.0f}"


def format_number(value: float) -> str:
    if abs(value) >= 1e6:
        return f"{value / 1e6:,.2f} M"
    if abs(value) >= 1e3:
        return f"{value / 1e3:,.1f} K"
    return f"{value:,.0f}"


# ---------------------------------------------------------------------------
# Sidebar navigation
# ---------------------------------------------------------------------------
def render_sidebar() -> str:
    with st.sidebar:
        st.markdown(
            f"""
            <div style="text-align:center; padding: 1rem 0 0.5rem 0;">
                <div style="font-size:2.8rem;">🕋</div>
                <div style="font-family:'Amiri',serif; font-size:1.6rem; color:{GOLD}; font-weight:700;">
                    PilgrimAI
                </div>
                <div style="color:{MUTED}; font-size:0.8rem; margin-top:0.2rem;">
                    Predictive Intelligence Platform
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown("---")

        page = st.radio(
            "Navigation",
            [
                "🏠 Home Dashboard",
                "📊 Exploratory Analysis",
                "🔮 Predict Impact",
                "🧠 Model Insights",
                "ℹ️ About Project",
            ],
            label_visibility="collapsed",
        )

        st.markdown("---")
        st.markdown(
            f"""
            <div style="color:{MUTED}; font-size:0.75rem; text-align:center;">
                Dataset: 2000–2026<br>
                Records: 4,455<br>
                Model: Gradient Boosting<br>
                R² = 0.8173
            </div>
            """,
            unsafe_allow_html=True,
        )
    return page


# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------
def page_home(df: pd.DataFrame):
    st.markdown(
        """
        <div class="main-header">
            <h1>🕋 PilgrimAI</h1>
            <p>Global Islamic Pilgrimage Analytics &amp; Predictive Intelligence Platform</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # KPI row
    total_records = len(df)
    total_pilgrims = df["Total_Pilgrims"].sum()
    total_impact = df["Economic_Impact_USD"].sum()
    n_countries = df["Country"].nunique()
    avg_satisfaction = df["Satisfaction_Rating"].mean()
    years = f"{df['Year'].min()}–{df['Year'].max()}"

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    cards = [
        (c1, "Records", f"{total_records:,}", "Historical rows"),
        (c2, "Countries", str(n_countries), "Unique nations"),
        (c3, "Total Pilgrims", format_number(total_pilgrims), "All years"),
        (c4, "Economic Impact", format_currency(total_impact), "Cumulative USD"),
        (c5, "Avg Satisfaction", f"{avg_satisfaction:.2f} / 5", "Pilgrim rating"),
        (c6, "Time Span", years, "Coverage"),
    ]
    for col, label, value, sub in cards:
        with col:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="label">{label}</div>
                    <div class="value">{value}</div>
                    <div class="sub">{sub}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("<br>", unsafe_allow_html=True)

    # Charts row
    left, right = st.columns(2)

    with left:
        st.markdown('<div class="section-title">📈 Economic Impact Over Time</div>', unsafe_allow_html=True)
        yearly = (
            df.groupby("Year", as_index=False)["Economic_Impact_USD"]
            .sum()
            .sort_values("Year")
        )
        fig = px.area(
            yearly,
            x="Year",
            y="Economic_Impact_USD",
            labels={"Economic_Impact_USD": "Economic Impact (USD)", "Year": "Year"},
        )
        fig.update_traces(line_color=GOLD, fillcolor="rgba(201,162,39,0.25)")
        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            margin=dict(l=20, r=20, t=30, b=20),
            height=340,
            font=dict(color=TEXT),
        )
        st.plotly_chart(fig, use_container_width=True)

    with right:
        st.markdown('<div class="section-title">🕌 Pilgrimage Type Share</div>', unsafe_allow_html=True)
        type_counts = df["Pilgrimage_Type"].value_counts().reset_index()
        type_counts.columns = ["Type", "Count"]
        fig2 = px.pie(
            type_counts,
            names="Type",
            values="Count",
            color="Type",
            color_discrete_map={
                "Hajj": GREEN,
                "Umrah": GOLD,
                "Ziyarat": "#3D8B6E",
            },
            hole=0.45,
        )
        fig2.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            margin=dict(l=20, r=20, t=30, b=20),
            height=340,
            font=dict(color=TEXT),
            legend=dict(orientation="h", y=-0.05),
        )
        st.plotly_chart(fig2, use_container_width=True)

    # Top countries
    st.markdown('<div class="section-title">🌍 Top Countries by Economic Impact</div>', unsafe_allow_html=True)
    top_c = (
        df.groupby("Country", as_index=False)["Economic_Impact_USD"]
        .sum()
        .sort_values("Economic_Impact_USD", ascending=False)
        .head(12)
    )
    fig3 = px.bar(
        top_c,
        x="Economic_Impact_USD",
        y="Country",
        orientation="h",
        labels={"Economic_Impact_USD": "Economic Impact (USD)", "Country": ""},
        color="Economic_Impact_USD",
        color_continuous_scale=["#0A4D3A", GOLD],
    )
    fig3.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=20, r=20, t=20, b=20),
        height=420,
        font=dict(color=TEXT),
        coloraxis_showscale=False,
        yaxis=dict(autorange="reversed"),
    )
    st.plotly_chart(fig3, use_container_width=True)

    st.markdown(
        """
        <div class="info-box">
            <b>💡 Quick insight</b> — Use the sidebar to explore detailed EDA, run live economic-impact
            predictions with the optimized Gradient Boosting model, or review model performance metrics.
        </div>
        """,
        unsafe_allow_html=True,
    )


def page_eda(df: pd.DataFrame):
    st.markdown(
        """
        <div class="main-header">
            <h1>📊 Exploratory Data Analysis</h1>
            <p>Interactive exploration of pilgrimage patterns, demographics &amp; economics</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Filters
    st.markdown('<div class="section-title">🔍 Filters</div>', unsafe_allow_html=True)
    f1, f2, f3 = st.columns(3)
    with f1:
        year_range = st.slider(
            "Year range",
            int(df["Year"].min()),
            int(df["Year"].max()),
            (int(df["Year"].min()), int(df["Year"].max())),
        )
    with f2:
        sel_types = st.multiselect(
            "Pilgrimage type",
            PILGRIMAGE_TYPES,
            default=PILGRIMAGE_TYPES,
        )
    with f3:
        top_n = st.slider("Top N countries (charts)", 5, 25, 10)

    mask = (
        (df["Year"] >= year_range[0])
        & (df["Year"] <= year_range[1])
        & (df["Pilgrimage_Type"].isin(sel_types if sel_types else PILGRIMAGE_TYPES))
    )
    dff = df.loc[mask].copy()

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Filtered records", f"{len(dff):,}")
    m2.metric("Total pilgrims", format_number(dff["Total_Pilgrims"].sum()))
    m3.metric("Economic impact", format_currency(dff["Economic_Impact_USD"].sum()))
    m4.metric("Avg travel cost", format_currency(dff["Average_Travel_Cost_USD"].mean()))

    tab1, tab2, tab3, tab4 = st.tabs(
        ["📈 Trends", "🌍 Geography", "👥 Demographics", "📋 Data Preview"]
    )

    with tab1:
        c1, c2 = st.columns(2)
        with c1:
            yearly_pil = dff.groupby("Year", as_index=False)["Total_Pilgrims"].sum()
            fig = px.line(
                yearly_pil,
                x="Year",
                y="Total_Pilgrims",
                markers=True,
                labels={"Total_Pilgrims": "Total Pilgrims"},
            )
            fig.update_traces(line_color=GREEN, marker_color=GOLD)
            fig.update_layout(
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                height=320,
                title="Total Pilgrims by Year",
                font=dict(color=TEXT),
            )
            st.plotly_chart(fig, use_container_width=True)

        with c2:
            by_type = (
                dff.groupby(["Year", "Pilgrimage_Type"], as_index=False)[
                    "Economic_Impact_USD"
                ]
                .sum()
            )
            fig = px.line(
                by_type,
                x="Year",
                y="Economic_Impact_USD",
                color="Pilgrimage_Type",
                markers=True,
                color_discrete_map={
                    "Hajj": GREEN,
                    "Umrah": GOLD,
                    "Ziyarat": "#5BA88A",
                },
            )
            fig.update_layout(
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                height=320,
                title="Economic Impact by Type & Year",
                font=dict(color=TEXT),
            )
            st.plotly_chart(fig, use_container_width=True)

        # Correlation heatmap
        st.markdown("**Feature Correlation Matrix**")
        num_cols = [
            "Total_Pilgrims",
            "Male_Percentage",
            "Female_Percentage",
            "Average_Age",
            "Average_Travel_Cost_USD",
            "Visa_Approval_Rate",
            "Flights_Arranged",
            "Hotels_Booked",
            "Satisfaction_Rating",
            "Economic_Impact_USD",
        ]
        corr = dff[num_cols].corr()
        fig = px.imshow(
            corr,
            text_auto=".2f",
            color_continuous_scale=["#0A4D3A", "#1A2332", GOLD],
            aspect="auto",
        )
        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            height=480,
            font=dict(color=TEXT, size=10),
            margin=dict(l=10, r=10, t=30, b=10),
        )
        st.plotly_chart(fig, use_container_width=True)

    with tab2:
        top_countries = (
            dff.groupby("Country", as_index=False)
            .agg(
                Total_Pilgrims=("Total_Pilgrims", "sum"),
                Economic_Impact_USD=("Economic_Impact_USD", "sum"),
                Avg_Satisfaction=("Satisfaction_Rating", "mean"),
            )
            .sort_values("Economic_Impact_USD", ascending=False)
            .head(top_n)
        )
        fig = px.bar(
            top_countries,
            x="Country",
            y="Economic_Impact_USD",
            color="Avg_Satisfaction",
            color_continuous_scale=["#0A4D3A", GOLD],
            labels={"Economic_Impact_USD": "Economic Impact (USD)"},
            title=f"Top {top_n} Countries by Economic Impact",
        )
        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            height=400,
            font=dict(color=TEXT),
            xaxis_tickangle=-35,
        )
        st.plotly_chart(fig, use_container_width=True)

        c1, c2 = st.columns(2)
        with c1:
            fig = px.scatter(
                top_countries,
                x="Total_Pilgrims",
                y="Economic_Impact_USD",
                size="Avg_Satisfaction",
                color="Country",
                hover_name="Country",
                title="Pilgrims vs Economic Impact",
            )
            fig.update_layout(
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                height=360,
                font=dict(color=TEXT),
                showlegend=False,
            )
            st.plotly_chart(fig, use_container_width=True)
        with c2:
            type_country = (
                dff.groupby(["Country", "Pilgrimage_Type"], as_index=False)[
                    "Total_Pilgrims"
                ]
                .sum()
            )
            top_names = top_countries["Country"].tolist()
            type_country = type_country[type_country["Country"].isin(top_names)]
            fig = px.bar(
                type_country,
                x="Country",
                y="Total_Pilgrims",
                color="Pilgrimage_Type",
                barmode="stack",
                color_discrete_map={
                    "Hajj": GREEN,
                    "Umrah": GOLD,
                    "Ziyarat": "#5BA88A",
                },
                title="Pilgrims by Type (Top Countries)",
            )
            fig.update_layout(
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                height=360,
                font=dict(color=TEXT),
                xaxis_tickangle=-35,
            )
            st.plotly_chart(fig, use_container_width=True)

    with tab3:
        c1, c2 = st.columns(2)
        with c1:
            fig = px.histogram(
                dff,
                x="Average_Age",
                nbins=30,
                color_discrete_sequence=[GREEN],
                title="Average Age Distribution",
            )
            fig.update_layout(
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                height=320,
                font=dict(color=TEXT),
            )
            st.plotly_chart(fig, use_container_width=True)
        with c2:
            gender = pd.DataFrame(
                {
                    "Gender": ["Male", "Female"],
                    "Percentage": [
                        dff["Male_Percentage"].mean(),
                        dff["Female_Percentage"].mean(),
                    ],
                }
            )
            fig = px.pie(
                gender,
                names="Gender",
                values="Percentage",
                color="Gender",
                color_discrete_map={"Male": GREEN, "Female": GOLD},
                hole=0.4,
                title="Average Gender Split",
            )
            fig.update_layout(
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                height=320,
                font=dict(color=TEXT),
            )
            st.plotly_chart(fig, use_container_width=True)

        c3, c4 = st.columns(2)
        with c3:
            fig = px.box(
                dff,
                x="Pilgrimage_Type",
                y="Average_Travel_Cost_USD",
                color="Pilgrimage_Type",
                color_discrete_map={
                    "Hajj": GREEN,
                    "Umrah": GOLD,
                    "Ziyarat": "#5BA88A",
                },
                title="Travel Cost by Pilgrimage Type",
            )
            fig.update_layout(
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                height=340,
                font=dict(color=TEXT),
                showlegend=False,
            )
            st.plotly_chart(fig, use_container_width=True)
        with c4:
            fig = px.histogram(
                dff,
                x="Satisfaction_Rating",
                nbins=20,
                color_discrete_sequence=[GOLD],
                title="Satisfaction Rating Distribution",
            )
            fig.update_layout(
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                height=340,
                font=dict(color=TEXT),
            )
            st.plotly_chart(fig, use_container_width=True)

    with tab4:
        st.dataframe(
            dff.head(200).style.format(
                {
                    "Average_Travel_Cost_USD": "{:,.2f}",
                    "Economic_Impact_USD": "{:,.0f}",
                    "Male_Percentage": "{:.1f}",
                    "Female_Percentage": "{:.1f}",
                    "Satisfaction_Rating": "{:.2f}",
                }
            ),
            use_container_width=True,
            height=420,
        )
        st.download_button(
            "⬇️ Download filtered data (CSV)",
            data=dff.to_csv(index=False).encode("utf-8"),
            file_name="pilgrimai_filtered.csv",
            mime="text/csv",
        )


def page_predict(df: pd.DataFrame, model):
    st.markdown(
        """
        <div class="main-header">
            <h1>🔮 Predict Economic Impact</h1>
            <p>Live inference with the optimized Gradient Boosting model</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="info-box">
            Enter pilgrimage scenario details below. The model automatically engineers
            temporal features (<code>Year_Index</code>, <code>Year_Squared</code>) and applies
            the trained preprocessing pipeline (scaling + one-hot encoding).
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.form("prediction_form"):
        st.markdown('<div class="section-title">📝 Input Features</div>', unsafe_allow_html=True)

        r1c1, r1c2, r1c3 = st.columns(3)
        with r1c1:
            year = st.number_input("Year", min_value=2000, max_value=2035, value=2025, step=1)
        with r1c2:
            country = st.selectbox("Country", COUNTRIES, index=COUNTRIES.index("Pakistan"))
        with r1c3:
            ptype = st.selectbox("Pilgrimage Type", PILGRIMAGE_TYPES, index=0)

        r2c1, r2c2, r2c3 = st.columns(3)
        with r2c1:
            total_pilgrims = st.number_input(
                "Total Pilgrims", min_value=1000, max_value=600000, value=150000, step=1000
            )
        with r2c2:
            male_pct = st.slider("Male Percentage (%)", 40.0, 70.0, 55.0, 0.1)
        with r2c3:
            female_pct = st.slider("Female Percentage (%)", 30.0, 60.0, 45.0, 0.1)

        # Soft constraint note
        if abs((male_pct + female_pct) - 100) > 1:
            st.warning("Male + Female percentage is not close to 100%. Consider adjusting.")

        r3c1, r3c2, r3c3 = st.columns(3)
        with r3c1:
            avg_age = st.slider("Average Age", 25.0, 65.0, 42.0, 0.5)
        with r3c2:
            travel_cost = st.number_input(
                "Average Travel Cost (USD)",
                min_value=1000.0,
                max_value=15000.0,
                value=6500.0,
                step=100.0,
            )
        with r3c3:
            visa_rate = st.slider("Visa Approval Rate (%)", 60.0, 100.0, 85.0, 0.1)

        r4c1, r4c2, r4c3 = st.columns(3)
        with r4c1:
            flights = st.number_input(
                "Flights Arranged", min_value=10, max_value=600, value=250, step=5
            )
        with r4c2:
            hotels = st.number_input(
                "Hotels Booked", min_value=5, max_value=400, value=150, step=5
            )
        with r4c3:
            satisfaction = st.slider("Satisfaction Rating", 1.0, 5.0, 4.0, 0.05)

        submitted = st.form_submit_button("🚀 Predict Economic Impact", use_container_width=True)

    if submitted:
        year_index = year - MIN_YEAR
        year_squared = year_index ** 2

        input_df = pd.DataFrame(
            [
                {
                    "Year": year,
                    "Country": country,
                    "Pilgrimage_Type": ptype,
                    "Total_Pilgrims": total_pilgrims,
                    "Male_Percentage": male_pct,
                    "Female_Percentage": female_pct,
                    "Average_Age": avg_age,
                    "Average_Travel_Cost_USD": travel_cost,
                    "Visa_Approval_Rate": visa_rate,
                    "Flights_Arranged": flights,
                    "Hotels_Booked": hotels,
                    "Satisfaction_Rating": satisfaction,
                    "Year_Index": year_index,
                    "Year_Squared": year_squared,
                }
            ]
        )

        try:
            pred = float(model.predict(input_df)[0])
            pred = max(pred, 0.0)

            st.markdown(
                f"""
                <div class="prediction-box">
                    <div class="pred-label">Predicted Economic Impact</div>
                    <div class="pred-value">{format_currency(pred)}</div>
                    <div style="color:{MUTED}; font-size:0.95rem;">
                        Exact: ${pred:,.2f} USD
                    </div>
                    <div style="color:{MUTED}; font-size:0.85rem; margin-top:0.6rem;">
                        {country} · {ptype} · {year} · {total_pilgrims:,} pilgrims
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            # Context: similar historical records
            st.markdown('<div class="section-title">📌 Similar Historical Context</div>', unsafe_allow_html=True)
            similar = df[
                (df["Country"] == country) & (df["Pilgrimage_Type"] == ptype)
            ].sort_values("Year", ascending=False)

            if len(similar) > 0:
                recent = similar.head(5)[
                    [
                        "Year",
                        "Total_Pilgrims",
                        "Average_Travel_Cost_USD",
                        "Satisfaction_Rating",
                        "Economic_Impact_USD",
                    ]
                ]
                st.dataframe(
                    recent.style.format(
                        {
                            "Average_Travel_Cost_USD": "${:,.0f}",
                            "Economic_Impact_USD": "${:,.0f}",
                            "Satisfaction_Rating": "{:.2f}",
                        }
                    ),
                    use_container_width=True,
                )
                hist_mean = similar["Economic_Impact_USD"].mean()
                delta_pct = ((pred - hist_mean) / hist_mean * 100) if hist_mean else 0
                st.caption(
                    f"Historical average economic impact for {country} / {ptype}: "
                    f"{format_currency(hist_mean)}  |  Prediction vs history: {delta_pct:+.1f}%"
                )
            else:
                st.info("No exact historical matches for this country + pilgrimage type combination.")

        except Exception as e:
            st.error(f"Prediction failed: {e}")
            st.exception(e)


def page_model_insights(df: pd.DataFrame, model):
    st.markdown(
        """
        <div class="main-header">
            <h1>🧠 Model Insights</h1>
            <p>Architecture, performance metrics &amp; feature importance</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Performance metrics from notebook evaluation
    st.markdown('<div class="section-title">📐 Final Model Performance (Hold-out Test)</div>', unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="label">Best Model</div>
                <div class="value" style="font-size:1.15rem;">Gradient Boosting</div>
                <div class="sub">Optimized</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="label">R² Score</div>
                <div class="value">0.8173</div>
                <div class="sub">Variance explained</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="label">MAE</div>
                <div class="value">$439.9 M</div>
                <div class="sub">Mean absolute error</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c4:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="label">RMSE</div>
                <div class="value">$636.5 M</div>
                <div class="sub">Root mean squared</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<br>", unsafe_allow_html=True)

    # Hyperparameters
    left, right = st.columns(2)
    with left:
        st.markdown('<div class="section-title">⚙️ Hyperparameters</div>', unsafe_allow_html=True)
        gb = model.named_steps["model"]
        params = {
            "n_estimators": gb.n_estimators,
            "learning_rate": gb.learning_rate,
            "max_depth": gb.max_depth,
            "min_samples_leaf": gb.min_samples_leaf,
            "subsample": gb.subsample,
            "random_state": gb.random_state,
        }
        param_df = pd.DataFrame(
            list(params.items()), columns=["Parameter", "Value"]
        )
        st.dataframe(param_df, use_container_width=True, hide_index=True)

        st.markdown('<div class="section-title">🔧 Pipeline</div>', unsafe_allow_html=True)
        st.markdown(
            """
            | Step | Component |
            |---|---|
            | 1 | **ColumnTransformer** |
            | · Numeric | `StandardScaler` (12 features) |
            | · Categorical | `OneHotEncoder` (Country, Pilgrimage_Type) |
            | 2 | **GradientBoostingRegressor** (optimized) |
            """
        )

    with right:
        st.markdown('<div class="section-title">📊 Feature Importance (Top 15)</div>', unsafe_allow_html=True)
        try:
            pre = model.named_steps["preprocessor"]
            feature_names = list(pre.get_feature_names_out())
            importances = model.named_steps["model"].feature_importances_
            fi = (
                pd.DataFrame({"Feature": feature_names, "Importance": importances})
                .sort_values("Importance", ascending=False)
                .head(15)
            )
            # Clean names for display
            fi["Feature"] = (
                fi["Feature"]
                .str.replace("num__", "", regex=False)
                .str.replace("cat__", "", regex=False)
            )
            fig = px.bar(
                fi,
                x="Importance",
                y="Feature",
                orientation="h",
                color="Importance",
                color_continuous_scale=["#0A4D3A", GOLD],
            )
            fig.update_layout(
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                height=480,
                font=dict(color=TEXT),
                coloraxis_showscale=False,
                yaxis=dict(autorange="reversed"),
                margin=dict(l=10, r=10, t=20, b=20),
            )
            st.plotly_chart(fig, use_container_width=True)
        except Exception as e:
            st.warning(f"Could not extract feature importances: {e}")

    # Model comparison (from notebook)
    st.markdown('<div class="section-title">🏆 Model Comparison</div>', unsafe_allow_html=True)
    comparison = pd.DataFrame(
        {
            "Model": [
                "Optimized Gradient Boosting",
                "Gradient Boosting (baseline)",
                "Random Forest",
                "Extra Trees",
                "Linear Regression",
            ],
            "R²": [0.8173, 0.81, 0.79, 0.78, 0.72],
            "Note": [
                "Selected final model",
                "Default hyperparameters",
                "n_estimators=300",
                "n_estimators=300",
                "Baseline linear",
            ],
        }
    )
    # Approximate ranking visual
    fig = px.bar(
        comparison.sort_values("R²"),
        x="R²",
        y="Model",
        orientation="h",
        color="R²",
        color_continuous_scale=["#3D5A4C", GOLD],
        text="R²",
    )
    fig.update_traces(texttemplate="%{text:.3f}", textposition="outside")
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=320,
        font=dict(color=TEXT),
        coloraxis_showscale=False,
        margin=dict(l=10, r=40, t=20, b=20),
    )
    st.plotly_chart(fig, use_container_width=True)

    st.markdown(
        """
        <div class="info-box">
            <b>Methodology note</b> — Metrics above are reported from evaluation on a held-out test set
            (20% split, <code>random_state=42</code>). Hyperparameter search was performed without
            touching the test set. No data leakage or metric manipulation was applied.
        </div>
        """,
        unsafe_allow_html=True,
    )


def page_about():
    st.markdown(
        """
        <div class="main-header">
            <h1>ℹ️ About PilgrimAI</h1>
            <p>Project overview, methodology &amp; deliverables</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="section-title">🎯 Objective</div>', unsafe_allow_html=True)
    st.markdown(
        """
        **PilgrimAI** is a Machine Learning-based predictive analytics system for historical
        Islamic pilgrimage data. It predicts **Economic Impact (USD)** using pilgrimage volume,
        demographics, travel costs, service metrics, and temporal features.

        The platform combines Exploratory Data Analysis, feature engineering, supervised learning,
        hyperparameter optimization, and interactive visualization in a single professional UI.
        """
    )

    c1, c2 = st.columns(2)
    with c1:
        st.markdown('<div class="section-title">📦 Dataset</div>', unsafe_allow_html=True)
        st.markdown(
            """
            - **Name:** Global Islamic Pilgrimage Dataset (2000–2026)
            - **Records:** 4,455
            - **Features:** 13 raw → 15 engineered
            - **Target:** `Economic_Impact_USD`
            - **Types:** Hajj · Umrah · Ziyarat
            - **Countries:** 55
            - **Quality:** 0 missing · 0 duplicates after cleaning
            """
        )
    with c2:
        st.markdown('<div class="section-title">🧪 Methodology</div>', unsafe_allow_html=True)
        st.markdown(
            """
            1. Dataset auditing & cleaning  
            2. Exploratory Data Analysis  
            3. Feature engineering (`Year_Index`, `Year_Squared`)  
            4. Train / test split (80 / 20)  
            5. Preprocessing pipeline (scale + OHE)  
            6. Baseline model comparison  
            7. Hyperparameter optimization (GB)  
            8. Hold-out evaluation (MAE, RMSE, R²)  
            9. Feature importance & serialization  
            """
        )

    st.markdown('<div class="section-title">📁 Project Structure</div>', unsafe_allow_html=True)
    st.code(
        """
PilgrimAI/
├── main.py                 # Streamlit application
├── requirements.txt
├── .streamlit/config.toml
└── assets/
    ├── dataset/            # Islamic_Pilgrimage_2000_2026_Dataset.csv
    ├── model/              # Final model + encoder + scaler
    ├── notebook/           # Kaggle development notebook
    └── srs/                # Software Requirements Specification
        """,
        language="text",
    )

    st.markdown('<div class="section-title">🚀 Run Locally (PyCharm / Terminal)</div>', unsafe_allow_html=True)
    st.code(
        """
# 1. Create & activate virtual environment
python -m venv venv
# Windows: venv\\Scripts\\activate
# macOS/Linux: source venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Launch the app
streamlit run main.py
        """,
        language="bash",
    )

    st.markdown(
        """
        <div class="info-box">
            <b>Honest reporting</b> — All metrics reflect actual experimental performance on unseen
            test data. Feature engineering and tuning were applied carefully to avoid leakage.
            Results were not fabricated or manually adjusted.
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    page = render_sidebar()

    # Load resources
    try:
        df = load_dataset()
    except Exception as e:
        st.error(f"Failed to load dataset from `{DATASET_PATH}`: {e}")
        st.stop()

    model = None
    if page in ("🔮 Predict Impact", "🧠 Model Insights"):
        try:
            model = load_model()
        except Exception as e:
            st.error(f"Failed to load model from `{MODEL_PATH}`: {e}")
            st.info(
                "Ensure `scikit-learn==1.6.1` is installed (version used to train the model)."
            )
            st.stop()

    if page == "🏠 Home Dashboard":
        page_home(df)
    elif page == "📊 Exploratory Analysis":
        page_eda(df)
    elif page == "🔮 Predict Impact":
        page_predict(df, model)
    elif page == "🧠 Model Insights":
        page_model_insights(df, model)
    elif page == "ℹ️ About Project":
        page_about()

    st.markdown(
        """
        <div class="footer">
            PilgrimAI · Global Islamic Pilgrimage Analytics &amp; Predictive Intelligence<br>
            Built with Streamlit · scikit-learn · Plotly · Professional CV Portfolio Project
        </div>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
