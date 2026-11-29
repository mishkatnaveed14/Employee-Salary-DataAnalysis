from __future__ import annotations

import html
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st


APP_DIR = Path(__file__).resolve().parent
DATA_PATH = APP_DIR / "Employee_Salaries.csv"

NAVY = "#17324D"
ACCENT = "#2B8190"
ACCENT_LIGHT = "#74AEB6"
SLATE = "#64748B"
PALE = "#EAF1F5"
INK = "#1F2937"
SURFACE = "#F6F8FA"
WHITE = "#FFFFFF"
GRID = "#E5EBF0"

BASE_SALARY = "Base_Salary"
PAY_COMPONENTS = ["Base_Salary", "Overtime_Pay", "Longevity_Pay"]
CATEGORY_COLUMNS = ["Department", "Department_Name", "Division", "Gender", "Grade"]

NOTEBOOK_METRICS = {
    "MAE": 7980.902851,
    "RMSE": 11278.258896,
    "R2": 0.836634,
}
NOTEBOOK_TOP_COEFFICIENTS = [
    ("Grade_N38", "positive"),
    ("Grade_M1", "positive"),
    ("Grade_MD2", "positive"),
    ("Grade_N5", "negative"),
    ("Grade_A3", "positive"),
    ("Grade_EX3", "positive"),
    ("Grade_N33", "positive"),
    ("Grade_M2", "positive"),
    ("Grade_5", "negative"),
    ("Grade_N34", "positive"),
]


def configure_plotly_template() -> None:
    """Set one restrained Plotly theme for every dashboard chart."""
    pio.templates["salary_insights"] = go.layout.Template(
        layout=go.Layout(
            font={"family": "Inter, Arial, sans-serif", "color": INK, "size": 12},
            colorway=[ACCENT, NAVY, ACCENT_LIGHT, SLATE],
            paper_bgcolor=SURFACE,
            plot_bgcolor=SURFACE,
            margin={"l": 16, "r": 18, "t": 50, "b": 18},
            xaxis={
                "showgrid": False,
                "zeroline": False,
                "showline": False,
                "ticks": "outside",
                "tickcolor": GRID,
            },
            yaxis={
                "showgrid": False,
                "zeroline": False,
                "showline": False,
                "ticks": "outside",
                "tickcolor": GRID,
            },
            hoverlabel={
                "bgcolor": WHITE,
                "bordercolor": GRID,
                "font": {"family": "Inter, Arial, sans-serif", "color": INK},
            },
            legend={
                "orientation": "h",
                "yanchor": "bottom",
                "y": 1.01,
                "xanchor": "left",
                "x": 0,
            },
            transition={"duration": 350, "easing": "cubic-in-out"},
        )
    )


def inject_styles() -> None:
    """Apply the dashboard's light, editorial visual style."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

        html, body, [class*="css"] {
            font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
        }
        [data-testid="stAppViewContainer"] {
            background: #EEF3F6;
            color: #1F2937;
        }
        [data-testid="stHeader"] {
            background: rgba(246, 248, 250, 0.92);
        }
        [data-testid="stSidebar"] {
            background: #FFFFFF;
            border-right: 1px solid #E5EBF0;
            box-shadow: 6px 0 24px rgba(23, 50, 77, 0.035);
        }
        [data-testid="stSidebar"] h2,
        [data-testid="stSidebar"] h3 {
            color: #17324D;
        }
        [data-testid="stSidebar"] p,
        [data-testid="stSidebar"] .stCaption,
        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
            color: #526579 !important;
        }
        [data-testid="stSidebar"] [data-baseweb="tag"] {
            background: #EDF4F6 !important;
            color: #17324D !important;
            border: 1px solid #D7E4E9;
        }
        [data-testid="stMultiSelect"] [data-baseweb="tag"],
        [data-testid="stMultiSelect"] [data-baseweb="tag"] > span,
        [data-testid="stMultiSelect"] [data-baseweb="tag"] span {
            background: #EDF4F6 !important;
            color: #17324D !important;
            -webkit-text-fill-color: #17324D !important;
        }
        [data-testid="stMultiSelect"] [data-baseweb="tag"] {
            border: 1px solid #CDDDE4 !important;
            border-radius: 7px !important;
        }
        [data-testid="stSidebar"] [data-baseweb="tag"] span,
        [data-testid="stSidebar"] [data-baseweb="tag"] svg {
            color: #17324D !important;
            fill: #17324D !important;
        }
        [data-testid="stSidebar"] [data-baseweb="select"] > div {
            background: #FFFFFF !important;
            border-color: #C9D7DE !important;
            color: #17324D !important;
        }
        .sidebar-heading {
            display: flex;
            align-items: center;
            gap: 0.55rem;
            color: #17324D;
            font-size: 1.35rem;
            font-weight: 750;
            letter-spacing: -0.02em;
            margin: 0.15rem 0 0.8rem;
        }
        .sidebar-heading span {
            display: inline-grid;
            width: 34px;
            height: 34px;
            place-items: center;
            border-radius: 10px;
            background: #EAF4F5;
            color: #2B8190;
            font-size: 1rem;
        }
        .block-container {
            max-width: 1440px;
            padding-top: 1.2rem;
            padding-bottom: 3rem;
        }
        h1, h2, h3 {
            color: #17324D;
            letter-spacing: -0.025em;
        }
        h1 {
            font-weight: 700;
            font-size: clamp(1.85rem, 3vw, 2.5rem);
            margin: 0;
        }
        h2 {
            font-weight: 650;
            margin-top: 1.25rem;
        }
        [data-testid="stCaptionContainer"] p,
        .muted-copy {
            color: #64748B;
        }
        .dashboard-hero {
            padding: 1.35rem 1.5rem;
            margin-bottom: 1.15rem;
            border: 1px solid #DEE8EE;
            border-radius: 18px;
            background:
                radial-gradient(circle at 92% 12%, rgba(116, 174, 182, 0.16), transparent 23rem),
                linear-gradient(135deg, #FFFFFF 0%, #F8FBFC 100%);
            box-shadow: 0 8px 28px rgba(23, 50, 77, 0.055);
        }
        .dashboard-eyebrow {
            margin-bottom: 0.35rem;
            color: #2B8190;
            font-size: 0.72rem;
            font-weight: 800;
            letter-spacing: 0.12em;
            text-transform: uppercase;
        }
        .dashboard-hero .muted-copy {
            max-width: 760px;
            margin: 0.45rem 0 0;
            color: #526579;
            font-size: 0.95rem;
            line-height: 1.55;
        }
        .dashboard-hero h1 {
            color: #17324D;
            white-space: nowrap;
            font-size: clamp(1.65rem, 2.4vw, 2.15rem);
        }
        [data-testid="stTabs"] [data-baseweb="tab-list"] {
            display: grid !important;
            grid-template-columns: repeat(5, minmax(0, 1fr));
            gap: 0.25rem;
            border-bottom: 0;
            padding: 0.35rem;
            border-radius: 13px;
            background: #E7EEF2;
            width: 100%;
            overflow: hidden;
        }
        [data-testid="stTabs"] button[role="tab"] {
            color: #64748B;
            font-weight: 600;
            min-width: 0;
            width: 100%;
            padding: 0.65rem 0.45rem;
            border-radius: 9px;
            border: 0;
            background: transparent;
            font-size: 0.82rem;
            text-align: center;
            white-space: nowrap;
        }
        [data-testid="stTabs"] button[role="tab"] p {
            overflow: hidden;
            text-overflow: ellipsis;
            white-space: nowrap;
        }
        [data-testid="stTabs"] button[aria-selected="true"] {
            color: #17324D;
            background: #FFFFFF;
            box-shadow: 0 3px 10px rgba(23, 50, 77, 0.08);
            border-bottom-color: transparent;
        }
        [data-testid="stMetric"] {
            min-height: 112px;
            padding: 16px 16px 14px;
            border: 1px solid #DEE7EC;
            border-radius: 14px;
            background: #FFFFFF;
            box-shadow: 0 5px 18px rgba(23, 50, 77, 0.055);
        }
        [data-testid="stMetricLabel"] p {
            color: #64748B;
            font-size: 0.68rem;
            font-weight: 700;
            letter-spacing: 0.045em;
            text-transform: uppercase;
            line-height: 1.25;
            min-height: 34px;
            white-space: normal;
        }
        [data-testid="stMetricValue"] {
            color: #17324D;
            font-size: clamp(1.35rem, 2vw, 1.75rem);
            font-weight: 750;
        }
        [data-testid="stVerticalBlockBorderWrapper"] {
            border: 1px solid #DEE7EC !important;
            border-radius: 14px !important;
            background: #FFFFFF !important;
            box-shadow: 0 5px 18px rgba(23, 50, 77, 0.045);
            padding: 0.25rem;
        }
        [data-testid="stPills"] {
            width: 100%;
            margin: 0.15rem 0 0.65rem;
            padding: 0.35rem;
            border-radius: 13px;
            background: #E7EEF2;
            display: flex !important;
            flex-wrap: nowrap !important;
            gap: 0.25rem;
        }
        [data-testid="stPills"] [role="radio"] {
            flex: 1 1 0;
            width: 100% !important;
            justify-content: center;
            min-width: 0 !important;
            border: 0 !important;
            border-radius: 9px !important;
            color: #64748B !important;
            background: transparent !important;
            font-size: 0.72rem;
            font-weight: 650;
            padding: 0.58rem 0.25rem !important;
            box-shadow: none !important;
            transition: background 160ms ease, color 160ms ease, box-shadow 160ms ease;
        }
        [data-testid="stPills"] [role="radio"][aria-checked="true"] {
            color: #17324D !important;
            background: #FFFFFF !important;
            box-shadow: 0 3px 10px rgba(23, 50, 77, 0.08);
            outline: none !important;
        }
        [data-testid="stPills"] [role="radio"]:hover {
            color: #17324D !important;
            background: #F8FBFC !important;
            border: 0 !important;
            box-shadow: 0 2px 8px rgba(23, 50, 77, 0.06) !important;
        }
        [data-testid="stPills"] [role="radio"][aria-checked="true"]:hover {
            color: #17324D !important;
            background: #FFFFFF !important;
        }
        [data-testid="stPills"] [role="radio"]:focus,
        [data-testid="stPills"] [role="radio"]:focus-visible {
            outline: none !important;
            box-shadow: 0 0 0 2px #D6E5EA !important;
        }
        [data-testid="stPills"] [role="radio"] p {
            margin: 0 !important;
            overflow: hidden;
            text-overflow: ellipsis;
            white-space: nowrap;
        }
        [data-testid="stPills"] [role="radiogroup"] {
            display: grid !important;
            grid-template-columns: repeat(5, minmax(0, 1fr)) !important;
            width: 100% !important;
            max-width: 100% !important;
            flex-wrap: nowrap !important;
            gap: 0.2rem !important;
            overflow: hidden !important;
        }
        [data-testid="stPills"] [role="radio"],
        [data-testid="stPills"] [role="radio"] * {
            color: #526579 !important;
            -webkit-text-fill-color: #526579 !important;
            border: 0 !important;
            outline: none !important;
        }
        [data-testid="stPills"] [role="radio"][aria-checked="true"],
        [data-testid="stPills"] [role="radio"][aria-checked="true"] * {
            color: #17324D !important;
            -webkit-text-fill-color: #17324D !important;
            background: transparent !important;
        }
        [data-testid="stPills"] [role="radio"][aria-checked="true"] {
            background: #FFFFFF !important;
            box-shadow: 0 3px 10px rgba(23, 50, 77, 0.08) !important;
            border-radius: 9px !important;
            border: 0 !important;
        }
        [data-testid="stPills"] [role="radio"][aria-checked="true"]:focus,
        [data-testid="stPills"] [role="radio"][aria-checked="true"]:focus-visible,
        [data-testid="stPills"] [role="radio"]:focus,
        [data-testid="stPills"] [role="radio"]:focus-visible {
            border: 0 !important;
            outline: none !important;
            box-shadow: 0 3px 10px rgba(23, 50, 77, 0.08) !important;
        }
        [data-testid="stPlotlyChart"],
        [data-testid="stPlotlyChart"] > div {
            background: #FFFFFF !important;
        }
        [data-testid="stPlotlyChart"] {
            animation: fadeSlideUp 420ms ease-out both;
        }
        [data-testid="stDownloadButton"] button {
            border-radius: 10px;
            border: 1px solid #D8E2E8;
            color: #17324D;
            background: #FFFFFF;
            font-weight: 600;
        }
        [data-testid="stDownloadButton"] button:hover {
            border-color: #2B8190;
            color: #17324D;
        }
        .takeaway {
            display: flex;
            gap: 0.7rem;
            align-items: baseline;
            padding: 0.8rem 0.95rem;
            margin-top: 0.1rem;
            border: 1px solid #E3EAF0;
            border-left: 3px solid #2B8190;
            border-radius: 10px;
            background: #FFFFFF;
            color: #334155;
            font-size: 0.88rem;
            line-height: 1.5;
        }
        .takeaway span {
            flex: 0 0 auto;
            color: #2B8190;
            font-size: 0.68rem;
            font-weight: 700;
            letter-spacing: 0.08em;
            text-transform: uppercase;
        }
        .insight-card {
            padding: 1rem 1.1rem;
            margin: 0.6rem 0 1rem;
            border: 1px solid #E3EAF0;
            border-radius: 14px;
            background: #FFFFFF;
            box-shadow: 0 5px 18px rgba(23, 50, 77, 0.045);
        }
        .insight-label {
            margin-bottom: 0.45rem;
            color: #2B8190;
            font-size: 0.7rem;
            font-weight: 700;
            letter-spacing: 0.075em;
            text-transform: uppercase;
        }
        .insight-copy {
            color: #334155;
            font-size: 0.92rem;
            line-height: 1.65;
        }
        .result-card {
            min-height: 90px;
            padding: 0.9rem 1rem;
            border: 1px solid #E3EAF0;
            border-radius: 13px;
            background: #FFFFFF;
        }
        .result-card span {
            display: block;
            margin-bottom: 0.45rem;
            color: #64748B;
            font-size: 0.75rem;
            font-weight: 600;
        }
        .result-card strong {
            color: #17324D;
            font-size: 1.2rem;
            font-weight: 700;
        }
        [data-testid="stIFrame"] > iframe {
            border: 0 !important;
        }
        #MainMenu, footer {
            visibility: hidden;
        }
        @keyframes fadeSlideUp {
            from { opacity: 0; transform: translateY(8px); }
            to { opacity: 1; transform: translateY(0); }
        }
        @media (prefers-reduced-motion: reduce) {
            *, *::before, *::after {
                animation-duration: 0.01ms !important;
                transition-duration: 0.01ms !important;
                scroll-behavior: auto !important;
            }
        }
        @media (max-width: 760px) {
            .block-container {
                padding-left: 1rem;
                padding-right: 1rem;
            }
            .dashboard-hero h1 {
                white-space: normal;
            }
            [data-testid="stHorizontalBlock"] {
                flex-wrap: wrap;
            }
            [data-testid="stHorizontalBlock"] > [data-testid="column"] {
                min-width: 100% !important;
            }
            [data-testid="stTabs"] [data-baseweb="tab-list"] {
                display: flex !important;
                gap: 0.15rem;
                overflow-x: auto;
                scrollbar-width: thin;
            }
            [data-testid="stTabs"] button[role="tab"] {
                flex: 0 0 auto;
                width: auto;
                min-width: 105px;
                padding: 0.5rem 0.6rem;
                font-size: 0.78rem;
                white-space: nowrap;
            }
            .takeaway {
                align-items: flex-start;
                flex-direction: column;
                gap: 0.25rem;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def string_columns(frame: pd.DataFrame) -> list[str]:
    """Return object and string columns without pandas dtype deprecation warnings."""
    return [
        column
        for column in frame.columns
        if pd.api.types.is_object_dtype(frame[column].dtype)
        or pd.api.types.is_string_dtype(frame[column].dtype)
    ]


@st.cache_data(show_spinner=False)
def load_data(file_path: str, file_revision: int) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load and clean the salary file using the notebook's exact sequence."""
    source = Path(file_path)
    if not source.is_file():
        raise FileNotFoundError(f"Dataset not found: {source.name}")
    if source.stat().st_mtime_ns != file_revision:
        raise RuntimeError("The dataset changed while it was being loaded. Refresh the page.")

    df_raw = pd.read_csv(source)
    raw_shape = df_raw.shape
    df = (
        df_raw.sample(n=200000, random_state=42).reset_index(drop=True)
        if len(df_raw) > 200000
        else df_raw.copy()
    )
    target_col = "Salary_INR" if "Salary_INR" in df.columns else "Base_Salary"
    if target_col not in df.columns:
        raise ValueError("The dataset must contain Salary_INR or Base_Salary.")

    missing_values = {
        str(column): int(count)
        for column, count in df.isna().sum().items()
        if int(count) > 0
    }
    duplicate_count = int(df.duplicated().sum())
    df_cleaned = df.drop_duplicates().copy()
    rows_after_deduplication = len(df_cleaned)

    for column in string_columns(df_cleaned):
        mode = df_cleaned[column].mode()
        if not mode.empty:
            df_cleaned[column] = df_cleaned[column].fillna(mode.iloc[0])

    for column in df_cleaned.select_dtypes(include=[np.number]).columns:
        df_cleaned[column] = df_cleaned[column].fillna(df_cleaned[column].median())

    q_low = float(df_cleaned[target_col].quantile(0.01))
    q_high = float(df_cleaned[target_col].quantile(0.99))
    df_cleaned = df_cleaned[
        (df_cleaned[target_col] >= q_low) & (df_cleaned[target_col] <= q_high)
    ].copy()

    sampling_note = (
        f"The notebook sampled {len(df):,} rows from the {len(df_raw):,}-row source "
        "with random_state=42."
        if len(df_raw) > 200000
        else f"The notebook used all {len(df):,} source rows; sampling was not needed."
    )
    audit = {
        "raw_rows": int(raw_shape[0]),
        "raw_columns": int(raw_shape[1]),
        "sampling_note": sampling_note,
        "duplicates": duplicate_count,
        "missing_values": missing_values,
        "rows_after_deduplication": int(rows_after_deduplication),
        "trimmed_rows": int(rows_after_deduplication - len(df_cleaned)),
        "clean_rows": int(len(df_cleaned)),
        "lower_salary_bound": q_low,
        "upper_salary_bound": q_high,
        "target_column": target_col,
    }
    return df_cleaned, audit


def get_filter_options(data: pd.DataFrame) -> dict[str, list[str]]:
    """Build filter choices from columns present in the cleaned dataset."""
    options: dict[str, list[str]] = {}
    for column in CATEGORY_COLUMNS:
        if column in data.columns:
            values = data[column].dropna().astype(str).unique().tolist()
            options[column] = sorted(values, key=str.casefold)
    return options


def sidebar_filters(data: pd.DataFrame) -> dict[str, Any]:
    """Render filters supported by the source data."""
    st.sidebar.markdown(
        '<div class="sidebar-heading"><span aria-hidden="true">▦</span> Filters</div>',
        unsafe_allow_html=True,
    )
    st.sidebar.caption(
        "Selections update dashboard metrics, charts and CSV export. "
        "Saved notebook model scores stay fixed."
    )
    options = get_filter_options(data)
    selections: dict[str, Any] = {}

    labels = {
        "Department": "Department code",
        "Department_Name": "Department",
        "Division": "Division",
        "Gender": "Gender",
        "Grade": "Grade",
    }
    for column, choices in options.items():
        selections[column] = st.sidebar.multiselect(
            labels.get(column, column.replace("_", " ")),
            options=choices,
            default=[],
            key=f"filter_{column}",
            help=f"Choose one or more {labels.get(column, column.lower())} values.",
        )

    if BASE_SALARY in data.columns:
        minimum = float(data[BASE_SALARY].min())
        maximum = float(data[BASE_SALARY].max())
        if minimum < maximum:
            selections["salary_range"] = st.sidebar.slider(
                "Base salary range",
                min_value=minimum,
                max_value=maximum,
                value=(minimum, maximum),
                step=max((maximum - minimum) / 250, 1.0),
                format="%.0f",
                help="The range uses the notebook-cleaned salary values.",
            )
        else:
            selections["salary_range"] = (minimum, maximum)
            st.sidebar.caption(f"All base salary values are {minimum:,.0f}.")

    st.sidebar.divider()
    st.sidebar.caption(
        "This dataset has no date, location or employee ID field. "
        "Salary records are not a verified count of unique people."
    )
    return selections


def apply_filters(data: pd.DataFrame, selections: dict[str, Any]) -> pd.DataFrame:
    """Apply every active sidebar filter and return only source columns."""
    filtered = data
    for column in CATEGORY_COLUMNS:
        selected_values = selections.get(column)
        if column in filtered.columns and selected_values:
            filtered = filtered[filtered[column].astype(str).isin(selected_values)]

    salary_range = selections.get("salary_range")
    if salary_range is not None and BASE_SALARY in filtered.columns:
        low, high = salary_range
        filtered = filtered[
            filtered[BASE_SALARY].between(float(low), float(high), inclusive="both")
        ]
    return filtered.copy()


def format_number(value: float, decimals: int = 0) -> str:
    """Format values consistently without assuming a currency unit."""
    return f"{value:,.{decimals}f}"


def render_metric_card(
    column: Any,
    label: str,
    value: float,
    decimals: int = 0,
    caption: str = "",
) -> None:
    """Render a rounded metric card with a short, smooth count-up animation."""
    safe_label = html.escape(label)
    safe_caption = html.escape(caption)
    displayed = format_number(value, decimals)
    card = """
    <style>
      @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
      * { box-sizing: border-box; }
      body { margin: 0; background: transparent; font-family: Inter, Arial, sans-serif; }
      .metric-card {
        height: 112px; padding: 16px 13px 13px; border-radius: 15px;
        border: 1px solid #E3EAF0; background: #FFFFFF;
        box-shadow: 0 5px 18px rgba(23, 50, 77, 0.055);
        animation: cardEnter 480ms cubic-bezier(.2,.75,.25,1) both;
        transition: transform 180ms ease, box-shadow 180ms ease, border-color 180ms ease;
        overflow: hidden;
      }
      .metric-card:hover {
        transform: translateY(-3px);
        box-shadow: 0 10px 24px rgba(23, 50, 77, 0.10);
        border-color: #C6D8E1;
      }
      .metric-label { min-height: 14px; color: #64748B; font-size: 10px; font-weight: 600; letter-spacing: .045em; text-transform: uppercase; }
      .metric-value { color: #17324D; font-size: clamp(17px, 2vw, 24px); line-height: 1.3; font-weight: 700; margin-top: 8px; white-space: nowrap; }
      .metric-caption { color: #8290A0; font-size: 10px; line-height: 1.2; margin-top: 3px; }
      @keyframes cardEnter {
        from { opacity: 0; transform: translateY(9px); }
        to { opacity: 1; transform: translateY(0); }
      }
      @media (prefers-reduced-motion: reduce) {
        .metric-card { animation: none; transition: none; }
      }
      @media (max-width: 180px) {
        .metric-card { padding: 13px 8px 10px; }
        .metric-label { font-size: 8px; letter-spacing: .025em; }
        .metric-value { font-size: 14px; margin-top: 6px; }
        .metric-caption { font-size: 9px; }
      }
    </style>
    <div class="metric-card" aria-label="{{LABEL}}: {{DISPLAY}}">
      <div class="metric-label">{{LABEL}}</div>
      <div class="metric-value" title="{{DISPLAY}}" data-value="{{VALUE}}" data-decimals="{{DECIMALS}}">{{DISPLAY}}</div>
      <div class="metric-caption">{{CAPTION}}</div>
    </div>
    <script>
      (() => {
        const valueNode = document.querySelector(".metric-value");
        const target = Number(valueNode.dataset.value);
        const decimals = Number(valueNode.dataset.decimals);
        const startTime = performance.now();
        const duration = 720;
        const compact = window.innerWidth < 180;
        const numberFormat = new Intl.NumberFormat("en-US", compact ? {
          notation: "compact",
          maximumFractionDigits: 1
        } : {
          minimumFractionDigits: decimals,
          maximumFractionDigits: decimals
        });
        function animate(now) {
          const progress = Math.min((now - startTime) / duration, 1);
          const eased = 1 - Math.pow(1 - progress, 3);
          valueNode.textContent = numberFormat.format(target * eased);
          if (progress < 1) requestAnimationFrame(animate);
        }
        requestAnimationFrame(animate);
      })();
    </script>
    """
    card = (
        card.replace("{{LABEL}}", safe_label)
        .replace("{{DISPLAY}}", displayed)
        .replace("{{VALUE}}", str(float(value)))
        .replace("{{DECIMALS}}", str(int(decimals)))
        .replace("{{CAPTION}}", safe_caption)
    )
    with column:
        st.iframe(card, width="stretch", height=120, alt=f"{label} metric")


def render_kpi_row(data: pd.DataFrame) -> None:
    """Render filtered salary-record metrics."""
    base_total = float(data[BASE_SALARY].sum())
    average_base = float(data[BASE_SALARY].mean())
    median_base = float(data[BASE_SALARY].median())
    metrics = [
        ("Salary records", float(len(data)), 0, "Rows after notebook cleaning"),
        ("Total base salary", base_total, 0, "Sum of base salary values"),
        ("Mean base salary", average_base, 2, "Average base salary"),
        ("Median base salary", median_base, 2, "Median base salary"),
    ]
    columns = st.columns(len(metrics), gap="small")
    for column, (label, value, decimals, caption) in zip(columns, metrics):
        if value >= 1_000_000_000:
            display = f"{value / 1_000_000_000:.2f}B"
        elif value >= 1_000_000:
            display = f"{value / 1_000_000:.2f}M"
        elif value >= 1_000:
            display = f"{value / 1_000:.2f}K"
        else:
            display = format_number(value, decimals)
        with column:
            st.metric(label, display, help=caption)


def finish_figure(fig: go.Figure, title: str, height: int = 370) -> go.Figure:
    """Apply shared layout and transition settings to a Plotly figure."""
    fig.update_layout(
        template="salary_insights",
        title={
            "text": title,
            "x": 0,
            "xanchor": "left",
            "font": {"family": "Inter, Arial, sans-serif", "color": INK, "size": 16},
        },
        paper_bgcolor=WHITE,
        plot_bgcolor=WHITE,
        height=height,
        transition={"duration": 350, "easing": "cubic-in-out"},
        hovermode="closest",
    )
    return fig


def salary_distribution_chart(data: pd.DataFrame) -> tuple[go.Figure, str]:
    """Plot the filtered base salary distribution."""
    fig = go.Figure(
        go.Histogram(
            x=data[BASE_SALARY],
            nbinsx=34,
            marker={"color": ACCENT, "line": {"color": WHITE, "width": 0.5}},
            opacity=0.9,
            hovertemplate="Base salary: %{x:,.0f}<br>Records: %{y:,}<extra></extra>",
        )
    )
    fig.update_layout(
        xaxis_title="Base salary",
        yaxis_title="Salary records",
        bargap=0.08,
        showlegend=False,
    )
    q1 = float(data[BASE_SALARY].quantile(0.25))
    median = float(data[BASE_SALARY].median())
    q3 = float(data[BASE_SALARY].quantile(0.75))
    takeaway = (
        f"The median base salary is {format_number(median, 2)}; the middle half "
        f"runs from {format_number(q1, 2)} to {format_number(q3, 2)}."
    )
    return finish_figure(fig, "Base salary distribution"), takeaway


def pay_component_chart(data: pd.DataFrame) -> tuple[go.Figure, str]:
    """Compare the totals of the pay components that exist in the source."""
    components_present = [column for column in PAY_COMPONENTS if column in data.columns]
    totals = data[components_present].sum().rename_axis("Component").reset_index(name="Total")
    labels = {
        "Base_Salary": "Base salary",
        "Overtime_Pay": "Overtime pay",
        "Longevity_Pay": "Longevity pay",
    }
    totals["Component"] = totals["Component"].map(labels)
    colors = [NAVY if value == "Base salary" else ACCENT for value in totals["Component"]]
    fig = go.Figure(
        go.Bar(
            x=totals["Component"],
            y=totals["Total"],
            marker={"color": colors, "cornerradius": 7},
            hovertemplate="%{x}<br>Total: %{y:,.0f}<extra></extra>",
        )
    )
    fig.update_layout(
        xaxis_title=None,
        yaxis_title="Sum across selected records",
        yaxis_tickformat=",",
        showlegend=False,
    )
    grand_total = float(totals["Total"].sum())
    base_total = float(data[BASE_SALARY].sum())
    share = 100 * base_total / grand_total if grand_total else 0.0
    takeaway = (
        f"Base salary makes up {share:.1f}% of the sum of recorded pay components "
        "in this selection."
    )
    return finish_figure(fig, "Recorded pay totals by component"), takeaway


def department_salary_chart(data: pd.DataFrame) -> tuple[go.Figure, str]:
    """Compare departments with the highest and lowest average base salaries."""
    grouped = (
        data.groupby("Department_Name", dropna=False)[BASE_SALARY]
        .agg(average="mean", records="size")
        .reset_index()
    )
    high = grouped.nlargest(5, "average")
    low = grouped.nsmallest(5, "average")
    selected = pd.concat([high, low]).drop_duplicates("Department_Name")
    selected = selected.sort_values("average", ascending=True)
    high_names = set(high["Department_Name"].astype(str))
    colors = [
        ACCENT if str(name) in high_names else PALE
        for name in selected["Department_Name"]
    ]
    customdata = selected[["records"]].to_numpy()
    fig = go.Figure(
        go.Bar(
            x=selected["average"],
            y=selected["Department_Name"],
            orientation="h",
            marker={"color": colors, "cornerradius": 6},
            customdata=customdata,
            hovertemplate=(
                "<b>%{y}</b><br>Average base salary: %{x:,.2f}"
                "<br>Records: %{customdata[0]:,}<extra></extra>"
            ),
        )
    )
    fig.update_layout(
        xaxis_title="Average base salary",
        yaxis_title=None,
        xaxis_tickformat=",",
        showlegend=False,
        margin={"l": 16, "r": 18, "t": 50, "b": 18},
    )
    highest = grouped.loc[grouped["average"].idxmax()]
    lowest = grouped.loc[grouped["average"].idxmin()]
    takeaway = (
        f"{highest['Department_Name']} has the highest average base salary "
        f"({format_number(float(highest['average']), 2)} across "
        f"{int(highest['records']):,} records); {lowest['Department_Name']} "
        f"has the lowest ({format_number(float(lowest['average']), 2)} across "
        f"{int(lowest['records']):,} records)."
    )
    return finish_figure(
        fig, "Highest and lowest average base salary by department", height=440
    ), takeaway


def department_count_chart(data: pd.DataFrame) -> go.Figure:
    """Show the departments with the most filtered salary records."""
    counts = (
        data.groupby("Department_Name", dropna=False)
        .size()
        .sort_values(ascending=False)
        .head(10)
        .sort_values(ascending=True)
    )
    fig = go.Figure(
        go.Bar(
            x=counts.values,
            y=counts.index.astype(str),
            orientation="h",
            marker={"color": ACCENT, "cornerradius": 6},
            hovertemplate="<b>%{y}</b><br>Salary records: %{x:,}<extra></extra>",
        )
    )
    fig.update_layout(
        xaxis_title="Salary records",
        yaxis_title=None,
        showlegend=False,
    )
    return finish_figure(fig, "Departments by record count", height=400)


def gender_salary_chart(data: pd.DataFrame) -> tuple[go.Figure, str]:
    """Compare filtered base salary distributions across gender values."""
    genders = sorted(data["Gender"].dropna().astype(str).unique().tolist())
    color_map = {
        gender: [NAVY, ACCENT, ACCENT_LIGHT, SLATE][index % 4]
        for index, gender in enumerate(genders)
    }
    fig = go.Figure()
    for gender in genders:
        values = data.loc[data["Gender"].astype(str) == gender, BASE_SALARY]
        fig.add_trace(
            go.Box(
                y=values,
                name=gender,
                marker={"color": color_map[gender], "size": 4, "opacity": 0.55},
                line={"color": color_map[gender], "width": 1.5},
                boxpoints="outliers",
                hovertemplate=(
                    f"Group {html.escape(gender)}<br>Base salary: "
                    "%{y:,.2f}<extra></extra>"
                ),
            )
        )
    fig.update_layout(
        xaxis_title="Gender",
        yaxis_title="Base salary",
        yaxis_tickformat=",",
        showlegend=False,
    )

    medians = data.groupby("Gender")[BASE_SALARY].agg(["median", "size"])
    if len(medians) >= 2:
        highest = medians["median"].idxmax()
        lowest = medians["median"].idxmin()
        gap = float(medians.loc[highest, "median"] - medians.loc[lowest, "median"])
        takeaway = (
            f"Median base salary is {format_number(gap, 2)} higher in group "
            f"{highest} than group {lowest} in this selection. This is a descriptive "
            "comparison of the available records."
        )
    else:
        group = str(medians.index[0])
        takeaway = (
            f"The current selection contains only group {group}, so the chart shows "
            "its base salary distribution without a group comparison."
        )
    return finish_figure(fig, "Base salary distribution by gender"), takeaway


def overtime_relationship_chart(data: pd.DataFrame) -> tuple[go.Figure, str]:
    """Show the filtered relationship between base salary and overtime pay."""
    hover_columns = [
        column
        for column in ["Department_Name", "Division", "Gender", "Grade"]
        if column in data.columns
    ]
    customdata = data[hover_columns].astype(str).to_numpy() if hover_columns else None
    hover_lines = "".join(
        f"<br>{html.escape(column.replace('_', ' '))}: %{{customdata[{index}]}}"
        for index, column in enumerate(hover_columns)
    )
    fig = go.Figure(
        go.Scatter(
            x=data[BASE_SALARY],
            y=data["Overtime_Pay"],
            mode="markers",
            name="Salary records",
            customdata=customdata,
            marker={"color": ACCENT, "size": 7, "opacity": 0.42},
            hovertemplate=(
                "Base salary: %{x:,.2f}<br>Overtime pay: %{y:,.2f}"
                f"{hover_lines}<extra></extra>"
            ),
        )
    )
    fig.update_layout(
        xaxis_title="Base salary",
        yaxis_title="Overtime pay",
        xaxis_tickformat=",",
        yaxis_tickformat=",",
        showlegend=False,
    )
    correlation = data[[BASE_SALARY, "Overtime_Pay"]].corr().iloc[0, 1]
    if pd.isna(correlation):
        takeaway = "A correlation cannot be calculated because one pay field has no variation."
    else:
        takeaway = (
            f"Pearson correlation between base salary and overtime pay is "
            f"{float(correlation):.2f} across the selected records."
        )
    return finish_figure(fig, "Base salary and overtime pay"), takeaway


def grade_salary_chart(data: pd.DataFrame) -> tuple[go.Figure, str]:
    """Compare grades at the highest and lowest median base salary."""
    grouped = (
        data.groupby("Grade", dropna=False)[BASE_SALARY]
        .agg(median="median", records="size")
        .reset_index()
    )
    high = grouped.nlargest(5, "median")
    low = grouped.nsmallest(5, "median")
    selected = pd.concat([high, low]).drop_duplicates("Grade")
    selected = selected.sort_values("median", ascending=True)
    high_grades = set(high["Grade"].astype(str))
    colors = [
        ACCENT if str(grade) in high_grades else PALE
        for grade in selected["Grade"]
    ]
    fig = go.Figure(
        go.Bar(
            x=selected["median"],
            y=selected["Grade"].astype(str),
            orientation="h",
            marker={"color": colors, "cornerradius": 6},
            customdata=selected[["records"]].to_numpy(),
            hovertemplate=(
                "<b>%{y}</b><br>Median base salary: %{x:,.2f}"
                "<br>Records: %{customdata[0]:,}<extra></extra>"
            ),
        )
    )
    fig.update_layout(
        xaxis_title="Median base salary",
        yaxis_title=None,
        xaxis_tickformat=",",
        showlegend=False,
    )
    highest = grouped.loc[grouped["median"].idxmax()]
    lowest = grouped.loc[grouped["median"].idxmin()]
    takeaway = (
        f"Grade {highest['Grade']} has the highest median base salary "
        f"({format_number(float(highest['median']), 2)}); grade {lowest['Grade']} "
        f"has the lowest ({format_number(float(lowest['median']), 2)})."
    )
    return finish_figure(
        fig, "Highest and lowest median base salary by grade", height=420
    ), takeaway


def show_chart(fig: go.Figure, key: str) -> None:
    """Display a Plotly chart using the shared responsive layout."""
    with st.container(border=True):
        st.plotly_chart(
            fig,
            width="stretch",
            theme=None,
            key=key,
            config={"displayModeBar": False, "responsive": True},
        )


def show_takeaway(text: str) -> None:
    """Render a concise chart takeaway."""
    st.markdown(
        f'<div class="takeaway"><span>Finding</span>{html.escape(text)}</div>',
        unsafe_allow_html=True,
    )


def render_overview(data: pd.DataFrame) -> None:
    st.subheader("Overview")
    st.caption(f"Showing {len(data):,} of the cleaned salary records.")
    left, right = st.columns([1.25, 1], gap="large")
    with left:
        fig, takeaway = salary_distribution_chart(data)
        show_chart(fig, "overview_salary_distribution")
        show_takeaway(takeaway)
    with right:
        fig, takeaway = pay_component_chart(data)
        show_chart(fig, "overview_pay_components")
        show_takeaway(takeaway)

    st.markdown("#### Department coverage")
    show_chart(department_count_chart(data), "overview_department_counts")


def render_compensation(data: pd.DataFrame) -> None:
    st.subheader("Compensation")
    st.caption("Pay amounts use the numeric values recorded in the source file.")
    left, right = st.columns([1, 1], gap="large")
    with left:
        fig, takeaway = pay_component_chart(data)
        show_chart(fig, "compensation_components")
        show_takeaway(takeaway)
    with right:
        fig, takeaway = salary_distribution_chart(data)
        show_chart(fig, "compensation_salary_distribution")
        show_takeaway(takeaway)

    st.markdown("#### Additional analysis")
    fig, takeaway = overtime_relationship_chart(data)
    show_chart(fig, "compensation_overtime_relationship")
    show_takeaway(takeaway)


def render_departments(data: pd.DataFrame) -> None:
    st.subheader("Departments")
    st.caption("Department comparisons update with the active sidebar filters.")
    fig, takeaway = department_salary_chart(data)
    show_chart(fig, "department_salary_extremes")
    show_takeaway(takeaway)
    st.markdown("#### Record coverage")
    show_chart(department_count_chart(data), "department_record_counts")


def render_salary_profile(data: pd.DataFrame) -> None:
    st.subheader("Salary profile")
    st.caption(
        "The file contains salary records but no employee identifier, so counts are "
        "record counts rather than verified unique people."
    )
    left, right = st.columns([1, 1], gap="large")
    with left:
        fig, takeaway = gender_salary_chart(data)
        show_chart(fig, "profile_gender_salary")
        show_takeaway(takeaway)
    with right:
        fig, takeaway = grade_salary_chart(data)
        show_chart(fig, "profile_grade_salary")
        show_takeaway(takeaway)


def render_key_insights(audit: dict[str, Any]) -> None:
    """Present the notebook's recorded findings and note its scope."""
    st.subheader("Key insights from the notebook")
    missing_text = ", ".join(
        f"{count:,} missing values in {column}"
        for column, count in audit["missing_values"].items()
    )
    missing_sentence = (
        f"It also recorded {missing_text}."
        if missing_text
        else "No missing values were recorded."
    )

    st.markdown(
        f"""
        <div class="insight-card">
          <div class="insight-label">Data quality and cleaning</div>
          <div class="insight-copy">
            The source contains {audit['raw_rows']:,} rows and {audit['raw_columns']} columns.
            The notebook found {audit['duplicates']:,} duplicate rows.
            {html.escape(missing_sentence)}
            After de-duplication, {audit['rows_after_deduplication']:,} rows remain.
            It fills categorical gaps with the mode and numeric gaps with the median, then
            trims {audit['trimmed_rows']:,} rows outside the 1st and 99th percentile bounds
            ({format_number(audit['lower_salary_bound'], 2)} to
            {format_number(audit['upper_salary_bound'], 2)}). The resulting cleaned sample
            contains {audit['clean_rows']:,} rows. The notebook uses
            {html.escape(audit['target_column'])} as its target.
            {html.escape(audit['sampling_note'])}
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("#### Linear regression holdout results")
    metric_columns = st.columns(3, gap="small")
    metric_rows = [
        ("Mean absolute error", NOTEBOOK_METRICS["MAE"]),
        ("Root mean squared error", NOTEBOOK_METRICS["RMSE"]),
        ("R²", NOTEBOOK_METRICS["R2"]),
    ]
    for column, (label, value) in zip(metric_columns, metric_rows):
        if label == "R²":
            display_value = f"{value:.4f} ({value:.2%})"
        else:
            display_value = format_number(value, 2)
        with column:
            st.markdown(
                f'<div class="result-card"><span>{html.escape(label)}</span>'
                f"<strong>{html.escape(display_value)}</strong></div>",
                unsafe_allow_html=True,
            )

    positive_features = [
        feature for feature, direction in NOTEBOOK_TOP_COEFFICIENTS if direction == "positive"
    ]
    negative_features = [
        feature for feature, direction in NOTEBOOK_TOP_COEFFICIENTS if direction == "negative"
    ]
    positive_text = ", ".join(positive_features)
    negative_text = ", ".join(negative_features)
    st.markdown(
        f"""
        <div class="insight-card">
          <div class="insight-label">Model signal</div>
          <div class="insight-copy">
            All ten largest absolute coefficients in the notebook's chart are Grade
            indicators. Positive terms: {html.escape(positive_text)}. Negative terms:
            {html.escape(negative_text)}. These are model associations, not causal pay effects.
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.caption(
        "The notebook uses an 80/20 train-test split with random_state=42. "
        "These saved model scores describe its original cleaned sample and do not change "
        "with sidebar filters."
    )
    st.info(
        "Although later notebook text mentions Random Forest and XGBoost, the executed "
        "model cell trains and scores Linear Regression only."
    )


def render_empty_state() -> None:
    st.info("No salary records match these filters. Adjust the selections in the sidebar.")


def main() -> None:
    st.set_page_config(
        page_title="Employee Salary Insights",
        page_icon="📊",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    configure_plotly_template()
    inject_styles()

    st.markdown(
        '<section class="dashboard-hero">'
        '<div class="dashboard-eyebrow">Salary analytics</div>'
        '<h1>Employee salary insights</h1>'
        '<p class="muted-copy">A clear, interactive view of base pay, overtime and longevity pay '
        "across the cleaned salary records.</p>"
        "</section>",
        unsafe_allow_html=True,
    )

    if not DATA_PATH.exists():
        st.error("Place Employee_Salaries.csv beside app.py, then refresh this page.")
        st.stop()

    try:
        data, audit = load_data(str(DATA_PATH), DATA_PATH.stat().st_mtime_ns)
    except (FileNotFoundError, RuntimeError, ValueError, pd.errors.ParserError) as error:
        st.error(f"Unable to load the salary dataset: {error}")
        st.stop()

    selections = sidebar_filters(data)
    filtered = apply_filters(data, selections)
    csv_bytes = filtered.to_csv(index=False).encode("utf-8")
    st.sidebar.download_button(
        "Download filtered CSV",
        data=csv_bytes,
        file_name="filtered_salary_records.csv",
        mime="text/csv",
        width="stretch",
        help="Downloads the notebook-cleaned rows that match the current filters.",
    )

    if filtered.empty:
        render_empty_state()
    else:
        render_kpi_row(filtered)

    active_view = st.pills(
        "",
        options=["Overview", "Compensation", "Departments", "Salary profile", "Key insights"],
        format_func=lambda label: {
            "Overview": "Overview",
            "Compensation": "Compensation",
            "Departments": "Departments",
            "Salary profile": "Profile",
            "Key insights": "Insights",
        }[label],
        default="Overview",
        selection_mode="single",
        key="dashboard_view",
        label_visibility="collapsed",
        width="stretch",
        wrap=False,
    )
    if active_view == "Overview":
        if not filtered.empty:
            render_overview(filtered)
    elif active_view == "Compensation":
        if not filtered.empty:
            render_compensation(filtered)
    elif active_view == "Departments":
        if not filtered.empty:
            render_departments(filtered)
    elif active_view == "Salary profile":
        if not filtered.empty:
            render_salary_profile(filtered)
    elif active_view == "Key insights":
        render_key_insights(audit)


if __name__ == "__main__":
    main()
