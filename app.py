"""
AI Data Analyst Assistant
===========================
A beginner-friendly Streamlit app that lets you upload CSV/Excel files,
explores the dataset automatically, and chat with Google Gemini about your data.

Run locally:
    streamlit run app.py
"""

from __future__ import annotations

import json
import numbers
import os
import re
import time
import traceback
from io import BytesIO
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv
from google import genai
from google.genai import types

# Load GEMINI_API_KEY from a local .env file if present (optional convenience).
load_dotenv()

# ---------------------------------------------------------------------------
# Page configuration (must be the first Streamlit command in the script)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="AI Data Analyst Assistant",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Professional dark theme (custom CSS injected into the Streamlit page)
# ---------------------------------------------------------------------------
DARK_THEME_CSS = """
<style>
    /* Main app background */
    .stApp {
        background: linear-gradient(165deg, #0f1419 0%, #1a2332 45%, #121820 100%);
        color: #e8eaed;
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background-color: #0d1117;
        border-right: 1px solid #30363d;
    }
    [data-testid="stSidebar"] .stMarkdown {
        color: #c9d1d9;
    }

    /* Headings */
    h1, h2, h3 {
        color: #f0f6fc !important;
        font-weight: 600 !important;
    }

    /* Metric cards */
    [data-testid="stMetric"] {
        background: #161b22;
        border: 1px solid #30363d;
        border-radius: 10px;
        padding: 12px 16px;
    }
    [data-testid="stMetricLabel"] {
        color: #8b949e !important;
    }
    [data-testid="stMetricValue"] {
        color: #58a6ff !important;
    }

    /* Chat messages */
    .stChatMessage {
        background-color: #161b22;
        border: 1px solid #30363d;
        border-radius: 12px;
    }

    /* DataFrames */
    [data-testid="stDataFrame"] {
        border: 1px solid #30363d;
        border-radius: 8px;
    }

    /* Primary buttons */
    .stButton > button[kind="primary"] {
        background: linear-gradient(90deg, #238636, #2ea043);
        border: none;
        color: white;
        font-weight: 600;
    }

    /* Info / success boxes */
    .stAlert {
        border-radius: 8px;
    }

    /* Hide default Streamlit footer for a cleaner portfolio look */
    footer { visibility: hidden; }

    /* Subtitle helper class */
    .app-subtitle {
        color: #8b949e;
        font-size: 1.05rem;
        margin-bottom: 1.5rem;
    }
</style>
"""
st.markdown(DARK_THEME_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Session state — Streamlit reruns the script on every interaction.
# We store persistent data in st.session_state so it survives reruns.
# ---------------------------------------------------------------------------
def init_session_state() -> None:
    """Initialize keys used across the app (only on first load)."""
    defaults = {
        "df": None,                    # Uploaded pandas DataFrame
        "filename": None,              # Original file name
        "analysis": None,              # Dict from analyze_dataset()
        "chat_messages": [],           # List of {"role": "user"|"assistant", "content": str}
        "executive_summary": None,     # Cached Gemini executive summary text
        "pending_question": None,      # Filled when user clicks a suggested question button
        "last_ai_error": None,         # Stores last Gemini error details for debugging
        "last_ai_trace": [],           # Human-readable AI request progress for debugging
        "resolved_model_name": None,   # Actual working model name after validation/fallback
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


init_session_state()


# ---------------------------------------------------------------------------
# DATA LOADING
# ---------------------------------------------------------------------------
def load_uploaded_file(uploaded_file) -> pd.DataFrame:
    """
    Read CSV or Excel from Streamlit's UploadedFile object into a DataFrame.

    Args:
        uploaded_file: Streamlit UploadedFile (has .name and .getvalue()).

    Returns:
        pandas DataFrame.

    Raises:
        ValueError: If the file extension is not supported.
    """
    name = uploaded_file.name.lower()
    raw = uploaded_file.getvalue()

    if name.endswith(".csv"):
        # Try UTF-8 first; fall back to latin-1 for older exports
        try:
            return pd.read_csv(BytesIO(raw), encoding="utf-8")
        except UnicodeDecodeError:
            return pd.read_csv(BytesIO(raw), encoding="latin-1")

    if name.endswith((".xlsx", ".xls")):
        return pd.read_excel(BytesIO(raw))

    raise ValueError("Unsupported format. Please upload a .csv, .xlsx, or .xls file.")


# ---------------------------------------------------------------------------
# AUTOMATIC DATASET ANALYSIS
# ---------------------------------------------------------------------------
def detect_domain(df: pd.DataFrame) -> str:
    """
    Guess the business domain from column names (simple keyword matching).
    This helps tailor suggested questions — not meant to be perfect ML.
    """
    columns_text = " ".join(str(c).lower() for c in df.columns)

    rules = [
        (
            "Sales & Commerce",
            ["sales", "revenue", "profit", "order", "customer", "product", "sku", "price"],
        ),
        ("Marketing", ["campaign", "click", "impression", "conversion", "ctr", "ad"]),
        ("Human Resources", ["employee", "salary", "department", "hire", "attrition"]),
        ("Finance", ["expense", "budget", "invoice", "payment", "balance", "ledger"]),
        ("Healthcare", ["patient", "diagnosis", "hospital", "treatment", "doctor"]),
        ("Logistics", ["shipment", "delivery", "warehouse", "freight", "carrier"]),
        ("Real Estate", ["property", "rent", "lease", "sqft", "bedroom"]),
    ]

    scores: dict[str, int] = {}
    for domain, keywords in rules:
        scores[domain] = sum(1 for kw in keywords if kw in columns_text)

    best_domain = max(scores, key=scores.get)
    if scores[best_domain] == 0:
        return "General Business Data"
    return best_domain


def analyze_dataset(df: pd.DataFrame) -> dict[str, Any]:
    """
    Build a structured summary of the dataset for display and for Gemini context.

    Returns a dictionary with row/column counts, missing values, duplicates,
    dtypes, numeric/categorical column lists, and detected domain.
    """
    missing = df.isnull().sum()
    missing_cols = missing[missing > 0]

    return {
        "rows": len(df),
        "columns": len(df.columns),
        "column_names": list(df.columns),
        "missing_total": int(missing.sum()),
        "missing_by_column": missing_cols.to_dict(),
        "duplicate_rows": int(df.duplicated().sum()),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "numeric_columns": df.select_dtypes(include="number").columns.tolist(),
        "categorical_columns": df.select_dtypes(
            include=["object", "category", "bool"]
        ).columns.tolist(),
        "datetime_columns": df.select_dtypes(
            include=["datetime64[ns]", "datetime64"]
        ).columns.tolist(),
        "domain": detect_domain(df),
        "memory_mb": round(df.memory_usage(deep=True).sum() / 1024**2, 2),
    }


# ---------------------------------------------------------------------------
# SUGGESTED QUESTIONS (rule-based templates — no API cost)
# ---------------------------------------------------------------------------
def generate_suggested_questions(analysis: dict[str, Any]) -> list[str]:
    """
    Create clickable example questions based on detected domain and columns.
    """
    domain = analysis["domain"]
    numeric = analysis["numeric_columns"]
    categorical = analysis["categorical_columns"]
    cols = analysis["column_names"]

    questions: list[str] = [
        "Give me 10 actionable business insights from this dataset.",
        "What data quality issues should I fix before analysis?",
        "Generate an executive summary for leadership.",
    ]

    # Domain-specific starters
    domain_map = {
        "Sales & Commerce": [
            "Which products are most profitable?",
            "Which region performs best?",
            "Show monthly sales trend.",
        ],
        "Marketing": [
            "Which campaign has the best conversion rate?",
            "Show trend of clicks or impressions over time.",
        ],
        "Human Resources": [
            "Which department has the highest average salary?",
            "What factors correlate with employee attrition?",
        ],
        "Finance": [
            "What are the largest expense categories?",
            "Show monthly cash flow trend.",
        ],
    }
    questions.extend(domain_map.get(domain, []))

    # Column-aware suggestions (use first few meaningful columns)
    if numeric and categorical:
        questions.append(
            f"Compare average {numeric[0]} across {categorical[0]} categories."
        )
        questions.append(
            f"Show a bar chart of {numeric[0]} by {categorical[0]}."
        )

    if len(numeric) >= 2:
        questions.append(
            f"Is there a correlation between {numeric[0]} and {numeric[1]}?"
        )

    # Date + metric → trend question
    if analysis["datetime_columns"] and numeric:
        questions.append(
            f"Show a line chart of {numeric[0]} over time."
        )

    # Deduplicate while preserving order
    seen: set[str] = set()
    unique: list[str] = []
    for q in questions:
        if q not in seen:
            seen.add(q)
            unique.append(q)
    return unique[:12]


# ---------------------------------------------------------------------------
# GEMINI API
# ---------------------------------------------------------------------------
GEMINI_GENERATE_CONTENT_ACTION = "generateContent"
GEMINI_REQUEST_TIMEOUT_MS = 60_000
GEMINI_MAX_OUTPUT_TOKENS = 1_200
GEMINI_MAX_RETRIES = 3
GEMINI_RETRY_BASE_DELAY_SECONDS = 1.0
LOCAL_FALLBACK_WARNING = (
    "AI service temporarily unavailable. Answer generated from local dataset analysis."
)

# Prefer fast text-capable Gemini families, but never call a model unless the
# current API key returned it from client.models.list().
PREFERRED_GEMINI_MODEL_PATTERNS = (
    "gemini-3-flash",
    "gemini-2.5-flash",
    "gemini-2.5-pro",
    "gemini-2.0-flash",
    "gemini-flash",
    "gemini-pro",
)


def _extract_text_from_gemini_response(response: Any) -> str:
    """
    The Gemini SDK sometimes returns `response.text == None` (e.g., safety blocks,
    empty candidates, tool-only outputs). This helper extracts text more safely.
    """
    # Preferred path (when available)
    text = getattr(response, "text", None)
    if isinstance(text, str) and text.strip():
        return text.strip()

    # Fallback: iterate candidates/parts (SDK structure varies by version)
    candidates = getattr(response, "candidates", None) or []
    parts_text: list[str] = []
    for cand in candidates:
        content = getattr(cand, "content", None)
        parts = getattr(content, "parts", None) or []
        for p in parts:
            t = getattr(p, "text", None)
            if isinstance(t, str) and t.strip():
                parts_text.append(t.strip())
    if parts_text:
        return "\n".join(parts_text).strip()

    # If we get here, we genuinely have no text to show.
    return ""


def _get_gemini_client(api_key: str) -> genai.Client:
    """
    Create (or reuse) a Gemini client for the given API key.

    Streamlit reruns frequently; creating a new client each time is okay, but we
    cache it in session_state to reduce overhead and keep behavior consistent.
    """
    cached_key = st.session_state.get("_gemini_client_key")
    cached_client = st.session_state.get("_gemini_client")
    if cached_client is not None and cached_key == api_key:
        return cached_client

    client = genai.Client(api_key=api_key)
    st.session_state["_gemini_client_key"] = api_key
    st.session_state["_gemini_client"] = client
    st.session_state["resolved_model_name"] = None
    st.session_state["_gemini_generate_models"] = None
    return client


def _reset_ai_trace(label: str) -> None:
    """Start a visible trace for the latest AI request."""
    st.session_state["last_ai_trace"] = [label]


def _add_ai_trace(message: str) -> None:
    """Append a visible trace message for the latest AI request."""
    trace = st.session_state.get("last_ai_trace", [])
    trace.append(message)
    st.session_state["last_ai_trace"] = trace


def _gemini_generation_config() -> types.GenerateContentConfig:
    """Shared Gemini request settings for summary and chat calls."""
    return types.GenerateContentConfig(
        system_instruction=SYSTEM_PROMPT,
        max_output_tokens=GEMINI_MAX_OUTPUT_TOKENS,
        http_options=types.HttpOptions(timeout=GEMINI_REQUEST_TIMEOUT_MS),
    )


class GeminiTransientError(RuntimeError):
    """Raised when Gemini is temporarily unavailable after retry attempts."""


def _exception_field_text(exc: Exception) -> str:
    """Collect common SDK/HTTP exception fields for retry classification."""
    values = [str(exc), exc.__class__.__name__]
    for attr in ("code", "status", "status_code", "reason", "message"):
        value = getattr(exc, attr, None)
        if value is not None:
            values.append(str(value))
    return " ".join(values)


def is_retryable_gemini_error(exc: Exception) -> bool:
    """Return True for transient Gemini, timeout, and network failures."""
    if isinstance(exc, (TimeoutError, ConnectionError)):
        return True

    text = _exception_field_text(exc).lower()
    retry_markers = (
        "503",
        "429",
        "unavailable",
        "resource_exhausted",
        "resource exhausted",
        "timeout",
        "timed out",
        "deadline",
        "network",
        "connection",
        "temporarily unavailable",
    )
    return any(marker in text for marker in retry_markers)


def _model_supports_generate_content(model: Any) -> bool:
    """Return True when a listed model supports standard text generation."""
    supported_actions = getattr(model, "supported_actions", None) or []
    return GEMINI_GENERATE_CONTENT_ACTION in supported_actions


def _rank_gemini_model_name(model_name: str) -> tuple[int, int, str]:
    """
    Rank discovered models without relying on a hardcoded candidate list.

    Lower tuples sort first. Preview models stay usable, but stable flash/pro
    text models are preferred when both are available.
    """
    normalized = model_name.lower()
    pattern_rank = next(
        (
            index
            for index, pattern in enumerate(PREFERRED_GEMINI_MODEL_PATTERNS)
            if pattern in normalized
        ),
        len(PREFERRED_GEMINI_MODEL_PATTERNS),
    )
    preview_penalty = 1 if "preview" in normalized or "experimental" in normalized else 0
    return pattern_rank, preview_penalty, normalized


def discover_gemini_generate_models(client: genai.Client) -> list[str]:
    """
    List Gemini models available to this API key that support generateContent.

    Google GenAI's current model endpoint returns resource names such as
    `models/gemini-...`; using those returned names avoids 404s from stale,
    unavailable, or region/account-specific hardcoded names.
    """
    cached_models = st.session_state.get("_gemini_generate_models")
    if cached_models:
        return cached_models

    discovered: list[str] = []
    for model in client.models.list():
        model_name = getattr(model, "name", None)
        if (
            isinstance(model_name, str)
            and "gemini" in model_name.lower()
            and _model_supports_generate_content(model)
        ):
            discovered.append(model_name)

    ordered = sorted(dict.fromkeys(discovered), key=_rank_gemini_model_name)
    st.session_state["_gemini_generate_models"] = ordered
    return ordered


def validate_and_configure_gemini(api_key: str) -> tuple[genai.Client, str]:
    """
    Configure the Gemini client and return a working (client, model_name).

    Why this exists:
    - Model availability differs by region/account/API key.
    - Hardcoded or deprecated model names can fail with 404 NOT_FOUND.
    - We want a clean, visible error when nothing works.
    """
    client = _get_gemini_client(api_key)

    # Reuse the resolved model if we already found one this session.
    if st.session_state.get("resolved_model_name"):
        return client, st.session_state["resolved_model_name"]

    try:
        model_candidates = discover_gemini_generate_models(client)
    except Exception as exc:
        raise RuntimeError(
            "Could not list Gemini models for this API key. Check that the key is "
            "valid and has access to the Gemini API."
        ) from exc

    if not model_candidates:
        raise RuntimeError(
            "No Gemini models that support generateContent were returned for this API key."
        )

    last_error: Exception | None = None
    tried_models: list[str] = []
    for model_name in model_candidates:
        tried_models.append(model_name)
        try:
            # Tiny smoke test to confirm the model actually works with this key.
            resp = client.models.generate_content(
                model=model_name,
                contents="Reply with the single word: OK",
                config=_gemini_generation_config(),
            )
            extracted = _extract_text_from_gemini_response(resp)
            if "OK" in extracted.upper():
                st.session_state.resolved_model_name = model_name
                return client, model_name
        except Exception as exc:
            last_error = exc
            continue

    # If no model works, raise the last error with context.
    raise RuntimeError(
        "Could not find a working Gemini model for this API key. "
        "Tried discovered generateContent models: " + ", ".join(tried_models)
    ) from last_error


def validate_and_configure_gemini_with_retries(api_key: str) -> tuple[genai.Client, str, str]:
    """Validate Gemini model access with retries for transient service failures."""
    last_error: Exception | None = None
    for attempt in range(GEMINI_MAX_RETRIES + 1):
        try:
            if attempt:
                _add_ai_trace(f"Validation retry attempt {attempt}/{GEMINI_MAX_RETRIES}")
            client, model_name = validate_and_configure_gemini(api_key)
            return client, model_name, "Retry" if attempt else "Gemini"
        except Exception as exc:
            last_error = exc
            if not is_retryable_gemini_error(exc):
                raise
            if attempt >= GEMINI_MAX_RETRIES:
                break
            delay = GEMINI_RETRY_BASE_DELAY_SECONDS * (2 ** attempt)
            _add_ai_trace(f"Transient Gemini validation error: {exc}. Waiting {delay:.1f}s")
            time.sleep(delay)

    raise GeminiTransientError(
        f"Gemini validation unavailable after {GEMINI_MAX_RETRIES + 1} attempts: {last_error}"
    ) from last_error


SYSTEM_PROMPT = """You are an expert data analyst assistant helping business users
understand their datasets. You receive dataset metadata, statistics, and a small sample.

Guidelines:
- Answer clearly in plain English with bullet points when helpful.
- Base answers ONLY on the provided data context; say when something cannot be verified.
- For calculations, describe what you would check and use the sample/stats given.
- When the user asks for a chart or visualization, you MUST include a fenced JSON block
  exactly in this format (no extra keys):

```chart
{
  "chart_type": "bar|line|scatter|pie|histogram|box",
  "x": "column_name",
  "y": "column_name_or_null",
  "color": "optional_column_or_null",
  "title": "Chart title",
  "aggregation": "sum|mean|count|null"
}
```

- Use only column names that exist in the dataset.
- If a chart is not appropriate, answer without a chart block.
- Keep responses concise but insightful for business stakeholders.
"""


def build_data_context(df: pd.DataFrame, analysis: dict[str, Any]) -> str:
    """
    Compress the dataset into text for the LLM (schema + stats + sample rows).
    Sending the entire huge file would exceed token limits — we send a summary.
    """
    sample_rows = min(15, len(df))
    sample = df.head(sample_rows).to_csv(index=False)

    describe_numeric = ""
    if analysis["numeric_columns"]:
        describe_numeric = df[analysis["numeric_columns"]].describe().to_string()

    lines = [
        f"Filename context rows={analysis['rows']} columns={analysis['columns']}",
        f"Detected domain: {analysis['domain']}",
        f"Duplicate rows: {analysis['duplicate_rows']}",
        f"Total missing values: {analysis['missing_total']}",
        f"Column names: {', '.join(analysis['column_names'])}",
        f"Data types: {json.dumps(analysis['dtypes'])}",
        f"Numeric columns: {analysis['numeric_columns']}",
        f"Categorical columns: {analysis['categorical_columns']}",
        f"Datetime columns: {analysis['datetime_columns']}",
    ]

    if analysis["missing_by_column"]:
        lines.append(f"Missing by column: {analysis['missing_by_column']}")

    if describe_numeric:
        lines.append(f"Numeric summary statistics:\n{describe_numeric}")

    lines.append(f"Sample data (first {sample_rows} rows):\n{sample}")
    return "\n".join(lines)


def ask_gemini(client: genai.Client, model_name: str, user_question: str, data_context: str) -> str:
    """
    Send the user question plus dataset context to Gemini and return text.
    """
    prompt = f"""DATASET CONTEXT:
{data_context}

USER QUESTION:
{user_question}
"""
    response = client.models.generate_content(
        model=model_name,
        contents=prompt,
        config=_gemini_generation_config(),
    )
    extracted = _extract_text_from_gemini_response(response)
    if not extracted:
        # Provide a helpful message rather than silently failing or crashing.
        raise RuntimeError(
            "Gemini returned an empty response (possibly blocked by safety filters, "
            "or the SDK returned a non-text output). Try rephrasing your question."
        )
    return extracted


def ask_gemini_with_retries(
    client: genai.Client,
    model_name: str,
    user_question: str,
    data_context: str,
) -> tuple[str, str]:
    """
    Ask Gemini with retries for transient service failures.

    Returns (answer, path), where path is "Gemini" for first-try success or
    "Retry" when a later attempt succeeds.
    """
    last_error: Exception | None = None
    for attempt in range(GEMINI_MAX_RETRIES + 1):
        try:
            if attempt:
                _add_ai_trace(f"Retry attempt {attempt}/{GEMINI_MAX_RETRIES}")
            answer = ask_gemini(client, model_name, user_question, data_context)
            return answer, "Retry" if attempt else "Gemini"
        except Exception as exc:
            last_error = exc
            if not is_retryable_gemini_error(exc):
                raise
            if attempt >= GEMINI_MAX_RETRIES:
                break
            delay = GEMINI_RETRY_BASE_DELAY_SECONDS * (2 ** attempt)
            _add_ai_trace(f"Transient Gemini error: {exc}. Waiting {delay:.1f}s")
            time.sleep(delay)

    raise GeminiTransientError(
        f"Gemini unavailable after {GEMINI_MAX_RETRIES + 1} attempts: {last_error}"
    ) from last_error


def _format_value(value: Any) -> str:
    """Format scalar values for local analysis answers."""
    if pd.isna(value):
        return "N/A"
    if isinstance(value, numbers.Number):
        return f"{value:,.2f}" if abs(float(value)) % 1 else f"{value:,.0f}"
    return str(value)


def _find_column(
    df: pd.DataFrame,
    keywords: list[str],
    *,
    numeric: bool | None = None,
    datetime: bool = False,
) -> str | None:
    """Find the best matching dataframe column by name and optional dtype."""
    if datetime:
        parsed_matches: list[str] = []
        date_candidates = df.select_dtypes(include=["datetime64[ns]", "datetime64"]).columns.tolist()
        date_candidates.extend(
            [
                col
                for col in df.columns
                if any(keyword in str(col).lower() for keyword in keywords)
                and col not in date_candidates
            ]
        )
        for col in date_candidates:
            parsed = pd.to_datetime(df[col], errors="coerce")
            if parsed.notna().sum() >= max(1, len(df) // 2):
                parsed_matches.append(str(col))
        for col in parsed_matches:
            if any(keyword in col.lower() for keyword in keywords):
                return col
        return parsed_matches[0] if parsed_matches else None

    candidates = list(df.columns)
    if numeric is True:
        candidates = df.select_dtypes(include="number").columns.tolist()
    elif numeric is False:
        candidates = df.select_dtypes(include=["object", "category", "bool"]).columns.tolist()

    for col in candidates:
        lower = str(col).lower()
        if any(keyword in lower for keyword in keywords):
            return str(col)
    return str(candidates[0]) if candidates else None


def _numeric_summary_lines(df: pd.DataFrame, numeric_columns: list[str]) -> list[str]:
    """Create concise local summaries for numeric columns."""
    lines: list[str] = []
    for col in numeric_columns[:5]:
        series = pd.to_numeric(df[col], errors="coerce").dropna()
        if series.empty:
            continue
        lines.append(
            f"- **{col}**: total {_format_value(series.sum())}, "
            f"average {_format_value(series.mean())}, min {_format_value(series.min())}, "
            f"max {_format_value(series.max())}"
        )
    return lines


def _top_group_lines(
    df: pd.DataFrame,
    group_col: str,
    metric_col: str | None,
    *,
    title: str,
    top_n: int = 5,
) -> list[str]:
    """Return top grouped results using sum for numeric metrics or counts otherwise."""
    if group_col not in df.columns:
        return []

    if metric_col and metric_col in df.columns:
        grouped = (
            df.groupby(group_col, dropna=False)[metric_col]
            .sum()
            .sort_values(ascending=False)
            .head(top_n)
        )
        metric_label = metric_col
    else:
        grouped = df[group_col].value_counts(dropna=False).head(top_n)
        metric_label = "records"

    lines = [f"**{title}**"]
    for index, value in grouped.items():
        lines.append(f"- {index}: {_format_value(value)} {metric_label}")
    return lines


def answer_with_local_pandas(
    df: pd.DataFrame,
    analysis: dict[str, Any],
    user_question: str,
) -> str:
    """Answer common dataset questions directly with pandas."""
    question = user_question.lower()
    numeric_columns = analysis.get("numeric_columns", [])
    categorical_columns = analysis.get("categorical_columns", [])

    sales_col = _find_column(
        df,
        ["sales", "revenue", "amount", "total", "price", "value", "profit"],
        numeric=True,
    )
    region_col = _find_column(df, ["region", "state", "country", "city", "territory"], numeric=False)
    product_col = _find_column(df, ["product", "item", "sku", "category", "name"], numeric=False)
    order_col = _find_column(df, ["order", "invoice", "transaction", "id"], numeric=False)
    date_col = _find_column(df, ["date", "month", "year", "time"], datetime=True)

    lines: list[str] = [
        "### Local dataset analysis",
        f"- Rows: **{analysis['rows']:,}**",
        f"- Columns: **{analysis['columns']}**",
        f"- Detected domain: **{analysis['domain']}**",
    ]

    if any(term in question for term in ["missing", "null", "quality"]):
        lines.append("**Missing values**")
        if analysis["missing_by_column"]:
            for col, count in sorted(analysis["missing_by_column"].items(), key=lambda item: item[1], reverse=True):
                lines.append(f"- {col}: {count:,}")
        else:
            lines.append("- No missing values detected.")
        return "\n".join(lines)

    if any(term in question for term in ["column", "stat", "summary", "summarize", "revenue", "sales", "average"]):
        lines.append("**Numeric summary**")
        summary_lines = _numeric_summary_lines(df, numeric_columns)
        lines.extend(summary_lines or ["- No numeric columns are available for summary statistics."])

    if sales_col and any(term in question for term in ["revenue", "sales", "average", "order value", "aov"]):
        sales = pd.to_numeric(df[sales_col], errors="coerce").dropna()
        if not sales.empty:
            lines.append(f"**Revenue / sales summary using `{sales_col}`**")
            lines.append(f"- Total: **{_format_value(sales.sum())}**")
            lines.append(f"- Average value: **{_format_value(sales.mean())}**")
            lines.append(f"- Median value: **{_format_value(sales.median())}**")
            if order_col and order_col in df.columns:
                order_count = df[order_col].nunique(dropna=True)
                if order_count:
                    lines.append(f"- Average order value: **{_format_value(sales.sum() / order_count)}**")

    if region_col and any(term in question for term in ["region", "highest", "top", "sales", "revenue"]):
        lines.extend(
            _top_group_lines(
                df,
                region_col,
                sales_col,
                title=f"Top regions by {sales_col or 'record count'}",
            )
        )

    if product_col and any(term in question for term in ["product", "selling", "top", "sales", "revenue"]):
        lines.extend(
            _top_group_lines(
                df,
                product_col,
                sales_col,
                title=f"Top products/categories by {sales_col or 'record count'}",
            )
        )

    if date_col and sales_col and any(term in question for term in ["trend", "monthly", "time", "over time", "basic"]):
        trend_df = df[[date_col, sales_col]].copy()
        trend_df[date_col] = pd.to_datetime(trend_df[date_col], errors="coerce")
        trend_df[sales_col] = pd.to_numeric(trend_df[sales_col], errors="coerce")
        trend_df = trend_df.dropna()
        if not trend_df.empty:
            trend = (
                trend_df.groupby(trend_df[date_col].dt.to_period("M"))[sales_col]
                .sum()
                .sort_index()
                .tail(6)
            )
            lines.append(f"**Recent monthly trend using `{date_col}` and `{sales_col}`**")
            for period, value in trend.items():
                lines.append(f"- {period}: {_format_value(value)}")

    if len(lines) <= 4:
        if categorical_columns:
            lines.extend(
                _top_group_lines(
                    df,
                    categorical_columns[0],
                    sales_col,
                    title=f"Top {categorical_columns[0]} values",
                )
            )
        lines.append("**Column statistics**")
        lines.extend(_numeric_summary_lines(df, numeric_columns) or ["- No numeric columns are available."])

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# PLOTLY CHARTS (parse JSON from Gemini response)
# ---------------------------------------------------------------------------
CHART_BLOCK_PATTERN = re.compile(r"```chart\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)


def extract_chart_spec(text: str) -> dict[str, Any] | None:
    """Pull the chart JSON object out of the model's markdown response, if any."""
    match = CHART_BLOCK_PATTERN.search(text)
    if not match:
        return None
    try:
        return json.loads(match.group(1))
    except json.JSONDecodeError:
        return None


def strip_chart_block(text: str) -> str:
    """Remove the chart JSON block from displayed text (chart rendered separately)."""
    return CHART_BLOCK_PATTERN.sub("", text).strip()


def build_plotly_chart(df: pd.DataFrame, spec: dict[str, Any]) -> go.Figure | None:
    """
    Build a Plotly figure from a chart specification dict.

    Supports: bar, line, scatter, pie, histogram, box
    Optional aggregation: sum, mean, count
    """
    chart_type = (spec.get("chart_type") or "bar").lower()
    x_col = spec.get("x")
    y_col = spec.get("y")
    color_col = spec.get("color")
    title = spec.get("title") or "Chart"
    agg = (spec.get("aggregation") or "").lower() or None

    if not x_col or x_col not in df.columns:
        return None

    plot_df = df.copy()

    # Optional aggregation for bar/line when y is provided
    if agg and y_col and y_col in plot_df.columns and x_col in plot_df.columns:
        if agg == "sum":
            plot_df = plot_df.groupby(x_col, as_index=False)[y_col].sum()
        elif agg == "mean":
            plot_df = plot_df.groupby(x_col, as_index=False)[y_col].mean()
        elif agg == "count":
            plot_df = plot_df.groupby(x_col, as_index=False).size().reset_index(name="count")
            y_col = "count"

    # Dark-theme friendly default layout
    layout_kwargs = dict(
        title=title,
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#e8eaed"),
    )

    try:
        if chart_type == "bar" and y_col and y_col in plot_df.columns:
            fig = px.bar(plot_df, x=x_col, y=y_col, color=color_col, title=title)
        elif chart_type == "line" and y_col and y_col in plot_df.columns:
            fig = px.line(plot_df, x=x_col, y=y_col, color=color_col, title=title)
        elif chart_type == "scatter" and y_col and y_col in plot_df.columns:
            fig = px.scatter(plot_df, x=x_col, y=y_col, color=color_col, title=title)
        elif chart_type == "pie":
            values = y_col if y_col and y_col in plot_df.columns else None
            fig = px.pie(plot_df, names=x_col, values=values, title=title)
        elif chart_type == "histogram":
            fig = px.histogram(plot_df, x=x_col, color=color_col, title=title)
        elif chart_type == "box" and y_col and y_col in plot_df.columns:
            fig = px.box(plot_df, x=x_col, y=y_col, color=color_col, title=title)
        else:
            # Fallback: count plot by x
            counts = plot_df[x_col].value_counts().reset_index()
            counts.columns = [x_col, "count"]
            fig = px.bar(counts, x=x_col, y="count", title=title)

        fig.update_layout(**layout_kwargs)
        return fig
    except Exception:
        return None


# ---------------------------------------------------------------------------
# UI SECTIONS
# ---------------------------------------------------------------------------
def render_sidebar() -> str | None:
    """Sidebar: branding, API key, file upload. Returns API key if set."""
    st.sidebar.title("📊 AI Data Analyst")
    st.sidebar.markdown(
        "Upload a dataset and ask questions in plain English. "
        "Powered by **Google Gemini**."
    )

    st.sidebar.divider()

    # API key: Streamlit secrets > .env / environment variable > manual sidebar entry
    try:
        api_key = st.secrets.get("GEMINI_API_KEY", "")
    except (FileNotFoundError, AttributeError):
        api_key = ""
    api_key = api_key or os.getenv("GEMINI_API_KEY", "")
    api_key = st.sidebar.text_input(
        "Google Gemini API Key",
        value=api_key,
        type="password",
        help="Get a free key at https://aistudio.google.com/apikey",
    )

    if not api_key:
        st.sidebar.warning("Enter your Gemini API key to enable AI features.")
    else:
        # Quick visual confirmation of which model is currently working.
        with st.sidebar.expander("AI status", expanded=False):
            if st.session_state.get("resolved_model_name"):
                st.success(f"Connected. Model: **{st.session_state.resolved_model_name}**")
            else:
                st.info("Key entered. Model will be validated on first question.")

            if st.session_state.get("last_ai_error"):
                st.error("Last AI error (details below).")
                st.code(st.session_state["last_ai_error"])

    st.sidebar.divider()
    st.sidebar.subheader("Upload dataset")
    uploaded = st.sidebar.file_uploader(
        "CSV or Excel file",
        type=["csv", "xlsx", "xls"],
        help="Max size depends on your Streamlit Cloud plan; local runs are more flexible.",
    )

    if uploaded is not None:
        try:
            df = load_uploaded_file(uploaded)
            st.session_state.df = df
            st.session_state.filename = uploaded.name
            st.session_state.analysis = analyze_dataset(df)
            # Reset chat when a new file is uploaded
            st.session_state.chat_messages = []
            st.session_state.executive_summary = None
            st.sidebar.success(f"Loaded **{uploaded.name}** ({len(df):,} rows)")
        except Exception as exc:
            st.sidebar.error(f"Could not read file: {exc}")

    if st.session_state.df is not None:
        st.sidebar.metric("Rows", f"{st.session_state.analysis['rows']:,}")
        st.sidebar.metric("Columns", st.session_state.analysis["columns"])

    return api_key or None


def render_overview(analysis: dict[str, Any]) -> None:
    """Show automatic analysis metrics and dtype table."""
    st.subheader("Dataset overview")

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Rows", f"{analysis['rows']:,}")
    c2.metric("Columns", analysis["columns"])
    c3.metric("Missing values", f"{analysis['missing_total']:,}")
    c4.metric("Duplicate rows", f"{analysis['duplicate_rows']:,}")
    c5.metric("Domain", analysis["domain"])

    st.caption(f"Approximate memory usage: {analysis['memory_mb']} MB")

    col_left, col_right = st.columns(2)

    with col_left:
        st.markdown("**Column data types**")
        dtype_df = pd.DataFrame(
            {"Column": list(analysis["dtypes"].keys()), "Type": list(analysis["dtypes"].values())}
        )
        st.dataframe(dtype_df, use_container_width=True, hide_index=True)

    with col_right:
        st.markdown("**Missing values by column**")
        if analysis["missing_by_column"]:
            miss_df = pd.DataFrame(
                {
                    "Column": list(analysis["missing_by_column"].keys()),
                    "Missing": list(analysis["missing_by_column"].values()),
                }
            )
            st.dataframe(miss_df, use_container_width=True, hide_index=True)
        else:
            st.success("No missing values detected.")


def render_data_preview(df: pd.DataFrame) -> None:
    """First rows + quick column stats."""
    st.subheader("Data preview")
    st.dataframe(df.head(100), use_container_width=True)
    with st.expander("Column summary (describe)"):
        st.dataframe(df.describe(include="all").transpose(), use_container_width=True)


def render_suggested_questions(questions: list[str]) -> None:
    """
    Display suggested questions as buttons.
    Clicking a button stores the question in session state for the chat handler.
    """
    st.subheader("Suggested questions")
    st.caption("Click a question to send it to the AI analyst.")

    cols = st.columns(2)
    for i, question in enumerate(questions):
        with cols[i % 2]:
            if st.button(question, key=f"suggest_{i}", use_container_width=True):
                st.session_state.pending_question = question


def render_executive_summary(
    api_key: str,
    df: pd.DataFrame,
    analysis: dict[str, Any],
) -> None:
    """Executive Summary section — one-click Gemini report for stakeholders."""
    st.subheader("Executive summary")
    st.caption(
        "A concise leadership-ready narrative: key findings, risks, and recommendations."
    )

    if st.button("Generate executive summary", type="primary"):
        with st.spinner("Gemini is writing your executive summary..."):
            try:
                client, model_name, validation_path = validate_and_configure_gemini_with_retries(api_key)
                _add_ai_trace(f"Executive summary validation path used: {validation_path}")
                context = build_data_context(df, analysis)
                prompt = (
                    "Write a professional executive summary for senior leadership. "
                    "Include: (1) Dataset overview, (2) Key findings, (3) Data quality notes, "
                    "(4) Top 5 business insights, (5) Recommended next steps. "
                    "Use clear headings and bullet points. Keep it under 500 words."
                )
                summary, path = ask_gemini_with_retries(client, model_name, prompt, context)
                _add_ai_trace(f"Executive summary path used: {path}")
                st.session_state.executive_summary = summary
            except GeminiTransientError as exc:
                _add_ai_trace("Executive summary path used: Local pandas fallback")
                _add_ai_trace(f"Gemini fallback reason: {exc}")
                st.warning(LOCAL_FALLBACK_WARNING)
                st.session_state.executive_summary = answer_with_local_pandas(
                    df,
                    analysis,
                    "executive summary revenue summary missing values column statistics basic trends",
                )
            except Exception as exc:
                st.error(f"Could not generate summary: {exc}")

    if st.session_state.executive_summary:
        st.markdown(st.session_state.executive_summary)


def process_user_question(
    api_key: str,
    df: pd.DataFrame,
    analysis: dict[str, Any],
    user_input: str,
) -> list[dict[str, Any]]:
    """
    Send one user message to Gemini, update chat history, and render chart if needed.
    Separated from render_chat() so suggested-question buttons can reuse the same logic.
    """
    new_messages: list[dict[str, Any]] = [{"role": "user", "content": user_input}]
    st.session_state.chat_messages.append(new_messages[0])

    try:
        _reset_ai_trace(f"Question received: {user_input}")
        _add_ai_trace("Validating Gemini client and model")
        client, model_name, validation_path = validate_and_configure_gemini_with_retries(api_key)
        _add_ai_trace(f"Using model: {model_name}")
        _add_ai_trace(f"Validation path used: {validation_path}")

        _add_ai_trace("Building dataframe context")
        context = build_data_context(df, analysis)
        _add_ai_trace(f"Context built: {len(context):,} characters")

        _add_ai_trace("Sending chat request to Gemini")
        raw_reply, generation_path = ask_gemini_with_retries(client, model_name, user_input, context)
        path = "Retry" if "Retry" in (validation_path, generation_path) else "Gemini"
        _add_ai_trace(f"Path used: {path}")
        _add_ai_trace(f"Gemini response received: {len(raw_reply):,} characters")

        _add_ai_trace("Parsing optional chart block")
        chart_spec = extract_chart_spec(raw_reply)
        display_text = strip_chart_block(raw_reply)
        if not display_text and chart_spec:
            display_text = "I prepared a chart for this question."

        # IMPORTANT: Do NOT store the Plotly Figure object inside session_state.
        # Streamlit can rerun/serialize state in ways that cause silent failures.
        # Instead, store the chart specification and rebuild the figure when rendering.
        assistant_message = {
            "role": "assistant",
            "content": display_text,
            "chart_spec": chart_spec,
            "path": path,
        }
        st.session_state.chat_messages.append(assistant_message)
        new_messages.append(assistant_message)
        st.session_state.last_ai_error = None
        _add_ai_trace("Assistant response stored and ready to render")
    except GeminiTransientError as exc:
        st.session_state.last_ai_error = None
        _add_ai_trace("Path used: Local pandas fallback")
        _add_ai_trace(f"Gemini fallback reason: {exc}")
        display_text = answer_with_local_pandas(df, analysis, user_input)
        assistant_message = {
            "role": "assistant",
            "content": display_text,
            "path": "Local pandas fallback",
            "fallback_warning": LOCAL_FALLBACK_WARNING,
        }
        st.session_state.chat_messages.append(assistant_message)
        new_messages.append(assistant_message)
    except Exception as exc:
        st.session_state.last_ai_error = traceback.format_exc()
        _add_ai_trace(f"Failed: {exc}")
        assistant_message = {
            "role": "assistant",
            "content": (
                "Sorry — I couldn't get a response from Gemini.\n\n"
                f"**Error:** `{exc}`\n\n"
                "Open the sidebar → **AI status** to see details."
            ),
        }
        st.session_state.chat_messages.append(assistant_message)
        new_messages.append(assistant_message)

    return new_messages


def render_chat_message(msg: dict[str, Any], df: pd.DataFrame) -> None:
    """Render one chat message and any chart requested by the assistant."""
    with st.chat_message(msg["role"]):
        if msg.get("fallback_warning"):
            st.warning(msg["fallback_warning"])
        st.markdown(msg["content"])
        chart_spec = msg.get("chart_spec")
        if chart_spec:
            fig = build_plotly_chart(df, chart_spec)
            if fig is not None:
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info(
                    "A chart was requested, but it couldn't be built from the current columns. "
                    "Try asking again with exact column names."
                )


def render_latest_ai_debug() -> None:
    """Show the latest Ask Data trace/error where the user can see it."""
    if not st.session_state.get("last_ai_trace") and not st.session_state.get("last_ai_error"):
        return

    with st.expander("Latest AI request details", expanded=bool(st.session_state.get("last_ai_error"))):
        if st.session_state.get("last_ai_trace"):
            st.markdown("**Trace**")
            st.code("\n".join(st.session_state["last_ai_trace"]))
        if st.session_state.get("last_ai_error"):
            st.markdown("**Error traceback**")
            st.code(st.session_state["last_ai_error"])


def render_chat(api_key: str, df: pd.DataFrame, analysis: dict[str, Any]) -> None:
    """Chat UI: history, input, Gemini replies, optional Plotly chart."""
    st.subheader("Ask your data")
    st.caption("Examples: profitability by product, regional performance, monthly trends.")

    # Show prior messages
    for msg in st.session_state.chat_messages:
        render_chat_message(msg, df)

    # Helpful note: entering a key in the sidebar doesn't populate your OS environment.
    # The app uses the key you type here; the terminal won't see it.
    with st.expander("Having trouble getting a response?", expanded=False):
        st.markdown(
            "- **If you entered the key in the sidebar**, that key is only used inside the app UI.\n"
            "- If Gemini errors occur, open **Sidebar → AI status** to see the full traceback.\n"
            "- If you see an error like *empty response*, try rephrasing the question.\n"
        )
        if st.session_state.get("last_ai_trace"):
            st.markdown("**Last AI trace**")
            st.code("\n".join(st.session_state["last_ai_trace"]))

    # Question from a suggested-question button (stored on previous rerun)
    pending = st.session_state.pop("pending_question", None)
    if pending:
        # Render immediately in this run so the user sees output without relying on rerun.
        with st.spinner("Analyzing..."):
            new_messages = process_user_question(api_key, df, analysis, pending)
        for msg in new_messages:
            render_chat_message(msg, df)
        render_latest_ai_debug()
        pending = None

    user_input = st.chat_input("Ask a question about your dataset...")
    if user_input:
        # Render immediately in this run so the user sees output without relying on rerun.
        with st.spinner("Analyzing..."):
            new_messages = process_user_question(api_key, df, analysis, user_input)
        for msg in new_messages:
            render_chat_message(msg, df)
        render_latest_ai_debug()


# ---------------------------------------------------------------------------
# MAIN APP ENTRY
# ---------------------------------------------------------------------------
def main() -> None:
    st.title("AI Data Analyst Assistant")
    st.markdown(
        '<p class="app-subtitle">Upload CSV or Excel • Auto profile • Chat with Gemini • Plotly charts</p>',
        unsafe_allow_html=True,
    )

    api_key = render_sidebar()

    if st.session_state.df is None:
        st.info(
            "👈 **Get started:** Add your Gemini API key in the sidebar, then upload a CSV or Excel file."
        )
        st.markdown(
            """
            ### What this app does
            1. **Upload** your business data (sales, HR, marketing, etc.)
            2. **Automatic profiling** — rows, types, missing values, domain detection
            3. **Suggested questions** tailored to your columns
            4. **Chat** in natural language — powered by Google Gemini
            5. **Charts** — when you ask for trends or comparisons, Plotly visuals appear
            6. **Executive summary** — one-click report for stakeholders
            """
        )
        return

    df: pd.DataFrame = st.session_state.df
    analysis: dict[str, Any] = st.session_state.analysis

    render_overview(analysis)
    st.divider()
    render_data_preview(df)
    st.divider()

    questions = generate_suggested_questions(analysis)
    render_suggested_questions(questions)
    st.divider()

    if api_key:
        render_executive_summary(api_key, df, analysis)
        st.divider()
        render_chat(api_key, df, analysis)
    else:
        st.warning("Add your Gemini API key in the sidebar to use chat and executive summary.")


if __name__ == "__main__":
    main()
