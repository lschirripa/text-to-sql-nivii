"""Streamlit UI for the Text-to-SQL application.

Provides a clean interface for:
- Entering natural language questions
- Viewing generated SQL (transparency)
- Viewing query results as a table
- Reading the natural language answer

The UI is fully dynamic: the active dataset name and example questions
are fetched from the API's /schema endpoint at page load.
"""

import streamlit as st
import requests
import pandas as pd
import os

API_URL = os.getenv("API_URL", "http://api:8000")

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Text-to-SQL Query",
    page_icon=":mag:",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Session state initialization
# ---------------------------------------------------------------------------

if "question" not in st.session_state:
    st.session_state.question = ""
if "last_result" not in st.session_state:
    st.session_state.last_result = None


# ---------------------------------------------------------------------------
# Fetch dataset metadata from the API (cached to avoid repeated calls)
# ---------------------------------------------------------------------------

@st.cache_data(ttl=60)
def _fetch_schema_info() -> dict | None:
    """Fetch dataset metadata (name, tables, example questions) from the API."""
    try:
        resp = requests.get(f"{API_URL}/schema", timeout=5)
        if resp.status_code == 200:
            return resp.json()
    except Exception:
        pass
    return None


schema_info = _fetch_schema_info()
dataset_name = schema_info.get("dataset", "unknown") if schema_info else "unknown"
example_questions = schema_info.get("example_questions", []) if schema_info else []
table_names = schema_info.get("tables", []) if schema_info else []

# ---------------------------------------------------------------------------
# Sidebar — example questions + system status
# ---------------------------------------------------------------------------

with st.sidebar:
    st.header("Example Questions")
    if example_questions:
        st.caption("Click any example to populate the input field.")
        for ex in example_questions:
            if st.button(ex, key=f"ex_{hash(ex)}", use_container_width=True):
                st.session_state.question = ex
    else:
        st.caption("No example questions available.")

    st.divider()

    # System status
    st.header("System Status")
    try:
        health = requests.get(f"{API_URL}/health", timeout=5).json()
        col1, col2 = st.columns(2)
        db_status = health.get("database", "unknown")
        ollama_status = health.get("ollama", "unknown")
        col1.metric("Database", db_status)
        col2.metric("Ollama", ollama_status)
        st.caption(f"Model: `{health.get('model', 'unknown')}`")
        st.caption(f"Dataset: `{dataset_name}`")
    except requests.exceptions.ConnectionError:
        st.warning(
            "API not reachable. If this is the first startup, "
            "the model may still be downloading (~4 GB). "
            "Check `docker compose logs api` for progress."
        )
    except Exception as e:
        st.error(f"Health check error: {e}")

# ---------------------------------------------------------------------------
# Main content
# ---------------------------------------------------------------------------

st.title("Natural Language SQL Query")

if table_names:
    tables_str = ", ".join(f"`{t}`" for t in table_names)
    st.caption(
        f"Connected to the **{dataset_name}** dataset ({tables_str}). "
        "Ask questions in plain English — the system generates SQL, "
        "executes it, and explains the results."
    )
else:
    st.caption(
        "Ask questions in plain English. "
        "The system generates SQL, executes it, and explains the results."
    )

# Query input form
placeholder = example_questions[0] if example_questions else "e.g., How many records are there?"
with st.form("query_form", clear_on_submit=False):
    question = st.text_input(
        "Your question:",
        value=st.session_state.question,
        placeholder=f"e.g., {placeholder}",
    )
    submitted = st.form_submit_button("Ask", type="primary", use_container_width=True)

# ---------------------------------------------------------------------------
# Query execution
# ---------------------------------------------------------------------------

if submitted and question:
    with st.spinner("Generating SQL and querying the database..."):
        try:
            response = requests.post(
                f"{API_URL}/query",
                json={"question": question},
                timeout=180,
            )

            if response.status_code == 503:
                st.error(
                    "The model service is not ready yet. "
                    "It may still be downloading. Please try again in a moment."
                )
            elif response.status_code != 200:
                detail = response.json().get("detail", response.text)
                st.error(f"API error ({response.status_code}): {detail}")
            else:
                data = response.json()
                st.session_state.last_result = data

        except requests.exceptions.ConnectionError:
            st.error(
                "Cannot connect to the API service. "
                "Please ensure all containers are running with `docker compose up`."
            )
        except requests.exceptions.Timeout:
            st.error(
                "The request timed out. The model might be processing a complex query. "
                "Please try again."
            )
        except Exception as e:
            st.error(f"Unexpected error: {e}")

# ---------------------------------------------------------------------------
# Display results
# ---------------------------------------------------------------------------

data = st.session_state.last_result

if data:
    if data.get("natural_language_answer"):
        st.markdown("### Answer")
        safe_answer = data["natural_language_answer"].replace("$", "\\$")
        st.success(safe_answer)

    # Generated SQL — always visible for transparency
    st.markdown("### Generated SQL")
    st.code(data["generated_sql"], language="sql")

    if data.get("retries_used", 0) > 0:
        st.info(f"The query was auto-corrected after {data['retries_used']} retry(ies).")

    # Error display
    if data.get("error"):
        st.error(data["error"])

    # Results table
    if data.get("results"):
        st.markdown(f"### Results ({data['row_count']} rows)")
        df = pd.DataFrame(data["results"])
        st.dataframe(df, use_container_width=True, hide_index=True)
    elif not data.get("error"):
        st.info("The query returned no results.")
