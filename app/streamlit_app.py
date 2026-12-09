"""Demo UI: ask a database a question in plain English.

    API_URL=http://localhost:8000 streamlit run app/streamlit_app.py
"""
import os
import uuid

import pandas as pd
import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000").rstrip("/")
API_KEY = os.getenv("NL2SQL_API_KEY")
EXAMPLES = {
    "retail": [
        "How many customers live in Boston?",
        "What is the average price of products in each category?",
        "Which 5 customers placed the most orders?",
        "List the names of products that were never ordered.",
    ]
}

st.set_page_config(page_title="Ask your database", page_icon="🗄️", layout="wide")


def call(method: str, path: str, **kwargs):
    headers = {"X-API-Key": API_KEY} if API_KEY else {}
    response = requests.request(method, f"{API_URL}{path}", headers=headers, timeout=120, **kwargs)
    if response.status_code >= 400:
        detail = response.json().get("detail", response.text) if response.content else response.reason
        raise RuntimeError(detail)
    return response.json()


st.title("Ask your database")
st.write("Type a question in plain English. The model picks the relevant tables, "
         "writes a read-only SQL query and runs it.")

try:
    databases = call("GET", "/databases")
except (requests.ConnectionError, requests.Timeout):
    st.error(f"Can't reach the API at {API_URL}. Start it with `make api`, or set API_URL to where it runs.")
    st.stop()
except RuntimeError as e:
    st.error(f"The API refused the request: {e}")
    st.stop()

if not databases:
    st.warning("No databases are connected. Set NL2SQL_DATABASES when you start the API, "
               'for example {"retail": "sqlite:///data/retail.sqlite"}.')
    st.stop()

with st.sidebar:
    name = st.selectbox("Database", [d["name"] for d in databases],
                        format_func=lambda n: f"{n} ({next(d['tables'] for d in databases if d['name'] == n)} tables)")
    mode = st.radio("Answer with", ["Fine-tuned model", "Agent"],
                    help="Fine-tuned model: T5 writes one query. Agent: a Bedrock LLM uses the model "
                         "as a tool, runs queries, fixes errors and answers in words. It remembers the conversation.")
    run_query = st.toggle("Run the query", value=True, disabled=mode == "Agent",
                          help="Turn off to see the SQL without running it.")
    if mode == "Agent" and st.button("Start a new conversation"):
        st.session_state["session_id"] = uuid.uuid4().hex
    with st.expander("Tables and columns"):
        for table in call("GET", f"/databases/{name}/schema")["tables"]:
            st.markdown(f"**{table['name']}**")
            st.caption(", ".join(c["name"] for c in table["columns"]))

if name in EXAMPLES:
    st.caption("Try one of these:")
    cols = st.columns(len(EXAMPLES[name]))
    for col, example in zip(cols, EXAMPLES[name]):
        if col.button(example, use_container_width=True):
            st.session_state["question"] = example

question = st.text_area("Question", key="question", height=80,
                        placeholder="Which product category brought in the most revenue?")

st.session_state.setdefault("session_id", uuid.uuid4().hex)

asked = st.button("Ask", type="primary", disabled=not (question or "").strip())

if asked and mode == "Agent":
    with st.spinner("The agent is working"):
        try:
            result = call("POST", "/agent", json={"question": question, "database": name,
                                                   "session_id": st.session_state["session_id"]})
        except RuntimeError as e:
            st.error(str(e))
            st.stop()
    st.markdown(result["answer"])
    attempts = result.get("attempts", [])
    with st.expander(f"Queries the agent ran ({len(attempts)})"):
        for i, a in enumerate(attempts, 1):
            st.code(a["sql"], language="sql")
            st.caption(f"Attempt {i}: " + (f"{a['row_count']} rows" if a["ok"] else a["error"]))
    st.stop()

if asked:
    with st.spinner("Writing SQL"):
        try:
            result = call("POST", "/query", json={"database": name, "question": question, "execute": run_query})
        except RuntimeError as e:
            st.error(str(e))
            st.stop()

    left, right = st.columns([3, 2])
    with left:
        st.subheader("SQL")
        st.code(result["sql"], language="sql")
    with right:
        st.subheader("Tables used")
        st.write(", ".join(result["tables"]) or "None")
        timings = result.get("timings_ms", {})
        st.caption(" | ".join(f"{k}: {v:.0f} ms" for k, v in timings.items()))

    if result["error"]:
        st.error(f"{result['error']} Try rephrasing the question or naming the table you mean.")
    elif not run_query:
        st.info("The query wasn't run. Turn on Run the query to see results.")
    elif result["rows"]:
        st.dataframe(pd.DataFrame(result["rows"], columns=result["columns"]), use_container_width=True)
        if result["truncated"]:
            st.info(f"Showing the first {len(result['rows'])} rows.")
    else:
        st.info("The query ran and returned no rows.")
