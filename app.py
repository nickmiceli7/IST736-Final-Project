import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import anthropic
import pandas as pd
import plotly.io as pio
import streamlit as st

MODELS = ["claude-sonnet-5-5", "claude-opus-5-5", "claude-haiku-5-5"]
MAX_STEPS = 8        # max model calls per user question
MAX_FAILURES = 3     # max failed code executions per user question
EXEC_TIMEOUT = 30    # seconds allowed for generated code
N_SAMPLE_ROWS = 8    # rows of sample data shown to the model

# ---------------------------------------------------------------------------
# Prompt and tool definition
# ---------------------------------------------------------------------------

SYSTEM_TEMPLATE = """You are a data visualization assistant inside a Streamlit app. \
The user uploads a dataset and asks questions in plain English. You answer by building charts.

You only see a profile of the dataset (below), not every row. Any code you write runs \
on the FULL dataset in a sandbox, in a variable called `df`.

HOW TO RESPOND
1. First decide whether the question is ambiguous. It is if two or more reasonable \
readings would produce a visibly different chart or different numbers. Common causes: \
a term that could match more than one column or table, an unspecified measure (count vs. \
percent vs. average), an unspecified time range, grouping, or population, or a ranking \
("top", "best", "most") with no measure or cutoff.
2. If it is ambiguous, ask ONE short question in plain text and do NOT call the tool. \
Name 2-3 concrete options using the actual column names or values from the profile. \
Test: if guessing wrong would mean the user has to redo the chart, ask.
3. Do not ask about cosmetic choices (colors, chart style, sort order) or about anything \
the profile or earlier messages already answer. Pick sensibly and move on.
4. Once the user answers your question, build the chart. Do not ask a second round unless \
their answer opens a new ambiguity.
5. If the question has only one plausible reading, call `run_plot_code` right away. \
State any minor assumption in your explanation.
6. If the tool returns an error, fix the code and call it again.
7.After the tool reports success, write the explanation for the user. Cover: what chart \
type you chose and why, which columns you used and why, any filtering, aggregation, or \
cleaning you applied (and any assumptions), what the chart shows (the key takeaway, using \
real numbers), and any caveats. Be concise and do not repeat the code.

CODE RULES
- `df` (pandas), `pd`, `np`, `px` (plotly.express) and `go` (plotly.graph_objects) are preloaded.
- Assign the final Plotly figure to a variable named `fig`. Do not call fig.show().
- Give the chart a clear title and labeled axes.
- You cannot see the rendered chart. Use print() to output the aggregated numbers you plot \
(top rows of the grouped table, key totals, etc.). The printed output is returned to you, so \
you can verify results and cite them accurately in your explanation.
- Columns may be strings that need conversion (e.g. pd.to_datetime, pd.to_numeric). Handle \
missing values deliberately and mention how.
- No file, network, or system access. Allowed imports: pandas, numpy, plotly, scipy, math, \
statistics, datetime, re, collections, itertools, functools.

DATASET PROFILE
{profile}
"""

TOOL = {
    "name": "run_plot_code",
    "description": (
        "Execute Python code against the full dataset (`df`) and render the resulting Plotly "
        "figure for the user. The code must assign a Plotly figure to `fig`. Anything printed "
        "is returned to you. On failure, the traceback is returned so you can fix the code."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "code": {
                "type": "string",
                "description": "Python code that builds a Plotly figure and assigns it to `fig`.",
            }
        },
        "required": ["code"],
    },
}

# ---------------------------------------------------------------------------
# Sandboxed execution (subprocess + timeout + restricted builtins)
#
# Best-effort isolation, not a hardened sandbox: it blocks open/eval/exec and
# non-allowlisted imports, strips secrets from the environment, and enforces a
# timeout, but pandas readers can still touch the filesystem. For anything
# public-facing, run this in a container or a hosted sandbox instead.
# ---------------------------------------------------------------------------

RUNNER = r'''
import sys, json, builtins, io, contextlib, traceback

df_path, code_path, out_path = sys.argv[1:4]

import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

ALLOWED = {"pandas", "numpy", "plotly", "scipy", "math", "statistics",
           "datetime", "re", "collections", "itertools", "functools"}
BLOCKED = {"open", "eval", "exec", "compile", "input", "breakpoint",
           "exit", "quit", "help", "memoryview"}

real_import = builtins.__import__

def safe_import(name, globals=None, locals=None, fromlist=(), level=0):
    if level == 0 and name.split(".")[0] not in ALLOWED:
        raise ImportError(f"Import of '{name}' is not allowed in the sandbox.")
    return real_import(name, globals, locals, fromlist, level)

safe_builtins = {k: v for k, v in vars(builtins).items() if k not in BLOCKED}
safe_builtins["__import__"] = safe_import

df = pd.read_pickle(df_path)
code = open(code_path).read()
ns = {"__builtins__": safe_builtins, "__name__": "sandbox",
      "df": df, "pd": pd, "np": np, "px": px, "go": go}

buf = io.StringIO()
result = {}
try:
    with contextlib.redirect_stdout(buf):
        exec(code, ns)
    fig = ns.get("fig")
    if fig is None or not hasattr(fig, "to_json"):
        raise ValueError("The code must assign a Plotly figure to a variable named `fig`.")
    result = {"fig": fig.to_json(), "stdout": buf.getvalue()[:3000]}
except BaseException:
    result = {"error": traceback.format_exc()[-1500:], "stdout": buf.getvalue()[:1000]}

with open(out_path, "w") as f:
    json.dump(result, f)
'''

def get_api_key():
    try:
        return st.secrets["ANTHROPIC_API_KEY"]
    except Exception:
        return os.environ.get("ANTHROPIC_API_KEY")

def execute_code(code: str, df: pd.DataFrame) -> dict:
    """Run model-generated code in a subprocess. Returns {"fig", "stdout"} or {"error"}."""
    with tempfile.TemporaryDirectory() as tmp_str:
        tmp = Path(tmp_str)
        df.to_pickle(tmp / "df.pkl")  # the subprocess gets a copy, so the original can't be mutated
        (tmp / "code.py").write_text(code)
        (tmp / "runner.py").write_text(RUNNER)
        env = {
            k: v for k, v in os.environ.items()
            if not any(s in k.upper() for s in ("KEY", "TOKEN", "SECRET"))
        }
        try:
            proc = subprocess.run(
                [sys.executable, "runner.py", "df.pkl", "code.py", "out.json"],
                cwd=tmp, capture_output=True, text=True, timeout=EXEC_TIMEOUT, env=env,
            )
        except subprocess.TimeoutExpired:
            return {"error": f"Code timed out after {EXEC_TIMEOUT}s. Aggregate or simplify before plotting."}
        out = tmp / "out.json"
        if not out.exists():
            return {"error": (proc.stderr or "The sandbox process crashed.")[-1500:]}
        return json.loads(out.read_text())


# ---------------------------------------------------------------------------
# Dataset profile
# ---------------------------------------------------------------------------

def profile_dataframe(df: pd.DataFrame, n_sample: int = N_SAMPLE_ROWS) -> str:
    lines = [f"Rows: {len(df):,} | Columns: {df.shape[1]}", "", "Columns:"]
    for col in df.columns:
        s = df[col]
        info = f"- {col!r}: dtype={s.dtype}, nulls={int(s.isna().sum())}, unique={s.nunique()}"
        if pd.api.types.is_bool_dtype(s):
            pass
        elif pd.api.types.is_numeric_dtype(s):
            info += f", min={s.min()}, max={s.max()}, mean={s.mean():.4g}"
        elif pd.api.types.is_datetime64_any_dtype(s):
            info += f", range={s.min()} to {s.max()}"
        else:
            top = s.value_counts().head(8)
            shown = ", ".join(f"{str(k)[:30]!r} ({v})" for k, v in top.items())
            label = "values" if s.nunique() <= 8 else "most common"
            info += f", {label}: {shown}"
        lines.append(info)
    lines += ["", f"First {min(n_sample, len(df))} rows (CSV):", df.head(n_sample).to_csv(index=False)]
    return "\n".join(lines)


def load_dataframe(f) -> pd.DataFrame:
    if f.name.lower().endswith(".csv"):
        try:
            return pd.read_csv(f)
        except UnicodeDecodeError:
            f.seek(0)
            return pd.read_csv(f, encoding="latin-1")
    return pd.read_excel(f)


# ---------------------------------------------------------------------------
# The agent loop
# ---------------------------------------------------------------------------

def run_turn(client, model, system, api_messages, df) -> list[dict]:
    """Run one user question to completion. Returns display items (text and figures).

    Mutates api_messages with the assistant and tool_result turns, so follow-up
    questions ("now split that by region") keep their context.
    """
    items: list[dict] = []
    failures = 0

    for _ in range(MAX_STEPS):
        resp = client.messages.create(
            model=model, max_tokens=4096, system=system, tools=[TOOL], messages=api_messages,
        )
        api_messages.append(
            {"role": "assistant", "content": [b.model_dump(exclude_none=True) for b in resp.content]}
        )
        for block in resp.content:
            if block.type == "text" and block.text.strip():
                items.append({"type": "text", "content": block.text})

        if resp.stop_reason != "tool_use":
            break  # explanation or clarifying question; turn is done

        tool_results = []
        for block in resp.content:
            if block.type != "tool_use":
                continue
            code = block.input.get("code", "")
            out = execute_code(code, df)
            if "error" in out:
                failures += 1
                msg = f"Error:\n{out['error']}"
                if out.get("stdout"):
                    msg += f"\n\nStdout before error:\n{out['stdout']}"
                tool_results.append(
                    {"type": "tool_result", "tool_use_id": block.id, "content": msg, "is_error": True}
                )
            else:
                items.append({"type": "figure", "fig": out["fig"], "code": code})
                msg = "Figure rendered successfully for the user."
                if out.get("stdout"):
                    msg += f"\n\nStdout:\n{out['stdout']}"
                tool_results.append({"type": "tool_result", "tool_use_id": block.id, "content": msg})
        api_messages.append({"role": "user", "content": tool_results})

        if failures >= MAX_FAILURES:
            items.append({
                "type": "text",
                "content": "I couldn't produce a working chart after several attempts. "
                           "Try rephrasing the question or naming the columns you want.",
            })
            break

    return items


# ---------------------------------------------------------------------------
# Streamlit UI
# ---------------------------------------------------------------------------

def render_items(items: list[dict], key_prefix: str) -> None:
    for i, item in enumerate(items):
        if item["type"] == "text":
            st.markdown(item["content"])
        else:
            # use_container_width works on all Streamlit versions (newer ones may warn)
            st.plotly_chart(pio.from_json(item["fig"]), use_container_width=True, key=f"{key_prefix}-{i}")
            with st.expander("Show code"):
                st.code(item["code"], language="python")


def reset_conversation() -> None:
    st.session_state.display = []
    st.session_state.api_messages = []


st.set_page_config(page_title="Ask Your Data", layout="wide")
st.title("Ask your data")

with st.sidebar:
    api_key = get_api_key() or st.text_input("Anthropic API key", type="password")
    model = st.selectbox("Model", MODELS)
    uploaded = st.file_uploader("Dataset", type=["csv", "xlsx"])
    if st.button("Clear conversation"):
        reset_conversation()
        st.rerun()

if "display" not in st.session_state:
    reset_conversation()

if uploaded is None:
    st.info("Upload a CSV or Excel file in the sidebar to get started.")
    st.stop()
if not api_key:
    st.warning("Enter your Anthropic API key in the sidebar (or set ANTHROPIC_API_KEY).")
    st.stop()

# New dataset -> load, profile, and start a fresh conversation
data_id = (uploaded.name, uploaded.size)
if st.session_state.get("data_id") != data_id:
    try:
        st.session_state.df = load_dataframe(uploaded)
    except Exception as e:  # noqa: BLE001
        st.error(f"Couldn't read that file: {e}")
        st.stop()
    st.session_state.profile = profile_dataframe(st.session_state.df)
    st.session_state.data_id = data_id
    reset_conversation()

df = st.session_state.df
with st.expander(f"Preview: {uploaded.name} ({len(df):,} rows x {df.shape[1]} columns)"):
    st.dataframe(df.head(50), use_container_width=True)

for idx, msg in enumerate(st.session_state.display):
    with st.chat_message(msg["role"]):
        render_items(msg["items"], f"m{idx}")

if prompt := st.chat_input("Ask a question about your data"):
    with st.chat_message("user"):
        st.markdown(prompt)
    st.session_state.display.append({"role": "user", "items": [{"type": "text", "content": prompt}]})

    api_messages = st.session_state.api_messages
    n_before = len(api_messages)
    api_messages.append({"role": "user", "content": prompt})

    client = anthropic.Anthropic(api_key=api_key)
    system = SYSTEM_TEMPLATE.replace("{profile}", st.session_state.profile)

    with st.chat_message("assistant"):
        with st.spinner("Writing and running code..."):
            try:
                items = run_turn(client, model, system, api_messages, df)
            except anthropic.APIError as e:
                del api_messages[n_before:]  # roll back so history stays valid
                items = [{"type": "text", "content": f"API error: {e}"}]

    st.session_state.display.append({"role": "assistant", "items": items})
    st.rerun()
