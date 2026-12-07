# IST736-Final-Project
Final project for IST736

"""Ask Your Data: plain-English questions -> Plotly charts, via Claude tool calls.

Flow per user turn:
  1. Claude sees a profile of the dataset (schema, stats, sample rows), NOT the full data.
  2. Claude either asks a clarifying question (plain text, no tool call) or calls
     `run_plot_code` with Python code.
  3. The code runs in a subprocess against the FULL dataframe. The figure (or the
     traceback) goes back to Claude, which retries on errors (capped).
  4. After the chart renders, Claude writes the explanation: chart type, columns, why.

Run:
    pip install -r requirements.txt
    export ANTHROPIC_API_KEY=...
    streamlit run app.py
"""