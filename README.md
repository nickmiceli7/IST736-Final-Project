# Ask Your Data

**Final project for IST736 (Large Language Models in Information Contexts), Fall 2026, Syracuse University**

Ask questions about a dataset in plain English and get back an interactive Plotly chart, followed by a short explanation of what was plotted and why.

**Live app: https://ist688-final-project-yb93vgzv2fr5ptxkhoqjbf.streamlit.app/**

> If the app has been idle, it may take a minute to wake up.


---

## Using the app

1. Open the live app link above.
2. Choose one of the five included datasets or upload your own CSV. 
3. Type a question, for example *"How has the average price changed over time?"*
4. Read the chart and the explanation beneath it. If your question is ambiguous, the app asks a clarifying question first. Answer it and the chart follows.

Tips: name the columns you care about if you can, and ask one thing at a time.

---

## How it works

Each user turn follows this flow:

1. **Profile, not data.** Claude sees a profile of the dataset (schema, summary statistics and sample rows), never the full data.
2. **Clarify or plot.** Claude either asks a clarifying question (plain text, no tool call) or calls the `run_plot_code` tool with Python code.
3. **Run on the full data.** The code runs in a subprocess against the full dataframe. The resulting figure, or the traceback if it fails, goes back to Claude. On errors, Claude retries up to a fixed cap.
4. **Explain.** After the chart renders, Claude explains the chart type it chose, which columns it used and why.

**Model:** <Claude-Sonnet-5-5, Claude-Opus-5-5, or Claude-Haiku-5-5, > via the Anthropic API (tool use).
**Stack:** Python, Streamlit, Plotly, pandas.

**A note on safety:** the app executes LLM-generated code. It runs in a separate subprocess rather than in the app process. Treat it as a course project, not a hardened service, and do not upload sensitive data.

---

## Data

Five datasets are included in the repository in [`<Testing/Data/>`](<Testing/Data/>) describing US census election data, normalized into tidy csv files.

---

## Evaluation

The app was evaluated with a fixed set of **15 questions** in [`<Testing/eval_questions.csv>`](<Testing/eval_questions.csv>), covering different chart types, ambiguous questions, multi-column questions, run against the datasets above.

---

## Repository structure

```
.
├── app.py                  # Streamlit app and Claude tool-use loop
├── requirements.txt
├── README.md
├── .streamlit/
│   └── secrets.toml        # local API key (keep out of git)
└── Testing/
    ├── Data/               # the 5 datasets
    │   ├── t1_tidy.csv
    │   ├── t3_tidy.csv
    │   ├── <t4a_tidy.csv
    │   ├── t5_tidy.csv
    │   └── t10_tidy.csv
    └── eval_questions.csv  # evaluation questions
```

---

## Limitations

- Only a profile of the data is shown to the model, so questions that depend on specific rows or rare values may be answered imperfectly.
- Very large files or very wide tables may be slow or produce cluttered charts.
- The model can choose a poor chart type or misread an ambiguous column. Check the explanation against the chart.
- Retries are capped, so some questions end with an error message instead of a chart.

---

## AI disclosure

**How AI was used used:**
- *In the product:* Claude is the core of the app. It decides whether to ask a clarifying question, writes the plotting code and explains the result.
- *In development:* I used a Claude project to keep track of my ideas, brainstorm how to expand the app, and then eventually had it generate the code necessary to bring the app to life. Before committing any code, I went through line by line to ensure it was solid. This allowed me to focus my energy on developing a good idea into a concrete final deliverable. 

---

## Author

<Dominick Miceli> - Syracuse University, School of Information Studies
Course: IST736, Fall 2026 (Instructor: Bei Yu)