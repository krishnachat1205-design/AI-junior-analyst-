# AI Data Analyst Assistant

A beginner-friendly **Streamlit** portfolio project that lets you upload CSV or Excel files, automatically profile the data, chat with **Google Gemini** in plain English, and generate **Plotly** charts on demand.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-1.32%2B-red)
![Gemini](https://img.shields.io/badge/Google-Gemini-4285F4)

---

## Features

| Feature | Description |
|--------|-------------|
| File upload | CSV, `.xlsx`, `.xls` via sidebar |
| Auto analysis | Rows, columns, missing values, duplicates, dtypes, domain guess |
| Suggested questions | One-click prompts tailored to your columns |
| AI chat | Natural language Q&A powered by Gemini |
| Charts | Plotly visuals when you ask for trends or comparisons |
| Executive summary | One-click leadership-ready report |
| Dark theme | Clean professional UI |

---

## Project structure

```
project 3 (ai junior analyst)/
├── app.py              # Entire application (UI + logic + comments for learning)
├── requirements.txt    # Python dependencies with versions
└── README.md           # This file — setup and documentation
```

Everything lives in **`app.py`** on purpose: as a beginner you can read one file top-to-bottom without jumping between modules. Later you can split into `utils/` folders when the app grows.

### How `app.py` is organized (top to bottom)

| Section | Purpose |
|---------|---------|
| Imports & config | Libraries, page setup, dark CSS |
| Session state | Remember dataframe, chat, summary between clicks |
| `load_uploaded_file()` | Read CSV / Excel into pandas |
| `analyze_dataset()` | Profile stats + `detect_domain()` |
| `generate_suggested_questions()` | Rule-based prompt ideas |
| Gemini helpers | API setup, context builder, `ask_gemini()` |
| Chart helpers | Parse `chart` JSON from Gemini → Plotly |
| UI functions | Sidebar, overview, preview, chat, executive summary |
| `main()` | Wires everything together |

---

## Application flow

Understanding this flow helps you debug and extend the app.

```mermaid
flowchart TD
    A[User opens app] --> B[Sidebar: API key + upload file]
    B --> C{File uploaded?}
    C -->|No| D[Welcome screen]
    C -->|Yes| E[pandas loads DataFrame]
    E --> F[analyze_dataset]
    F --> G[Show metrics + preview]
    G --> H[Suggested question buttons]
    H --> I{User action}
    I -->|Generate summary| J[Gemini: executive summary]
    I -->|Chat or suggested Q| K[Build text context from data]
    K --> L[Gemini answers]
    L --> M{Chart JSON in reply?}
    M -->|Yes| N[Plotly chart in UI]
    M -->|No| O[Text only]
    J --> P[Display in page]
    N --> P
    O --> P
```

### Step-by-step (what happens when you use the app)

1. **Streamlit reruns** the whole `app.py` script on every click or keystroke.
2. **`st.session_state`** keeps your dataframe and chat history so they are not lost between reruns.
3. You enter a **Gemini API key** and **upload** a file.
4. **`load_uploaded_file()`** reads the file into a **pandas DataFrame**.
5. **`analyze_dataset()`** computes row count, missing values, duplicates, dtypes, and guesses a **domain** (e.g. Sales, HR) from column names.
6. The **overview** and **preview** sections render immediately — no API call required.
7. **Suggested questions** are generated from domain + column types (free, no API).
8. **Executive summary**: button sends a structured prompt + data context to Gemini; result is cached in session state.
9. **Chat**: your question + a **text summary** of the data (schema, stats, sample rows) goes to Gemini — not the full million-row file (token limits).
10. If Gemini includes a ` ```chart { ... } ``` ` block, the app **parses JSON** and builds a **Plotly** figure locally (reliable charts from your real data).

---

## Quick start

### 1. Prerequisites

- Python **3.10+** installed  
- A free **Google Gemini API key**: [Google AI Studio](https://aistudio.google.com/apikey)

### 2. Create a virtual environment (recommended)

```bash
cd "project 3 (ai junior analyst)"
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Set your API key (choose one method)

**Option A — Sidebar (easiest for learning)**  
Paste the key in the app when you run it.

**Option B — `.env` file (good for local dev)**

Create a file named `.env` in the project folder:

```
GEMINI_API_KEY=your_key_here
```

**Option C — Streamlit secrets (good for deployment)**

Create `.streamlit/secrets.toml`:

```toml
GEMINI_API_KEY = "your_key_here"
```

Never commit API keys to GitHub. Add `.env` and `secrets.toml` to `.gitignore`.

### 5. Run the app

```bash
streamlit run app.py
```

Your browser opens at `http://localhost:8501`.

---

## Example questions to try

- Which products are most profitable?
- Which region performs best?
- Show monthly sales trend.
- Give me 10 business insights.
- Generate executive summary. *(use the dedicated button too)*

For charts, be explicit: *"Show a bar chart of revenue by region."*

---

## How charts work (learning note)

Gemini returns markdown plus an optional JSON block:

````markdown
```chart
{
  "chart_type": "bar",
  "x": "Region",
  "y": "Revenue",
  "title": "Revenue by Region",
  "aggregation": "sum"
}
```
````

`app.py` extracts that JSON and calls **Plotly Express** on your **actual DataFrame**, so the chart matches your file even if the model's wording is imperfect.

Supported types: `bar`, `line`, `scatter`, `pie`, `histogram`, `box`.

---

## Deploy to Streamlit Community Cloud (optional)

1. Push the project to GitHub (without secrets).
2. Go to [share.streamlit.io](https://share.streamlit.io).
3. Connect the repo and set **Main file**: `app.py`.
4. Add `GEMINI_API_KEY` in **Settings → Secrets**.

---

## Troubleshooting

| Problem | Fix |
|---------|-----|
| `Invalid API key` | Check key at AI Studio; no extra spaces |
| Excel won't load | Run `pip install openpyxl` |
| Chart not showing | Ask again with exact column names from the preview |
| `st.secrets` error locally | Use sidebar or `.env` instead |
| Model not found | Update dependencies, then check that your API key can list Gemini `generateContent` models in Google AI Studio |

---

## Tech stack

- **Streamlit** — web UI in pure Python  
- **pandas** — data loading and analysis  
- **Plotly** — interactive charts  
- **google-genai** — official Gemini API SDK  

---

## Portfolio tips

- Add a screenshot of the dark UI to your README on GitHub.  
- Record a 30-second demo GIF uploading a public dataset (e.g. Kaggle sales sample).  
- Mention data privacy: analysis runs in your session; only summaries/samples are sent to Gemini.  

---

## License

MIT — free to use for learning and portfolio projects.
