# Stock Behavior Monitoring App (MVP v1 Skeleton)

A beginner-friendly, Streamlit-based machine learning portfolio project.

This repository currently contains an **initial runnable skeleton** for:
- stock data ingestion (Alpha Vantage planned)
- data cleaning/validation
- basic feature engineering
- baseline modeling
- simple monitoring signals
- local feedback capture
- Streamlit dashboard layout

No detailed modeling is implemented yet; this is a structure-first setup.

## Quick Start

```bash
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

## Project Structure

```text
.
├── app/
│   └── streamlit_app.py
├── src/
│   ├── data.py
│   ├── features.py
│   ├── model.py
│   ├── predict.py
│   ├── monitoring.py
│   └── feedback.py
├── data/                 # local data artifacts (placeholder)
├── outputs/              # model/prediction outputs (placeholder)
├── logs/                 # logs and monitoring outputs (placeholder)
├── README.md
├── PROJECT_SPEC.md
├── TASKS.md
├── requirements.txt
└── .gitignore
```

## Notes

- Add your paid Alpha Vantage API key later (recommended via environment variable).
- Current app sections are placeholders so you can iterate feature-by-feature.
