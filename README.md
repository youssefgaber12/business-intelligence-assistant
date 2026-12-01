# Business Intelligence Assistant

A Streamlit app that turns an uploaded CSV/Excel sales dataset into dashboards, KPIs, sales forecasts and AI-generated insights.

## Features
- **Dataset / EDA** – preview data, summary statistics, missing values
- **Dashboard & KPIs** – interactive Plotly charts and key business metrics
- **Chat** – RAG chatbot over your data (FAISS + `all-MiniLM-L6-v2` embeddings + Groq LLM)
- **Forecast** – time-series sales forecasting with Prophet
- **Report** – export a Word (.docx) report
- **Business Insights** – AI-generated recommendations

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```
Enter your Groq API key in the sidebar to enable the AI features (get one at https://console.groq.com). The key is never stored in the code.
