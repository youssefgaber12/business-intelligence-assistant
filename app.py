import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import faiss
from sentence_transformers import SentenceTransformer
from docx import Document
from groq import Groq
from pandas.api.types import is_datetime64_any_dtype

st.set_page_config(
    page_title="Business Intelligence Assistant",
    page_icon="📊",
    layout="wide"
)


st.sidebar.header("Settings")

groq_api_key = st.sidebar.text_input(
    "🔑 Enter your Groq API Key",
    type="password",
    placeholder="gsk_..."
)

client = None
if groq_api_key:
    try:
        client = Groq(api_key=groq_api_key)
        st.sidebar.success("Groq Connected")
    except Exception as e:
        st.sidebar.error(f"Groq Error: {e}")
else:
    st.sidebar.info("Enter your API key to use AI features.")


# ----------------------------
# Cached helpers (fixes: model/embeddings were rebuilt on every rerun)
# ----------------------------
@st.cache_resource(show_spinner=False)
def load_embedding_model():
    return SentenceTransformer("all-MiniLM-L6-v2")


@st.cache_data(show_spinner=False)
def build_documents(df: pd.DataFrame):
    return [
        " | ".join(f"{col}: {row[col]}" for col in df.columns)
        for _, row in df.iterrows()
    ]


@st.cache_resource(show_spinner=False)
def build_faiss_index(_embeddings: np.ndarray):
    dimension = _embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(np.array(_embeddings).astype("float32"))
    return index


# ----------------------------
# File upload
# ----------------------------
uploaded_file = st.file_uploader("Upload CSV or Excel File", type=["csv", "xlsx"])

df = None

if uploaded_file is not None:
    try:
        if uploaded_file.name.endswith(".csv"):
            df = pd.read_csv(uploaded_file)
        else:
            df = pd.read_excel(uploaded_file)

        st.success("Dataset uploaded successfully!")

        # Build the vector database (cached so it only runs once per file)
        model = load_embedding_model()
        documents = build_documents(df)
        embeddings = model.encode(documents)
        index = build_faiss_index(np.array(embeddings))

    except Exception as e:
        st.error(f"Error loading dataset: {e}")
        st.stop()
else:
    st.info("Please upload a dataset to continue.")
    st.stop()

# ----------------------------
# Navigation
# ----------------------------
page = st.sidebar.radio(
    "Navigation",
    [
        "Dataset",
        "EDA",
        "Dashboard",
        "KPIs",
        "Business Insights",
        "Forecast",
        "Chat",
        "Report",
    ],
)

# ----------------------------
# Dataset Page
# ----------------------------
if page == "Dataset":
    st.header("Dataset Preview")
    st.dataframe(df)
    st.write("Rows:", df.shape[0])
    st.write("Columns:", df.shape[1])
    st.write(df.dtypes)
    st.write(df.describe())

# ----------------------------
# EDA
# ----------------------------
elif page == "EDA":
    st.header("Exploratory Data Analysis")

    st.subheader("Missing Values")
    st.write(df.isnull().sum())

    numeric = df.select_dtypes(include="number")

    if len(numeric.columns) > 1:
        fig = px.imshow(
            numeric.corr(),
            text_auto=True,
            color_continuous_scale="Blues",
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Need at least two numeric columns to show a correlation heatmap.")

# ----------------------------
# Dashboard
# ----------------------------
elif page == "Dashboard":
    st.header("📊 Dashboard")

    numeric_columns = df.select_dtypes(include="number").columns.tolist()
    categorical_columns = df.select_dtypes(exclude="number").columns.tolist()

    chart_type = st.selectbox(
        "Chart Type",
        ["Histogram", "Box Plot", "Bar Chart", "Pie Chart"]
    )

    if chart_type in ["Histogram", "Box Plot"]:

        if len(numeric_columns) == 0:
            st.warning("No numeric columns available.")
        else:
            column = st.selectbox("Select Numeric Column", numeric_columns)

            if chart_type == "Histogram":
                fig = px.histogram(df, x=column, title=f"{column} Distribution")
            else:
                fig = px.box(df, y=column, title=f"{column} Box Plot")

            st.plotly_chart(fig, use_container_width=True)

    else:

        if len(categorical_columns) == 0:
            st.warning("No categorical columns available.")
        else:
            column = st.selectbox("Select Category", categorical_columns)

            counts = (
                df[column]
                .astype(str)
                .value_counts()
                .reset_index()
            )

            counts.columns = [column, "Count"]

            if chart_type == "Bar Chart":
                fig = px.bar(
                    counts,
                    x=column,
                    y="Count",
                    color="Count",
                    title=f"{column} Counts"
                )
            else:
                fig = px.pie(
                    counts,
                    names=column,
                    values="Count",
                    title=f"{column} Distribution"
                )

            st.plotly_chart(fig, use_container_width=True)
# ----------------------------
# KPIs  (fix: previously only worked if a column literally named "Sales" existed)
# ----------------------------
elif page == "KPIs":

    st.header("📈 KPIs")

    numeric_columns = df.select_dtypes(include="number").columns.tolist()
    categorical_columns = df.select_dtypes(exclude="number").columns.tolist()

    if numeric_columns:

        selected = st.selectbox(
            "Numeric KPI Column",
            numeric_columns
        )

        c1, c2, c3 = st.columns(3)

        c1.metric("Total", f"{df[selected].sum():,.2f}")
        c2.metric("Average", f"{df[selected].mean():,.2f}")
        c3.metric("Maximum", f"{df[selected].max():,.2f}")

    if categorical_columns:

        st.subheader("Categorical KPIs")

        selected = st.selectbox(
            "Category Column",
            categorical_columns
        )

        mode = df[selected].mode()[0]

        st.metric("Most Common", mode)
        st.metric("Unique Values", df[selected].nunique())

        st.dataframe(
            df[selected]
            .value_counts()
            .reset_index()
            .rename(columns={
                "index": selected,
                selected: "Count"
            })
        )
# ----------------------------
# AI CHAT (RAG)
# ----------------------------
elif page == "Chat":
    st.header("💬 Chat with Data (RAG)")

    question = st.text_input("Ask a question about your dataset")

    if question:
        if client is None:
            st.error("Please enter your Groq API Key in the sidebar.")
            st.stop()

        with st.spinner("Searching the dataset..."):
            question_embedding = model.encode([question])

            distances, indices = index.search(
                np.array(question_embedding).astype("float32"), k=5
            )

            retrieved_context = "\n\n".join(documents[i] for i in indices[0])

            prompt = f"""
You are an expert Business Intelligence Assistant.

Use ONLY the retrieved dataset information below to answer the user's question.

Retrieved Dataset Information:
{retrieved_context}

User Question:
{question}

Instructions:
- Answer professionally.
- If the answer is not contained in the retrieved data, clearly say that.
- Do not make up information.
- Use bullet points when appropriate.
"""
            try:
                response = client.chat.completions.create(
                    model="llama-3.3-70b-versatile",
                    messages=[{"role": "user", "content": prompt}],
                )
                answer = response.choices[0].message.content
            except Exception as e:
                st.error(f"Groq API error: {e}")
                st.stop()

        st.success("Answer Generated")
        st.write(answer)

        with st.expander("Retrieved Context"):
            st.write(retrieved_context)

# ----------------------------
# FORECAST
# ----------------------------
# ----------------------------
# Forecast
# ----------------------------
elif page == "Forecast":

    from prophet import Prophet
    from pandas.api.types import (
        is_datetime64_any_dtype,
        is_numeric_dtype,
    )

    st.header("📈 Sales Forecast")

    # ---------- Detect date columns ----------
    date_columns = []

    for col in df.columns:

        if "date" in col.lower() or "time" in col.lower():
            date_columns.append(col)
            continue

        try:
            converted = pd.to_datetime(df[col], errors="coerce")

            if converted.notna().sum() > len(df) * 0.7:
                date_columns.append(col)

        except:
            pass

    date_columns = list(dict.fromkeys(date_columns))

    if len(date_columns) == 0:
        st.error("No date column detected.")
        st.stop()

    # ---------- Detect numeric columns ----------
    numeric_columns = []

    for col in df.columns:

        if col in date_columns:
            continue

        if is_datetime64_any_dtype(df[col]):
            continue

        if is_numeric_dtype(df[col]):
            numeric_columns.append(col)
            continue

        converted = pd.to_numeric(df[col], errors="coerce")

        if converted.notna().sum() > len(df) * 0.8:
            numeric_columns.append(col)

    if len(numeric_columns) == 0:
        st.error("No numeric columns detected.")
        st.write("Column Types:")
        st.write(df.dtypes)
        st.stop()

    # ---------- User Selection ----------

    date_column = st.selectbox(
        "Date Column",
        date_columns
    )

    value_column = st.selectbox(
        "Value Column",
        numeric_columns
    )

    periods = st.slider(
        "Forecast Days",
        min_value=7,
        max_value=180,
        value=30
    )

    # ---------- Prepare Data ----------

    forecast_df = df[[date_column, value_column]].copy()

    forecast_df.columns = ["ds", "y"]

    forecast_df["ds"] = pd.to_datetime(
        forecast_df["ds"],
        errors="coerce"
    )

    forecast_df["y"] = pd.to_numeric(
        forecast_df["y"],
        errors="coerce"
    )

    forecast_df = forecast_df.dropna()

    if len(forecast_df) < 10:
        st.warning("Not enough data for forecasting.")
        st.stop()

    # Combine duplicate dates

    forecast_df = (
        forecast_df
        .groupby("ds", as_index=False)
        .agg({"y": "sum"})
        .sort_values("ds")
    )

    # ---------- Train Prophet ----------

    with st.spinner("Training Prophet Model..."):

        model = Prophet(
            yearly_seasonality=True,
            weekly_seasonality=True,
            daily_seasonality=False
        )

        model.fit(forecast_df)

        future = model.make_future_dataframe(
            periods=periods
        )

        forecast = model.predict(future)

    # ---------- Forecast Graph ----------

    st.subheader("Forecast")

    fig1 = model.plot(forecast)

    st.pyplot(fig1)

    # ---------- Components ----------

    st.subheader("Trend & Seasonality")

    fig2 = model.plot_components(forecast)

    st.pyplot(fig2)

    # ---------- Forecast Table ----------

    st.subheader("Forecast Values")

    st.dataframe(
        forecast[
            [
                "ds",
                "yhat",
                "yhat_lower",
                "yhat_upper"
            ]
        ].tail(periods)
    )

    st.success("Forecast completed successfully.")

# ----------------------------
# Report
# ----------------------------
elif page == "Report":
    st.header("📄 Report Generation")

    document = Document()
    document.add_heading("Business Intelligence Report", 0)

    document.add_heading("Dataset Overview", level=1)
    document.add_paragraph(f"Rows: {df.shape[0]}")
    document.add_paragraph(f"Columns: {df.shape[1]}")

    document.add_heading("Column Names", level=1)
    for column in df.columns:
        document.add_paragraph(column, style="List Bullet")

    document.add_heading("Summary Statistics", level=1)
    desc = df.describe(include="all").fillna("")
    table = document.add_table(rows=1, cols=len(desc.columns) + 1)
    table.style = "Light Grid Accent 1"
    hdr_cells = table.rows[0].cells
    hdr_cells[0].text = "Stat"
    for i, col in enumerate(desc.columns):
        hdr_cells[i + 1].text = str(col)
    for stat_name, row in desc.iterrows():
        cells = table.add_row().cells
        cells[0].text = str(stat_name)
        for i, val in enumerate(row):
            cells[i + 1].text = str(val)

    document.add_heading("Missing Values", level=1)
    missing = df.isnull().sum()
    for column, value in missing.items():
        document.add_paragraph(f"{column}: {value}")

    numeric_columns = df.select_dtypes(include="number").columns
    if len(numeric_columns) > 0:
        document.add_heading("KPIs", level=1)
        kpi_col = "Sales" if "Sales" in numeric_columns else numeric_columns[0]
        document.add_paragraph(f"Total {kpi_col}: {df[kpi_col].sum():,.2f}")
        document.add_paragraph(f"Average {kpi_col}: {df[kpi_col].mean():,.2f}")
        document.add_paragraph(f"Maximum {kpi_col}: {df[kpi_col].max():,.2f}")

    document.add_heading("Business Recommendation", level=1)
    document.add_paragraph(
        "Increase investment in the highest-performing products and monitor "
        "sales trends regularly to improve profitability."
    )

    report_name = "Business_Report.docx"
    document.save(report_name)

    with open(report_name, "rb") as file:
        st.download_button(
            label="Download Report",
            data=file,
            file_name=report_name,
            mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        )

    st.success("Report generated successfully!")

# ----------------------------
# Business Insights
# ----------------------------
elif page == "Business Insights":

    st.header("💡 Business Insights")

    numeric_columns = df.select_dtypes(include="number").columns.tolist()
    categorical_columns = df.select_dtypes(exclude="number").columns.tolist()

    if numeric_columns:

        selected = st.selectbox(
            "Numeric Column",
            numeric_columns
        )

        st.metric("Average", round(df[selected].mean(), 2))
        st.metric("Median", round(df[selected].median(), 2))
        st.metric("Maximum", round(df[selected].max(), 2))
        st.metric("Minimum", round(df[selected].min(), 2))

        if df[selected].mean() > df[selected].median():
            st.success(
                "The average is greater than the median, suggesting a few high-value records."
            )
        else:
            st.info(
                "The data appears fairly balanced."
            )

    if categorical_columns:

        st.subheader("Category Analysis")

        category = st.selectbox(
            "Categorical Column",
            categorical_columns
        )

        counts = (
            df[category]
            .astype(str)
            .value_counts()
            .reset_index(name="Count")
        )

        counts.columns = [category, "Count"]

        fig = px.bar(
            counts,
            x=category,
            y="Count",
            color="Count",
            title=f"{category} Distribution"
        )

        st.plotly_chart(fig, use_container_width=True)
