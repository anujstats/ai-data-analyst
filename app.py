import streamlit as st

from langchain_core.messages import (
    HumanMessage,
    AIMessage
)

from src.loader import load_data

from src.analysis import (
    dataset_summary,
    correlation_analysis,
    detect_outliers
)

from src.visualization import (
    generate_histograms,
    generate_heatmap,
    generate_boxplots,
    generate_countplots,
    generate_scatterplots,
    generate_missing_values_plot,
    generate_pairplot,
    generate_time_series
)

from src.insights import (
    generate_ai_insights,
    ask_questions
)

# -----------------------------------
# PAGE CONFIG
# -----------------------------------
st.set_page_config(
    page_title="AI Data Analyst",
    layout="wide"
)

st.title("AI Data Analyst")

# -----------------------------------
# SESSION MEMORY
# -----------------------------------
if "chat_history" not in st.session_state:

    st.session_state.chat_history = []

# -----------------------------------
# FILE UPLOADER
# -----------------------------------
uploaded_file = st.file_uploader(
    "Upload CSV or Excel File",
    type=["csv", "xlsx"]
)

# -----------------------------------
# MAIN APPLICATION
# -----------------------------------
if uploaded_file:

    # Load dataset
    df = load_data(uploaded_file)

    # -----------------------------------
    # DATASET PREVIEW
    # -----------------------------------
    st.subheader("Dataset Preview")

    st.dataframe(df.head())

    # -----------------------------------
    # DATASET SUMMARY
    # -----------------------------------
    summary = dataset_summary(df)

    st.subheader("Dataset Summary")

    st.write(summary)

    # -----------------------------------
    # CORRELATION MATRIX
    # -----------------------------------
    st.subheader("Correlation Matrix")

    corr = correlation_analysis(df)

    st.dataframe(corr)

    # -----------------------------------
    # OUTLIER DETECTION
    # -----------------------------------
    st.subheader("Outlier Detection")

    outliers = detect_outliers(df)

    st.write(outliers)

    # -----------------------------------
    # HEATMAP
    # -----------------------------------
    st.subheader("Correlation Heatmap")

    heatmap_path = generate_heatmap(df)

    st.image(
        heatmap_path,
        width=650
    )

    # -----------------------------------
    # HISTOGRAMS
    # -----------------------------------
    st.subheader("Distribution Analysis")

    histograms = generate_histograms(df)

    cols = st.columns(2)

    for i, chart in enumerate(histograms):

        with cols[i % 2]:

            st.image(chart, width=450)

    # -----------------------------------
    # BOXPLOTS
    # -----------------------------------
    st.subheader("Boxplot Analysis")

    boxplots = generate_boxplots(df)

    cols = st.columns(2)

    for i, chart in enumerate(boxplots):

        with cols[i % 2]:

            st.image(chart, width=450)

    # -----------------------------------
    # CATEGORICAL ANALYSIS
    # -----------------------------------
    st.subheader("Categorical Analysis")

    countplots = generate_countplots(df)

    cols = st.columns(2)

    for i, chart in enumerate(countplots):

        with cols[i % 2]:

            st.image(chart, width=450)

    # -----------------------------------
    # FEATURE RELATIONSHIPS
    # -----------------------------------
    st.subheader("Feature Relationship Analysis")

    scatterplots = generate_scatterplots(df)

    cols = st.columns(2)

    for i, chart in enumerate(scatterplots):

        with cols[i % 2]:

            st.image(chart, width=450)

    # -----------------------------------
    # MISSING VALUES
    # -----------------------------------
    st.subheader("Missing Values Analysis")

    missing_plot = generate_missing_values_plot(df)

    st.image(
        missing_plot,
        width=650
    )

    # -----------------------------------
    # PAIRPLOT
    # -----------------------------------
    st.subheader("Pairplot Analysis")

    pairplot = generate_pairplot(df)

    if pairplot:

        st.image(
            pairplot,
            width=750
        )

    # -----------------------------------
    # TIME SERIES ANALYSIS
    # -----------------------------------
    time_series = generate_time_series(df)

    if time_series:

        st.subheader("Time Series Analysis")

        cols = st.columns(2)

        for i, chart in enumerate(time_series):

            with cols[i % 2]:

                st.image(chart, width=500)

    # -----------------------------------
    # AI INSIGHTS
    # -----------------------------------
    st.subheader("AI Generated Insights")

    with st.spinner("Generating AI insights..."):

        insights = generate_ai_insights(df)

        st.markdown(insights)

    # -----------------------------------
    # CHAT SECTION
    # -----------------------------------
    st.subheader("Chat With Your Dataset")

    # Display previous messages
    for message in st.session_state.chat_history:

        if isinstance(message, HumanMessage):

            with st.chat_message("user"):

                st.markdown(message.content)

        elif isinstance(message, AIMessage):

            with st.chat_message("assistant"):

                st.markdown(message.content)

    # -----------------------------------
    # CHAT INPUT
    # -----------------------------------
    question = st.chat_input(
        "Ask anything about your dataset..."
    )

    # -----------------------------------
    # USER QUESTION
    # -----------------------------------
    if question:

        # Store user message
        st.session_state.chat_history.append(
            HumanMessage(content=question)
        )

        # Display user message
        with st.chat_message("user"):

            st.markdown(question)

        # Generate AI response
        with st.chat_message("assistant"):

            with st.spinner("Analyzing dataset..."):

                answer = ask_questions(
                    df,
                    question,
                    st.session_state.chat_history
                )

                st.markdown(answer)

        # Store AI response
        st.session_state.chat_history.append(
            AIMessage(content=answer)
        )