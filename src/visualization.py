import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd
import os

# Better plot style
sns.set_theme(style="whitegrid")

# Create charts folder
os.makedirs("charts", exist_ok=True)


# -----------------------------------
# SAVE CHART HELPER
# -----------------------------------
def save_chart(path):

    plt.tight_layout()

    plt.savefig(
        path,
        bbox_inches="tight",
        dpi=120
    )

    plt.close()


# -----------------------------------
# HISTOGRAMS
# -----------------------------------
def generate_histograms(df):

    numeric_cols = df.select_dtypes(include="number").columns

    chart_paths = []

    for col in numeric_cols[:4]:

        plt.figure(figsize=(5, 3))

        sns.histplot(
            df[col],
            kde=True,
            color="skyblue"
        )

        plt.title(f"{col} Distribution")

        path = f"charts/{col}_hist.png"

        save_chart(path)

        chart_paths.append(path)

    return chart_paths


# -----------------------------------
# BOXPLOTS
# -----------------------------------
def generate_boxplots(df):

    numeric_cols = df.select_dtypes(include="number").columns

    chart_paths = []

    for col in numeric_cols[:4]:

        plt.figure(figsize=(5, 2.5))

        sns.boxplot(x=df[col])

        plt.title(f"{col} Boxplot")

        path = f"charts/{col}_boxplot.png"

        save_chart(path)

        chart_paths.append(path)

    return chart_paths


# -----------------------------------
# COUNTPLOTS
# -----------------------------------
def generate_countplots(df):

    categorical_cols = df.select_dtypes(include="object").columns

    chart_paths = []

    for col in categorical_cols[:3]:

        plt.figure(figsize=(5, 3))

        sns.countplot(
            y=df[col],
            order=df[col].value_counts().index
        )

        plt.title(f"{col} Countplot")

        path = f"charts/{col}_countplot.png"

        save_chart(path)

        chart_paths.append(path)

    return chart_paths


# -----------------------------------
# SCATTERPLOTS
# -----------------------------------
def generate_scatterplots(df):

    numeric_cols = df.select_dtypes(include="number").columns

    chart_paths = []

    if len(numeric_cols) >= 2:

        for i in range(min(2, len(numeric_cols)-1)):

            x_col = numeric_cols[i]

            y_col = numeric_cols[i+1]

            plt.figure(figsize=(5, 3))

            sns.scatterplot(
                x=df[x_col],
                y=df[y_col]
            )

            plt.title(f"{x_col} vs {y_col}")

            path = f"charts/{x_col}_{y_col}_scatter.png"

            save_chart(path)

            chart_paths.append(path)

    return chart_paths


# -----------------------------------
# CORRELATION HEATMAP
# -----------------------------------
def generate_heatmap(df):

    numeric_df = df.select_dtypes(include="number")

    plt.figure(figsize=(6, 4))

    sns.heatmap(
        numeric_df.corr(),
        annot=True,
        cmap="coolwarm",
        fmt=".2f"
    )

    plt.title("Correlation Heatmap")

    path = "charts/heatmap.png"

    save_chart(path)

    return path


# -----------------------------------
# MISSING VALUES HEATMAP
# -----------------------------------
def generate_missing_values_plot(df):

    plt.figure(figsize=(6, 3))

    sns.heatmap(
        df.isnull(),
        cbar=False,
        yticklabels=False,
        cmap="viridis"
    )

    plt.title("Missing Values Heatmap")

    path = "charts/missing_values.png"

    save_chart(path)

    return path


# -----------------------------------
# PAIRPLOT
# -----------------------------------
def generate_pairplot(df):

    numeric_cols = df.select_dtypes(include="number").columns[:4]

    if len(numeric_cols) < 2:

        return None

    pairplot = sns.pairplot(
        df[numeric_cols],
        height=1.8
    )

    path = "charts/pairplot.png"

    pairplot.savefig(path)

    plt.close()

    return path


# -----------------------------------
# DATE COLUMN DETECTION
# -----------------------------------
def detect_date_column(df):

    for col in df.columns:

        # Lowercase column name
        col_lower = col.lower()

        # Only likely date columns
        if (
            "date" in col_lower
            or "time" in col_lower
            or "timestamp" in col_lower
        ):

            try:

                converted = pd.to_datetime(
                    df[col],
                    errors="raise"
                )

                # Ensure enough unique dates
                if converted.nunique() > 5:

                    return col

            except:

                continue

    return None


# -----------------------------------
# TIME SERIES VISUALIZATION
# -----------------------------------
def generate_time_series(df):

    date_col = detect_date_column(df)

    if not date_col:

        return []

    # Create copy
    df = df.copy()

    # Convert date column
    df[date_col] = pd.to_datetime(df[date_col])

    # Sort by date
    df = df.sort_values(date_col)

    numeric_cols = df.select_dtypes(include="number").columns

    chart_paths = []

    for col in numeric_cols[:3]:

        plt.figure(figsize=(6, 3))

        sns.lineplot(
            x=df[date_col],
            y=df[col],
            marker="o"
        )

        plt.title(f"{col} Trend Over Time")

        plt.xlabel(date_col)

        plt.ylabel(col)

        plt.xticks(rotation=45)

        path = f"charts/{col}_timeseries.png"

        save_chart(path)

        chart_paths.append(path)

    return chart_paths