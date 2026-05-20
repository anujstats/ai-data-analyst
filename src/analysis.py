from scipy.stats import zscore


def dataset_summary(df):

    summary = {
        "shape": df.shape,
        "columns": list(df.columns),
        "missing_values": df.isnull().sum().to_dict(),
        "duplicates": int(df.duplicated().sum())
    }

    return summary


def correlation_analysis(df):

    numeric_df = df.select_dtypes(include="number")

    return numeric_df.corr()


def detect_outliers(df):

    numeric_cols = df.select_dtypes(include="number").columns

    outlier_report = {}

    for col in numeric_cols:

        try:

            z_scores = zscore(df[col].dropna())

            outliers = (abs(z_scores) > 3).sum()

            outlier_report[col] = int(outliers)

        except:

            outlier_report[col] = 0

    return outlier_report