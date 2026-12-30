import numpy as np
import pandas as pd


class FeatureEngineeringAgent:

    def __init__(
        self,
        correlation_threshold=0.90,
        skewness_threshold=1.0,
        high_cardinality_threshold=50
    ):

        self.correlation_threshold = correlation_threshold
        self.skewness_threshold = skewness_threshold
        self.high_cardinality_threshold = high_cardinality_threshold

    # Identify different column types
    def identify_columns(self, df):

        numerical = df.select_dtypes(
            include=np.number
        ).columns.tolist()

        categorical = df.select_dtypes(
            include=["object", "category", "bool"]
        ).columns.tolist()

        datetime = df.select_dtypes(
            include=["datetime"]
        ).columns.tolist()

        return {
            "numerical": numerical,
            "categorical": categorical,
            "datetime": datetime
        }

    # Detect columns containing mostly unique values
    def detect_identifier_columns(self, df):

        results = []

        for col in df.columns:

            unique_ratio = (
                df[col].nunique(dropna=True) /
                max(len(df), 1)
            )

            name = str(col).lower()

            name_suggests_id = (
                name == "id"
                or name.endswith("_id")
                or name.startswith("id_")
            )

            if unique_ratio >= 0.95 or name_suggests_id:

                results.append({
                    "column": col,
                    "unique_ratio": round(unique_ratio, 4),
                    "name_suggests_identifier": name_suggests_id
                })

        return results

    # Detect constant and near-constant columns
    def detect_constant_features(self, df):

        results = []

        for col in df.columns:

            unique_count = df[col].nunique(
                dropna=True
            )

            if unique_count <= 1:

                results.append({
                    "column": col,
                    "type": "constant"
                })

            elif len(df) > 0:

                most_common_ratio = (
                    df[col].value_counts(
                        normalize=True,
                        dropna=False
                    ).iloc[0]
                )

                if most_common_ratio >= 0.99:

                    results.append({
                        "column": col,
                        "type": "near_constant",
                        "dominant_value_percentage": round(
                            float(most_common_ratio * 100), 2
                        )
                    })

        return results

    # Analyze missing values
    def analyze_missing_values(self, df):

        results = {}

        for col in df.columns:

            missing_count = int(
                df[col].isna().sum()
            )

            if missing_count > 0:

                missing_percentage = (
                    missing_count / len(df)
                ) * 100

                results[col] = {
                    "missing_count": missing_count,
                    "missing_percentage": round(
                        missing_percentage, 2
                    ),
                    "suggestion": (
                        "Investigate missingness before choosing "
                        "an imputation strategy."
                    )
                }

        return results

    # Identify highly correlated numerical features
    def detect_correlated_features(self, df):

        numerical_df = df.select_dtypes(
            include=np.number
        ).replace(
            [np.inf, -np.inf],
            np.nan
        )

        correlation = numerical_df.corr()

        results = []

        columns = correlation.columns.tolist()

        for i in range(len(columns)):

            for j in range(i + 1, len(columns)):

                col1 = columns[i]
                col2 = columns[j]

                value = correlation.loc[col1, col2]

                if (
                    pd.notna(value)
                    and abs(value) >= self.correlation_threshold
                ):

                    results.append({
                        "feature_1": col1,
                        "feature_2": col2,
                        "correlation": round(float(value), 4),
                        "suggestion": (
                            "Investigate redundancy. Do not "
                            "automatically remove either feature."
                        )
                    })

        return results

    # Analyze numerical skewness
    def analyze_skewness(self, df):

        results = {}

        numerical_columns = df.select_dtypes(
            include=np.number
        ).columns

        for col in numerical_columns:

            values = df[col].replace(
                [np.inf, -np.inf],
                np.nan
            ).dropna()

            if len(values) < 3 or values.nunique() < 2:
                continue

            skewness = values.skew()

            if abs(skewness) >= self.skewness_threshold:

                results[col] = {
                    "skewness": round(float(skewness), 4),
                    "suggestion": (
                        "Consider investigating a transformation. "
                        "For non-negative values, log1p may be useful."
                    )
                }

        return results

    # Analyze categorical features
    def analyze_categorical_features(self, df):

        results = {}

        categorical_columns = df.select_dtypes(
            include=["object", "category", "bool"]
        ).columns

        for col in categorical_columns:

            unique_count = df[col].nunique(
                dropna=True
            )

            results[col] = {
                "unique_values": int(unique_count),
                "high_cardinality": (
                    unique_count > self.high_cardinality_threshold
                )
            }

            if unique_count > self.high_cardinality_threshold:

                results[col]["suggestion"] = (
                    "Investigate frequency encoding, "
                    "careful grouping, or other encoding methods."
                )

            else:

                results[col]["suggestion"] = (
                    "One-hot encoding may be suitable, "
                    "depending on the model and task."
                )

        return results

    # Detect datetime-like columns stored as strings
    def detect_datetime_candidates(self, df):

        results = []

        for col in df.select_dtypes(
            include=["object", "string"]
        ).columns:

            if len(df) == 0:
                continue

            sample = df[col].dropna().head(100)

            if len(sample) == 0:
                continue

            parsed = pd.to_datetime(
                sample,
                errors="coerce"
            )

            success_ratio = parsed.notna().mean()

            if success_ratio >= 0.80:

                results.append({
                    "column": col,
                    "parse_success_ratio": round(
                        float(success_ratio), 4
                    ),
                    "suggestion": (
                        "Investigate converting this column "
                        "to datetime."
                    )
                })

        return results

    # Detect suspicious target leakage columns
    def detect_possible_leakage(self, df, target_column=None):

        results = []

        suspicious_terms = [
            "leak",
            "future",
            "outcome",
            "post_event",
            "after_event"
        ]

        for col in df.columns:

            if col == target_column:
                continue

            name = str(col).lower()

            if any(
                term in name
                for term in suspicious_terms
            ):

                results.append({
                    "column": col,
                    "reason": (
                        "Column name suggests possible "
                        "future or post-outcome information."
                    )
                })

        return results

    # Generate candidate features
    def generate_candidate_features(self, df):

        candidate_df = df.copy()

        generated_features = []

        # 1. Missing-value indicators
        for col in df.columns:

            if df[col].isna().any():

                new_col = f"{col}_was_missing"

                candidate_df[new_col] = (
                    df[col].isna().astype(int)
                )

                generated_features.append({
                    "feature": new_col,
                    "source": col,
                    "transformation": "Missing-value indicator"
                })

        # 2. Log transformations for non-negative,
        # positively skewed numerical columns
        numerical_columns = df.select_dtypes(
            include=np.number
        ).columns

        for col in numerical_columns:

            values = df[col].replace(
                [np.inf, -np.inf],
                np.nan
            ).dropna()

            if len(values) < 3:
                continue

            if values.nunique() < 2:
                continue

            if values.min() < 0:
                continue

            if values.skew() <= self.skewness_threshold:
                continue

            new_col = f"{col}_log1p"

            candidate_df[new_col] = np.log1p(
                df[col].clip(lower=0)
            )

            generated_features.append({
                "feature": new_col,
                "source": col,
                "transformation": "Log1p"
            })

        # 3. Datetime components
        for col in df.select_dtypes(
            include=["datetime"]
        ).columns:

            candidate_df[f"{col}_year"] = df[col].dt.year

            candidate_df[f"{col}_month"] = df[col].dt.month

            candidate_df[f"{col}_day"] = df[col].dt.day

            candidate_df[f"{col}_weekday"] = df[col].dt.dayofweek

            generated_features.extend([

                {
                    "feature": f"{col}_year",
                    "source": col,
                    "transformation": "Extract year"
                },

                {
                    "feature": f"{col}_month",
                    "source": col,
                    "transformation": "Extract month"
                },

                {
                    "feature": f"{col}_day",
                    "source": col,
                    "transformation": "Extract day"
                },

                {
                    "feature": f"{col}_weekday",
                    "source": col,
                    "transformation": "Extract weekday"
                }

            ])

        return candidate_df, generated_features

    # Complete feature engineering analysis
    def analyze(self, df, target_column=None):

        if df is None or df.empty:
            raise ValueError("Dataset is empty.")

        if target_column is not None and target_column not in df.columns:
            raise ValueError(
                f"Target column '{target_column}' does not exist."
            )

        column_types = self.identify_columns(df)

        candidate_df, generated_features = (
            self.generate_candidate_features(df)
        )

        return {

            "column_types": column_types,

            "identifier_columns":
                self.detect_identifier_columns(df),

            "constant_features":
                self.detect_constant_features(df),

            "missing_values":
                self.analyze_missing_values(df),

            "correlated_features":
                self.detect_correlated_features(df),

            "skewness":
                self.analyze_skewness(df),

            "categorical_analysis":
                self.analyze_categorical_features(df),

            "datetime_candidates":
                self.detect_datetime_candidates(df),

            "possible_leakage":
                self.detect_possible_leakage(
                    df,
                    target_column
                ),

            "generated_features":
                generated_features,

            "original_shape": df.shape,

            "candidate_shape": candidate_df.shape,

            "candidate_dataframe": candidate_df

        }