import pandas as pd
import numpy as np


class DatasetProfiler:

    def __init__(self, file_path):

        self.file_path = file_path
        self.df = None

    # Load dataset
    def load_dataset(self):

        try:
            self.df = pd.read_csv(self.file_path)

            print("Dataset loaded successfully!")

            return self.df

        except Exception as e:

            print(f"Error loading dataset: {e}")

            return None

    # Basic dataset information
    def basic_information(self):

        if self.df is None:
            raise ValueError("Dataset not loaded.")

        return {
            "total_rows": self.df.shape[0],
            "total_columns": self.df.shape[1],
            "column_names": self.df.columns.tolist(),
            "memory_usage_mb": round(
                self.df.memory_usage(deep=True).sum() / (1024 ** 2), 2
            )
        }

    # Identify numerical and categorical columns
    def identify_column_types(self):

        numerical = self.df.select_dtypes(
            include=np.number
        ).columns.tolist()

        categorical = self.df.select_dtypes(
            include=["object", "category", "bool"]
        ).columns.tolist()

        datetime_columns = self.df.select_dtypes(
            include=["datetime"]
        ).columns.tolist()

        return {
            "numerical_columns": numerical,
            "categorical_columns": categorical,
            "datetime_columns": datetime_columns
        }

    # Missing value analysis
    def missing_value_analysis(self):

        missing = self.df.isnull().sum()

        missing = missing[missing > 0]

        return {
            col: {
                "missing_count": int(count),
                "missing_percentage": round(
                    count / len(self.df) * 100, 2
                )
            }
            for col, count in missing.items()
        }

    # Duplicate analysis
    def duplicate_analysis(self):

        return {
            "duplicate_rows": int(
                self.df.duplicated().sum()
            )
        }

    # Numerical statistics
    def numerical_statistics(self):

        return self.df.describe().round(2).to_dict()

    # Categorical statistics
    def categorical_statistics(self):

        result = {}

        categorical_columns = self.identify_column_types()[
            "categorical_columns"
        ]

        for col in categorical_columns:

            result[col] = {
                "unique_values": int(
                    self.df[col].nunique()
                ),

                "top_values": self.df[col].value_counts(
                    dropna=False
                ).head(5).to_dict()
            }

        return result

    # Identify high-cardinality columns
    def high_cardinality_analysis(self, threshold=50):

        result = {}

        for col in self.df.columns:

            unique_count = self.df[col].nunique()

            if unique_count > threshold:

                result[col] = int(unique_count)

        return result

    # Generate complete dataset profile
    def generate_profile(self):

        if self.df is None:
            self.load_dataset()

        profile = {

            "basic_information": self.basic_information(),

            "column_types": self.identify_column_types(),

            "missing_values": self.missing_value_analysis(),

            "duplicates": self.duplicate_analysis(),

            "numerical_statistics": self.numerical_statistics(),

            "categorical_statistics": self.categorical_statistics(),

            "high_cardinality_columns": self.high_cardinality_analysis()

        }

        return profile