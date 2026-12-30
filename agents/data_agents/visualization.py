import os

import numpy as np
import pandas as pd
import plotly.express as px


class VisualizationAgent:

    def __init__(self, output_dir="reports/visualizations"):

        self.output_dir = output_dir

        os.makedirs(
            self.output_dir,
            exist_ok=True
        )

    # Identify suitable columns
    def identify_columns(self, df):

        numerical_columns = df.select_dtypes(
            include=np.number
        ).columns.tolist()

        categorical_columns = df.select_dtypes(
            include=["object", "category", "bool"]
        ).columns.tolist()

        return numerical_columns, categorical_columns

    # Numerical distributions
    def generate_histograms(self, df, numerical_columns):

        figures = {}

        for col in numerical_columns[:10]:

            data = df[col].replace(
                [np.inf, -np.inf],
                np.nan
            ).dropna()

            if data.empty:
                continue

            fig = px.histogram(
                data,
                x=col,
                title=f"Distribution of {col}",
                marginal="box"
            )

            figures[f"histogram_{col}"] = fig

        return figures

    # Numerical box plots
    def generate_boxplots(self, df, numerical_columns):

        figures = {}

        for col in numerical_columns[:10]:

            data = df[col].replace(
                [np.inf, -np.inf],
                np.nan
            ).dropna()

            if data.empty:
                continue

            fig = px.box(
                data,
                y=col,
                title=f"Box Plot of {col}"
            )

            figures[f"boxplot_{col}"] = fig

        return figures

    # Categorical distributions
    def generate_categorical_charts(
        self,
        df,
        categorical_columns,
        max_categories=20
    ):

        figures = {}

        for col in categorical_columns[:10]:

            unique_count = df[col].nunique(
                dropna=False
            )

            # Avoid plotting identifiers or
            # excessively high-cardinality columns.
            if unique_count > max_categories:
                continue

            counts = (
                df[col]
                .fillna("Missing")
                .astype(str)
                .value_counts()
                .head(max_categories)
                .reset_index()
            )

            counts.columns = [
                "Category",
                "Count"
            ]

            fig = px.bar(
                counts,
                x="Category",
                y="Count",
                title=f"Category Distribution: {col}"
            )

            figures[f"category_{col}"] = fig

        return figures

    # Numerical correlation heatmap
    def generate_correlation_heatmap(
        self,
        df,
        numerical_columns
    ):

        if len(numerical_columns) < 2:
            return {}

        numerical_df = df[
            numerical_columns
        ].replace(
            [np.inf, -np.inf],
            np.nan
        )

        correlation = numerical_df.corr(
            method="pearson"
        )

        fig = px.imshow(
            correlation,
            text_auto=".2f",
            color_continuous_scale="RdBu_r",
            zmin=-1,
            zmax=1,
            title="Numerical Feature Correlation Heatmap"
        )

        return {
            "correlation_heatmap": fig
        }

    # Scatter plots for strongest correlations
    def generate_scatterplots(
        self,
        df,
        numerical_columns
    ):

        figures = {}

        if len(numerical_columns) < 2:
            return figures

        correlation = (
            df[numerical_columns]
            .replace([np.inf, -np.inf], np.nan)
            .corr()
            .abs()
        )

        pairs = []

        for i in range(len(numerical_columns)):

            for j in range(i + 1, len(numerical_columns)):

                col1 = numerical_columns[i]
                col2 = numerical_columns[j]

                value = correlation.loc[col1, col2]

                if pd.notna(value):

                    pairs.append(
                        (col1, col2, value)
                    )

        pairs.sort(
            key=lambda x: x[2],
            reverse=True
        )

        for col1, col2, strength in pairs[:3]:

            fig = px.scatter(
                df,
                x=col1,
                y=col2,
                title=(
                    f"{col1} vs {col2} "
                    f"(Correlation: {strength:.2f})"
                ),
                opacity=0.6
            )

            figures[
                f"scatter_{col1}_{col2}"
            ] = fig

        return figures

    # Generate complete visualization report
    def generate_visualizations(self, df):

        if df is None or df.empty:
            raise ValueError(
                "Dataset is empty or not loaded."
            )

        numerical_columns, categorical_columns = (
            self.identify_columns(df)
        )

        figures = {}

        figures.update(
            self.generate_histograms(
                df,
                numerical_columns
            )
        )

        figures.update(
            self.generate_boxplots(
                df,
                numerical_columns
            )
        )

        figures.update(
            self.generate_categorical_charts(
                df,
                categorical_columns
            )
        )

        figures.update(
            self.generate_correlation_heatmap(
                df,
                numerical_columns
            )
        )

        figures.update(
            self.generate_scatterplots(
                df,
                numerical_columns
            )
        )

        return figures

    # Save charts as HTML files
    def save_visualizations(self, figures):

        saved_files = []

        for name, fig in figures.items():

            file_path = os.path.join(
                self.output_dir,
                f"{name}.html"
            )

            fig.write_html(file_path)

            saved_files.append(file_path)

        return saved_files