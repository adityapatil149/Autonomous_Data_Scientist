import os
import numpy as np
import pandas as pd
import shap
import plotly.express as px

from sklearn.inspection import permutation_importance


class ExplainabilityAgent:

    def __init__(
        self,
        output_dir="reports/explainability",
        random_state=42
    ):

        self.output_dir = output_dir
        self.random_state = random_state

        os.makedirs(
            self.output_dir,
            exist_ok=True
        )

    # Calculate permutation feature importance
    def calculate_permutation_importance(
        self,
        model_developer,
        n_repeats=5
    ):

        model = model_developer.best_model

        X_test = model_developer.X_test
        y_test = model_developer.y_test

        scoring = (
            "f1_weighted"
            if model_developer.task_type == "classification"
            else "r2"
        )

        importance = permutation_importance(
            model,
            X_test,
            y_test,
            n_repeats=n_repeats,
            random_state=self.random_state,
            scoring=scoring,
            n_jobs=-1
        )

        importance_df = pd.DataFrame({

            "feature": X_test.columns,

            "importance_mean": importance.importances_mean,

            "importance_std": importance.importances_std

        })

        importance_df = importance_df.sort_values(
            by="importance_mean",
            ascending=False
        ).reset_index(drop=True)

        return importance_df

    # Generate permutation importance chart
    def generate_importance_chart(self, importance_df):

        top_features = importance_df.head(20)

        fig = px.bar(
            top_features,
            x="importance_mean",
            y="feature",
            orientation="h",
            error_x="importance_std",
            title="Permutation Feature Importance"
        )

        fig.update_layout(
            yaxis={"categoryorder": "total ascending"},
            xaxis_title="Decrease in model performance",
            yaxis_title="Feature"
        )

        return fig

    # Generate SHAP explanations
    def generate_shap_explanations(
        self,
        model_developer,
        max_samples=100
    ):

        model = model_developer.best_model

        X_train = model_developer.X_train
        X_test = model_developer.X_test

        # Limit samples to control computation time
        background = X_train.sample(
            min(50, len(X_train)),
            random_state=self.random_state
        )

        explain_data = X_test.sample(
            min(max_samples, len(X_test)),
            random_state=self.random_state
        )

        # Explain the complete preprocessing + model pipeline.
        # This keeps explanations aligned with original input columns.
        def prediction_function(data):

            input_df = pd.DataFrame(
                data,
                columns=X_train.columns
            )

            if model_developer.task_type == "classification":

                return model.predict_proba(input_df)

            return model.predict(input_df)

        try:

            explainer = shap.Explainer(
                prediction_function,
                background
            )

            shap_values = explainer(
                explain_data
            )

            return {
                "status": "success",
                "explainer": explainer,
                "shap_values": shap_values,
                "explained_data": explain_data
            }

        except Exception as e:

            return {
                "status": "failed",
                "error": str(e),
                "explainer": None,
                "shap_values": None,
                "explained_data": explain_data
            }

    # Explain an individual prediction
    def explain_prediction(
        self,
        model_developer,
        row
    ):

        model = model_developer.best_model

        if isinstance(row, pd.Series):

            row = row.to_frame().T

        if not isinstance(row, pd.DataFrame):

            raise TypeError(
                "row must be a pandas Series or DataFrame."
            )

        if len(row) != 1:

            raise ValueError(
                "Provide exactly one observation."
            )

        prediction = model.predict(row)[0]

        explanation = {

            "prediction": str(prediction),

            "feature_values": row.iloc[0].to_dict()

        }

        if model_developer.task_type == "classification":

            if hasattr(model, "predict_proba"):

                probabilities = model.predict_proba(row)[0]

                explanation["class_probabilities"] = {

                    str(class_name): float(probability)

                    for class_name, probability in zip(
                        model.classes_,
                        probabilities
                    )

                }

        return explanation

    # Save visualizations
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

    # Main explainability workflow
    def analyze(self, model_developer):

        if model_developer.best_model is None:

            raise ValueError(
                "Train a model before running explainability."
            )

        print("\nCalculating permutation importance...")

        importance_df = self.calculate_permutation_importance(
            model_developer
        )

        figures = {

            "permutation_importance":
                self.generate_importance_chart(
                    importance_df
                )

        }

        print("\nGenerating SHAP explanations...")

        shap_results = self.generate_shap_explanations(
            model_developer
        )

        saved_files = self.save_visualizations(
            figures
        )

        return {

            "best_model": model_developer.best_model_name,

            "permutation_importance": importance_df,

            "shap_explanations": shap_results,

            "visualizations": saved_files

        }
