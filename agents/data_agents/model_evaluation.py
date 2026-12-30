
import os

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


class ModelEvaluationAgent:

    def __init__(self, output_dir="reports/evaluation"):

        self.output_dir = output_dir

        os.makedirs(
            self.output_dir,
            exist_ok=True
        )

    # Evaluate classification models
    def evaluate_classification(self, model_developer):

        model = model_developer.best_model

        X_train = model_developer.X_train
        X_test = model_developer.X_test

        y_train = model_developer.y_train
        y_test = model_developer.y_test

        train_predictions = model.predict(X_train)
        test_predictions = model.predict(X_test)

        results = {

            "training_accuracy": accuracy_score(
                y_train,
                train_predictions
            ),

            "testing_accuracy": accuracy_score(
                y_test,
                test_predictions
            ),

            "testing_precision_weighted": precision_score(
                y_test,
                test_predictions,
                average="weighted",
                zero_division=0
            ),

            "testing_recall_weighted": recall_score(
                y_test,
                test_predictions,
                average="weighted",
                zero_division=0
            ),

            "testing_f1_weighted": f1_score(
                y_test,
                test_predictions,
                average="weighted",
                zero_division=0
            ),

            "classification_report": classification_report(
                y_test,
                test_predictions,
                output_dict=True,
                zero_division=0
            ),

            "confusion_matrix": confusion_matrix(
                y_test,
                test_predictions
            ).tolist(),

            "classes": model.classes_.tolist()

        }

        # ROC-AUC for binary and multiclass classification
        if hasattr(model, "predict_proba"):

            probabilities = model.predict_proba(X_test)

            try:

                if len(model.classes_) == 2:

                    positive_class = model.classes_[1]

                    y_binary = (
                        np.asarray(y_test) == positive_class
                    ).astype(int)

                    results["roc_auc"] = roc_auc_score(
                        y_binary,
                        probabilities[:, 1]
                    )

                else:

                    results["roc_auc"] = roc_auc_score(
                        y_test,
                        probabilities,
                        multi_class="ovr",
                        average="weighted",
                        labels=model.classes_
                    )

            except ValueError:

                results["roc_auc"] = None

        else:

            probabilities = None

            results["roc_auc"] = None

        # Simple overfitting indicator
        accuracy_gap = (
            results["training_accuracy"]
            - results["testing_accuracy"]
        )

        results["training_testing_accuracy_gap"] = float(
            accuracy_gap
        )

        if accuracy_gap > 0.15:

            results["generalization_assessment"] = (
                "Possible overfitting: training accuracy "
                "is substantially higher than testing accuracy."
            )

        elif accuracy_gap < -0.05:

            results["generalization_assessment"] = (
                "Testing accuracy is higher than training accuracy. "
                "Investigate data variation and split characteristics."
            )

        else:

            results["generalization_assessment"] = (
                "No large training-testing accuracy gap detected."
            )

        return results

    # Evaluate regression models
    def evaluate_regression(self, model_developer):

        model = model_developer.best_model

        X_train = model_developer.X_train
        X_test = model_developer.X_test

        y_train = model_developer.y_train
        y_test = model_developer.y_test

        train_predictions = model.predict(X_train)
        test_predictions = model.predict(X_test)

        train_mse = mean_squared_error(
            y_train,
            train_predictions
        )

        test_mse = mean_squared_error(
            y_test,
            test_predictions
        )

        results = {

            "training_mae": mean_absolute_error(
                y_train,
                train_predictions
            ),

            "testing_mae": mean_absolute_error(
                y_test,
                test_predictions
            ),

            "training_rmse": np.sqrt(train_mse),

            "testing_rmse": np.sqrt(test_mse),

            "training_r2": r2_score(
                y_train,
                train_predictions
            ),

            "testing_r2": r2_score(
                y_test,
                test_predictions
            )

        }

        r2_gap = (
            results["training_r2"]
            - results["testing_r2"]
        )

        results["training_testing_r2_gap"] = float(
            r2_gap
        )

        if r2_gap > 0.15:

            results["generalization_assessment"] = (
                "Possible overfitting: training R2 is "
                "substantially higher than testing R2."
            )

        elif results["training_r2"] < 0.30:

            results["generalization_assessment"] = (
                "Possible underfitting: training R2 is low. "
                "Investigate features and model complexity."
            )

        else:

            results["generalization_assessment"] = (
                "No strong overfitting signal detected "
                "using the R2 gap."
            )

        return results

    # Generate classification visualizations
    def classification_visualizations(self, model_developer):

        model = model_developer.best_model

        X_test = model_developer.X_test
        y_test = model_developer.y_test

        predictions = model.predict(X_test)

        figures = {}

        # Confusion matrix
        cm = confusion_matrix(
            y_test,
            predictions,
            labels=model.classes_
        )

        fig = px.imshow(
            cm,
            text_auto=True,
            x=[str(x) for x in model.classes_],
            y=[str(x) for x in model.classes_],
            labels={
                "x": "Predicted",
                "y": "Actual",
                "color": "Count"
            },
            title="Confusion Matrix"
        )

        figures["confusion_matrix"] = fig

        # ROC and Precision-Recall curves for binary classification
        if (
            len(model.classes_) == 2
            and hasattr(model, "predict_proba")
        ):

            probabilities = model.predict_proba(X_test)[:, 1]

            positive_class = model.classes_[1]

            y_binary = (
                np.asarray(y_test) == positive_class
            ).astype(int)

            if len(np.unique(y_binary)) == 2:

                fpr, tpr, _ = roc_curve(
                    y_binary,
                    probabilities
                )

                roc_auc = roc_auc_score(
                    y_binary,
                    probabilities
                )

                roc_fig = go.Figure()

                roc_fig.add_trace(
                    go.Scatter(
                        x=fpr,
                        y=tpr,
                        mode="lines",
                        name=f"ROC AUC = {roc_auc:.3f}"
                    )
                )

                roc_fig.add_trace(
                    go.Scatter(
                        x=[0, 1],
                        y=[0, 1],
                        mode="lines",
                        name="Random Classifier"
                    )
                )

                roc_fig.update_layout(
                    title="ROC Curve",
                    xaxis_title="False Positive Rate",
                    yaxis_title="True Positive Rate"
                )

                figures["roc_curve"] = roc_fig

                precision, recall, _ = precision_recall_curve(
                    y_binary,
                    probabilities
                )

                pr_fig = px.line(
                    x=recall,
                    y=precision,
                    title="Precision-Recall Curve",
                    labels={
                        "x": "Recall",
                        "y": "Precision"
                    }
                )

                figures["precision_recall_curve"] = pr_fig

        return figures

    # Generate regression visualizations
    def regression_visualizations(self, model_developer):

        model = model_developer.best_model

        X_test = model_developer.X_test
        y_test = model_developer.y_test

        predictions = model.predict(X_test)

        residuals = (
            np.asarray(y_test) - predictions
        )

        figures = {}

        # Actual versus predicted
        actual_predicted = pd.DataFrame({

            "Actual": np.asarray(y_test),

            "Predicted": predictions

        })

        fig1 = px.scatter(
            actual_predicted,
            x="Actual",
            y="Predicted",
            title="Actual vs Predicted Values"
        )

        figures["actual_vs_predicted"] = fig1

        # Residual distribution
        residual_df = pd.DataFrame({

            "Residual": residuals

        })

        fig2 = px.histogram(
            residual_df,
            x="Residual",
            title="Residual Distribution"
        )

        figures["residual_distribution"] = fig2

        # Residuals versus predicted values
        residual_plot = pd.DataFrame({

            "Predicted": predictions,

            "Residual": residuals

        })

        fig3 = px.scatter(
            residual_plot,
            x="Predicted",
            y="Residual",
            title="Residuals vs Predicted Values"
        )

        fig3.add_hline(
            y=0,
            line_dash="dash"
        )

        figures["residuals_vs_predicted"] = fig3

        return figures

    # Save generated charts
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

    # Main evaluation method
    def evaluate(self, model_developer):

        if model_developer.best_model is None:

            raise ValueError(
                "Train a model before evaluation."
            )

        if model_developer.task_type == "classification":

            metrics = self.evaluate_classification(
                model_developer
            )

            figures = self.classification_visualizations(
                model_developer
            )

        else:

            metrics = self.evaluate_regression(
                model_developer
            )

            figures = self.regression_visualizations(
                model_developer
            )

        saved_files = self.save_visualizations(
            figures
        )

        return {

            "task_type": model_developer.task_type,

            "best_model": model_developer.best_model_name,

            "evaluation_metrics": metrics,

            "visualizations": saved_files

        }
