import os
import joblib
import warnings

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    StandardScaler,
    OneHotEncoder
)

from sklearn.impute import SimpleImputer

from sklearn.model_selection import (
    train_test_split,
    cross_val_score
)

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from sklearn.linear_model import (
    LogisticRegression,
    LinearRegression,
    Ridge
)

from sklearn.ensemble import (
    RandomForestClassifier,
    ExtraTreesClassifier,
    RandomForestRegressor,
    ExtraTreesRegressor
)


class ModelDeveloperAgent:

    def __init__(
        self,
        target_column,
        task_type,
        test_size=0.20,
        random_state=42
    ):

        if task_type not in ["classification", "regression"]:
            raise ValueError(
                "task_type must be classification or regression."
            )

        self.target_column = target_column
        self.task_type = task_type
        self.test_size = test_size
        self.random_state = random_state

        self.models = {}
        self.results = {}
        self.best_model = None
        self.best_model_name = None

        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None

        self.preprocessor = None

    # Prepare the dataset
    def prepare_data(self, df):

        if self.target_column not in df.columns:
            raise ValueError(
                f"Target column '{self.target_column}' not found."
            )

        data = df.copy()

        # Remove rows with missing target values
        data = data.dropna(
            subset=[self.target_column]
        )

        if data.empty:
            raise ValueError(
                "No rows remain after removing missing target values."
            )

        # Convert datetime columns into numerical components
        for col in data.select_dtypes(
            include=["datetime"]
        ).columns:

            data[f"{col}_year"] = data[col].dt.year
            data[f"{col}_month"] = data[col].dt.month
            data[f"{col}_day"] = data[col].dt.day
            data[f"{col}_weekday"] = data[col].dt.dayofweek

            data.drop(
                columns=[col],
                inplace=True
            )

        # Attempt to identify numerical columns stored as strings
        for col in data.select_dtypes(
            include=["object", "string"]
        ).columns:

            if col == self.target_column:
                continue

            converted = pd.to_numeric(
                data[col],
                errors="coerce"
            )

            valid_ratio = converted.notna().mean()

            if valid_ratio >= 0.90:

                data[col] = converted

        X = data.drop(
            columns=[self.target_column]
        )

        y = data[self.target_column]

        if X.shape[1] == 0:
            raise ValueError(
                "No features available for model training."
            )

        if self.task_type == "classification":

            if y.nunique() < 2:
                raise ValueError(
                    "Classification requires at least two target classes."
                )

            if y.value_counts().min() < 2:
                raise ValueError(
                    "Every class needs at least two observations "
                    "for a stratified train/test split."
                )

        if self.task_type == "regression":

            if not pd.api.types.is_numeric_dtype(y):
                raise ValueError(
                    "Regression requires a numerical target."
                )

            if y.nunique() < 2:
                raise ValueError(
                    "Regression requires at least two distinct target values."
                )

        return X, y

    # Build preprocessing pipeline
    def build_preprocessor(self, X):

        numerical_columns = X.select_dtypes(
            include=np.number
        ).columns.tolist()

        categorical_columns = X.select_dtypes(
            include=["object", "category", "bool", "string"]
        ).columns.tolist()

        numerical_pipeline = Pipeline([

            (
                "imputer",
                SimpleImputer(strategy="median")
            ),

            (
                "scaler",
                StandardScaler()
            )

        ])

        categorical_pipeline = Pipeline([

            (
                "imputer",
                SimpleImputer(strategy="most_frequent")
            ),

            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore"
                )
            )

        ])

        transformers = []

        if numerical_columns:

            transformers.append((
                "numerical",
                numerical_pipeline,
                numerical_columns
            ))

        if categorical_columns:

            transformers.append((
                "categorical",
                categorical_pipeline,
                categorical_columns
            ))

        if not transformers:
            raise ValueError(
                "No supported numerical or categorical features found."
            )

        preprocessor = ColumnTransformer(
            transformers=transformers,
            remainder="drop"
        )

        self.preprocessor = preprocessor

        return preprocessor

    # Select candidate algorithms
    def get_models(self):

        if self.task_type == "classification":

            return {

                "Logistic Regression": LogisticRegression(
                    max_iter=1000,
                    class_weight="balanced",
                    random_state=self.random_state
                ),

                "Random Forest": RandomForestClassifier(
                    n_estimators=200,
                    class_weight="balanced",
                    random_state=self.random_state,
                    n_jobs=-1
                ),

                "Extra Trees": ExtraTreesClassifier(
                    n_estimators=200,
                    class_weight="balanced",
                    random_state=self.random_state,
                    n_jobs=-1
                )

            }

        return {

            "Linear Regression": LinearRegression(),

            "Ridge Regression": Ridge(),

            "Random Forest": RandomForestRegressor(
                n_estimators=200,
                random_state=self.random_state,
                n_jobs=-1
            ),

            "Extra Trees": ExtraTreesRegressor(
                n_estimators=200,
                random_state=self.random_state,
                n_jobs=-1
            )

        }

    # Split dataset
    def split_data(self, X, y):

        stratify = None

        if self.task_type == "classification":

            stratify = y

        self.X_train, self.X_test, self.y_train, self.y_test = (
            train_test_split(
                X,
                y,
                test_size=self.test_size,
                random_state=self.random_state,
                stratify=stratify
            )
        )

    # Calculate evaluation metrics
    def evaluate_model(self, model, X_test, y_test):

        predictions = model.predict(X_test)

        if self.task_type == "classification":

            results = {

                "accuracy": accuracy_score(
                    y_test,
                    predictions
                ),

                "precision_weighted": precision_score(
                    y_test,
                    predictions,
                    average="weighted",
                    zero_division=0
                ),

                "recall_weighted": recall_score(
                    y_test,
                    predictions,
                    average="weighted",
                    zero_division=0
                ),

                "f1_weighted": f1_score(
                    y_test,
                    predictions,
                    average="weighted",
                    zero_division=0
                )

            }

            # ROC-AUC when probability predictions are available
            if hasattr(model, "predict_proba"):

                probabilities = model.predict_proba(
                    X_test
                )

                try:

                    if len(model.classes_) == 2:

                        results["roc_auc"] = roc_auc_score(
                            y_test,
                            probabilities[:, 1],
                            labels=model.classes_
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

            return results

        mse = mean_squared_error(
            y_test,
            predictions
        )

        return {

            "mae": mean_absolute_error(
                y_test,
                predictions
            ),

            "mse": mse,

            "rmse": np.sqrt(mse),

            "r2": r2_score(
                y_test,
                predictions
            )

        }

    # Train and compare models using cross-validation
    def train_models(self, df):

        X, y = self.prepare_data(df)

        # Keep the test set separate from model selection
        self.split_data(X, y)

        model_candidates = self.get_models()

        results = {}

        # Determine a safe number of CV folds
        if self.task_type == "classification":
            min_class_count = int(self.y_train.value_counts().min())
            cv = min(5, min_class_count)
            scoring = "f1_weighted"
        else:
            cv = min(5, len(self.X_train))
            scoring = "r2"

        if cv < 2:
            raise ValueError(
                "Not enough training observations for cross-validation."
            )

        best_score = -np.inf
        best_pipeline = None

        for model_name, algorithm in model_candidates.items():

            print(f"\nCross-validating {model_name}...")

            pipeline = Pipeline([
                (
                    "preprocessor",
                    self.build_preprocessor(self.X_train)
                ),
                (
                    "model",
                    algorithm
                )
            ])

            with warnings.catch_warnings():

                warnings.simplefilter("ignore")

                # Cross-validation happens only on training data.
                # Preprocessing is fitted independently inside each fold.
                scores = cross_val_score(
                    pipeline,
                    self.X_train,
                    self.y_train,
                    cv=cv,
                    scoring=scoring,
                    n_jobs=1
                )

            mean_score = float(scores.mean())
            std_score = float(scores.std())

            results[model_name] = {
                "cv_scores": scores.tolist(),
                "cv_mean": mean_score,
                "cv_std": std_score,
                "selection_score": mean_score,
                "scoring_metric": scoring
            }

            print(
                f"CV mean: {mean_score:.4f} | "
                f"CV std: {std_score:.4f}"
            )

            if mean_score > best_score:

                best_score = mean_score
                self.best_model_name = model_name
                best_pipeline = pipeline

        # Fit only the selected model on the complete training set
        self.best_model = best_pipeline

        with warnings.catch_warnings():

            warnings.simplefilter("ignore")

            self.best_model.fit(
                self.X_train,
                self.y_train
            )

        self.results = results

        print("\nBest Model:", self.best_model_name)
        print("Cross-validation score:", best_score)

        return results

    # Cross-validation of the selected model
    def cross_validate_best_model(self, cv=5):

        if self.best_model is None:
            raise ValueError(
                "Train models before running cross-validation."
            )

        class_counts = None

        if self.task_type == "classification":

            class_counts = self.y_train.value_counts()

            cv = min(
                cv,
                int(class_counts.min())
            )

        else:

            cv = min(
                cv,
                len(self.X_train)
            )

        if cv < 2:

            raise ValueError(
                "Not enough training observations for cross-validation."
            )

        scoring = (
            "f1_weighted"
            if self.task_type == "classification"
            else "r2"
        )

        scores = cross_val_score(
            self.best_model,
            self.X_train,
            self.y_train,
            cv=cv,
            scoring=scoring,
            n_jobs=1
        )

        return {

            "scoring_metric": scoring,

            "folds": cv,

            "scores": scores.tolist(),

            "mean_score": float(scores.mean()),

            "standard_deviation": float(scores.std())

        }

    # Save the best model
    def save_best_model(
        self,
        output_dir="experiments/models"
    ):

        if self.best_model is None:
            raise ValueError(
                "No trained model available."
            )

        os.makedirs(
            output_dir,
            exist_ok=True
        )

        file_path = os.path.join(
            output_dir,
            "best_model.joblib"
        )

        joblib.dump(
            self.best_model,
            file_path
        )

        return file_path

    # Generate complete training report
    def generate_report(self):

        if self.best_model is None:
            raise ValueError(
                "Train models before generating a report."
            )

        return {

            "task_type": self.task_type,

            "target_column": self.target_column,

            "best_model": self.best_model_name,

            "model_comparison": self.results,

            "training_rows": len(self.X_train),

            "testing_rows": len(self.X_test),

            "number_of_features": self.X_train.shape[1]

        }