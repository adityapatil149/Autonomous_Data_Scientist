from sklearn.model_selection import GridSearchCV
import numpy as np

from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline

class ExperimentExecutor:

    def __init__(self):

        self.experiment_history = []

    def get_parameter_grid(self, model_name):

        parameter_grids = {

            "Logistic Regression": {
                "model__C": [0.1, 1, 10]
            },

            "Random Forest": {
                "model__n_estimators": [100, 200],
                "model__max_depth": [None, 10],
                "model__min_samples_split": [2, 5]
            },

            "Extra Trees": {
                "model__n_estimators": [100, 200],
                "model__max_depth": [None, 10],
                "model__min_samples_split": [2, 5]
            },

            "Ridge Regression": {
                "model__alpha": [0.1, 1, 10, 100]
            }

        }

        return parameter_grids.get(model_name)

    def execute(self, model_developer, max_folds=5):

        if model_developer.best_model is None:
            raise ValueError("No selected model available.")

        model_name = model_developer.best_model_name

        parameter_grid = self.get_parameter_grid(model_name)

        if parameter_grid is None:

            return {
                "status": "skipped",
                "reason": (
                    f"No tuning configuration available "
                    f"for {model_name}."
                )
            }

        # Determine safe cross-validation folds
        if model_developer.task_type == "classification":

            min_class_count = int(
                model_developer.y_train.value_counts().min()
            )

            cv = min(max_folds, min_class_count)

            scoring = "f1_weighted"

        else:

            cv = min(max_folds, len(model_developer.X_train))

            scoring = "r2"

        if cv < 2:
            raise ValueError(
                "Not enough observations for hyperparameter tuning."
            )

        print(f"\n[Experiment Executor] Tuning {model_name}...")

        search = GridSearchCV(
            estimator=model_developer.best_model,
            param_grid=parameter_grid,
            scoring=scoring,
            cv=cv,
            n_jobs=1,
            refit=True
        )

        # Only training data is used.
        # The test set remains untouched.
        search.fit(
            model_developer.X_train,
            model_developer.y_train
        )

        # calculate the standard deviation

        best_index = search.best_index_

        fold_scores = [
            search.cv_results_[f"split{i}_test_score"][best_index]
            for i in range(cv)
        ]

        cv_std = float(np.std(fold_scores))

        # Update the selected model
        model_developer.best_model = search.best_estimator_

        experiment = {

            "model": model_name,

            "strategy": "hyperparameter_optimization",

            "status": "completed",

            "best_parameters": search.best_params_,

            "best_cv_score": float(search.best_score_),

            "scoring_metric": scoring,

            "cv_folds": cv,

            "number_of_configurations": len(search.cv_results_["params"]),

            "cv_std": cv_std

        }

        self.experiment_history.append(experiment)

        print("Best parameters:", search.best_params_)
        print("Best CV score:", search.best_score_)

        return experiment

    def get_experiment_history(self):

        return self.experiment_history

    # Alternative model experiment

    def try_alternative_models(self, model_developer, max_folds=5):

        print("\n[Experiment Executor] Searching alternative models...")

        candidates = model_developer.get_models()

        current_model = model_developer.best_model_name

        if model_developer.task_type == "classification":

            min_class_count = int(
                model_developer.y_train.value_counts().min()
            )

            cv = min(max_folds, min_class_count)
            scoring = "f1_weighted"

        else:

            cv = min(max_folds, len(model_developer.X_train))
            scoring = "r2"

        if cv < 2:
            raise ValueError("Insufficient data for cross-validation.")

        best_name = None
        best_score = -np.inf
        best_std = None
        best_pipeline = None

        results = {}

        for model_name, algorithm in candidates.items():

            if model_name == current_model:
                continue

            print(f"\nTesting alternative: {model_name}")

            pipeline = Pipeline([
                (
                    "preprocessor",
                    model_developer.build_preprocessor(
                        model_developer.X_train
                    )
                ),
                ("model", algorithm)
            ])

            scores = cross_val_score(
                pipeline,
                model_developer.X_train,
                model_developer.y_train,
                cv=cv,
                scoring=scoring,
                n_jobs=1
            )

            mean_score = float(scores.mean())
            std_score = float(scores.std())

            results[model_name] = {
                "cv_mean": mean_score,
                "cv_std": std_score,
                "scoring_metric": scoring
            }

            print(
                f"CV mean: {mean_score:.4f}, "
                f"CV std: {std_score:.4f}"
            )

            if mean_score > best_score:

                best_score = mean_score
                best_std = std_score
                best_name = model_name
                best_pipeline = pipeline

        if best_pipeline is None:

            return {
                "status": "skipped",
                "reason": "No alternative models available."
            }

        # Fit the selected alternative using training data only.
        best_pipeline.fit(
            model_developer.X_train,
            model_developer.y_train
        )

        model_developer.best_model = best_pipeline
        model_developer.best_model_name = best_name

        experiment = {
            "status": "completed",
            "strategy": "alternative_model",
            "previous_model": current_model,
            "selected_model": best_name,
            "best_cv_score": best_score,
            "cv_std": best_std,
            "scoring_metric": scoring,
            "model_results": results
        }

        self.experiment_history.append(experiment)

        print("\nSelected alternative:", best_name)
        print("Best CV score:", best_score)

        return experiment