import numpy as np


class ExperimentCriticAgent:

    def __init__(self, stability_threshold=0.05):

        self.stability_threshold = stability_threshold

    def evaluate(self, model_development_findings):

        model_results = model_development_findings.get(
            "model_comparison", {}
        )

        if not model_results:
            raise ValueError(
                "No model comparison results available."
            )

        evaluations = []

        for model_name, result in model_results.items():

            mean_score = result.get("cv_mean")
            std_score = result.get("cv_std")

            if mean_score is None or std_score is None:
                continue

            evaluations.append({
                "model": model_name,
                "cv_mean": float(mean_score),
                "cv_std": float(std_score),
                "scoring_metric": result.get("scoring_metric")
            })

        if not evaluations:
            raise ValueError(
                "No valid cross-validation results found."
            )

        # Higher scores are preferred for both current metrics:
        # weighted F1 for classification and R2 for regression.
        evaluations.sort(
            key=lambda item: item["cv_mean"],
            reverse=True
        )

        best = evaluations[0]

        unstable_models = [
            item["model"]
            for item in evaluations
            if item["cv_std"] > self.stability_threshold
        ]

        # This is a provisional research decision,
        # not proof that the model is good or generalizes.
        if best["cv_std"] <= self.stability_threshold:

            decision = "provisionally_accepted"

            explanation = (
                "The leading model has relatively low "
                "cross-validation score variability."
            )

            next_action = "proceed_to_final_evaluation"

        else:

            decision = "needs_investigation"

            explanation = (
                "The leading model has substantial "
                "variation across cross-validation folds."
            )

            next_action = "investigate_model_stability"

        return {

            "best_model": best["model"],

            "best_cv_mean": best["cv_mean"],

            "best_cv_std": best["cv_std"],

            "scoring_metric": best["scoring_metric"],

            "model_rankings": evaluations,

            "unstable_models": unstable_models,

            "decision": decision,

            "explanation": explanation,

            "next_action": next_action,

            "stability_threshold": self.stability_threshold

        }