class ResearchDirectorAgent:

    def __init__(self, max_experiments=3):
        self.max_experiments = max_experiments

    def decide(
        self,
        critic_findings,
        experiment_count,
        feature_findings=None,
        previous_experiments=None,
        data_investigation_findings=None,
        max_experiments=None

    ):

        decision = critic_findings.get("decision")
        rankings = critic_findings.get("model_rankings", [])

        previous_experiments = previous_experiments or []

        # 1. Enforce experiment limit
        experiment_limit = (
            max_experiments
            if max_experiments is not None
            else self.max_experiments
        )

        if experiment_count >= experiment_limit:
            return {
                "action": "stop",
                "reason": "Maximum experiment limit reached.",
                "priority": "none"
            }

        # Consider data investigation findings
        # 2. Evaluate data investigation findings

        investigation = data_investigation_findings or {}

        warnings = investigation.get("warnings", [])

        critical_warnings = []
        review_warnings = []

        for warning in warnings:

            # Support both dictionary and string warning formats
            if isinstance(warning, dict):
                severity = warning.get("severity", "info")
                message = warning.get("message", str(warning))
            else:
                severity = "info"
                message = str(warning)

            if severity == "critical":
                critical_warnings.append(message)

            elif severity == "review":
                review_warnings.append(message)


        # Stop for critical issues
        if critical_warnings:
            return {
                "action": "stop",
                "reason": "Critical data quality issues detected.",
                "priority": "critical",
                "investigation_warnings": critical_warnings
            }


        # Request human review for review-level issues
        if review_warnings:
            return {
                "action": "stop",
                "reason": "Data investigation requires human review.",
                "priority": "high",
                "investigation_warnings": review_warnings
            }

        # 2. Check for potential data leakage first
        if feature_findings:
            diagnostics = feature_findings.get("diagnostics", {})

            if diagnostics.get("potential_leakage"):
                return {
                    "action": "investigate_data",
                    "reason": (
                        "Potential target leakage was identified "
                        "during feature analysis."
                    ),
                    "priority": "high"
                }

        # 3. Check critic decision
        if decision == "provisionally_accepted":
            return {
                "action": "stop",
                "reason": (
                    "The current leading model passed "
                    "the provisional stability check."
                ),
                "priority": "none"
            }

        if decision != "needs_investigation":
            return {
                "action": "investigate_data",
                "reason": (
                    "The critic returned an unexpected decision. "
                    "Further investigation is required."
                ),
                "priority": "high"
            }

        if not rankings:
            return {
                "action": "investigate_data",
                "reason": "No model rankings are available.",
                "priority": "high"
            }

        # 4. Identify the best model
        best_model = rankings[0]

        best_model_name = best_model["model"]
        current_score = best_model.get("cv_mean")
        current_metric = best_model.get("scoring_metric")
        current_std = best_model.get("cv_std")

        # 5. Compare against historical experiments
        historical_scores = [
            experiment.get("cv_score")
            for experiment in previous_experiments
            if (
                experiment.get("model_name") == best_model_name
                and experiment.get("strategy") == "hyperparameter_optimization"
                and experiment.get("scoring_metric") == current_metric
                and experiment.get("cv_score") is not None
                and current_metric is not None
            )
        ]

        if historical_scores and current_score is not None:

            best_historical_score = max(historical_scores)

            print("\nHistorical Performance Comparison")
            print("Evaluation Metric:", current_metric)
            print("Current CV Score:", current_score)
            print("Best Historical CV Score:", best_historical_score)

            if current_score <= best_historical_score:
                return {
                    "action": "alternative_model",
                    "reason": (
                        f"{best_model_name} did not outperform "
                        "its previous hyperparameter optimization "
                        "result using the same evaluation metric. "
                        "Exploring an alternative model."
                    ),
                    "priority": "high"
                }

        # 6. Check whether this model was already tuned
        previously_tuned = any(
            experiment.get("model_name") == best_model_name
            and experiment.get("strategy") == "hyperparameter_optimization"
            and experiment.get("scoring_metric") == current_metric
            and current_metric is not None
            for experiment in previous_experiments
        )

        # 7. Decide whether to tune or try another model
        if current_std is None:
            return {
                "action": "investigate_data",
                "reason": (
                    "Cross-validation variability is unavailable. "
                    "Further investigation is required."
                ),
                "priority": "high"
            }

        if current_std > 0.05:

            if previously_tuned:
                return {
                    "action": "alternative_model",
                    "reason": (
                        f"{best_model_name} already underwent "
                        "hyperparameter optimization using the "
                        "same evaluation metric. Trying an "
                        "alternative model."
                    ),
                    "priority": "high"
                }

            return {
                "action": "hyperparameter_optimization",
                "reason": (
                    f"{best_model_name} has high cross-validation "
                    "variability and has not been tuned previously."
                ),
                "priority": "high"
            }

        # 8. Try an alternative model if further investigation is needed
        return {
            "action": "alternative_model",
            "reason": (
                "The current model requires further investigation "
                "using an alternative algorithm."
            ),
            "priority": "medium"
        }