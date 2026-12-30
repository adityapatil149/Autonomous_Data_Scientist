import os
import json
import pandas as pd
#at 17

from agents.data_agents.ml_research import MLResearchAgent

from agents.data_agents.model_developer import ModelDeveloperAgent

from agents.data_agents.model_evaluation import ModelEvaluationAgent

from agents.data_agents.explainability import ExplainabilityAgent

from agents.data_agents.experiment_critic import ExperimentCriticAgent

from agents.data_agents.experiment_executor import ExperimentExecutor

from agents.data_agents.research_director import ResearchDirectorAgent

from memory.experiment_tracker import ExperimentTracker

import numpy as np
import pandas as pd

from typing import TypedDict, Any

from langgraph.graph import StateGraph, END

from tools.data_profiling import DatasetProfiler

from agents.data_agents.detective import DataDetectiveAgent
from agents.data_agents.statistical import StatisticalAgent
from agents.data_agents.anomaly import AnomalyAgent
from agents.data_agents.visualization import VisualizationAgent
from agents.data_agents.hypothesis import HypothesisAgent
from agents.data_agents.skeptic import SkepticAgent
from agents.data_agents.experiment_planner import ExperimentPlannerAgent
from agents.data_agents.feature_engineering import FeatureEngineeringAgent

# SHARED STATE

class ResearchState(TypedDict, total=False):

    dataset_path: str
    target_column: str
    task_type: str

    df: Any

    dataset_profile: dict

    detective_findings: dict
    statistical_findings: dict
    anomaly_findings: dict
    visualization_findings: dict

    hypothesis_findings: dict
    skeptic_findings: dict
    experiment_plan: dict

    feature_findings: dict
    data_investigation_findings: dict

    ml_research_findings: dict
    target_information: dict

    model_development_findings: dict
    model_evaluation_findings: dict
    explainability_findings: dict

    experiment_critic_findings: dict
    research_director_findings: dict
    previous_experiments: list
    experiment_status: str

    experiment_count: int
    max_experiments: int
    experiment_history: list
    data_investigation_count: int
    max_data_investigations: int


# SUPERVISOR

class ResearchSupervisor:

    def __init__(self):

        # Initialize agents

        self.detective = DataDetectiveAgent()

        self.statistical = StatisticalAgent()

        self.anomaly = AnomalyAgent()

        self.visualization = VisualizationAgent()

        self.hypothesis = HypothesisAgent()

        self.skeptic = SkepticAgent()

        self.experiment_planner = ExperimentPlannerAgent()

        self.feature_engineering = FeatureEngineeringAgent()

        self.experiment_critic = ExperimentCriticAgent()

        self.experiment_executor = ExperimentExecutor()

        self.research_director = ResearchDirectorAgent(
            max_experiments=3
        )

        self.experiment_tracker = ExperimentTracker()

        # Build workflow

        self.graph = self.build_graph()

        # new agents

        self.ml_research = MLResearchAgent()

        self.model_evaluation = ModelEvaluationAgent()

        self.explainability = ExplainabilityAgent()

        self.model_developer = None


    # NODE 1: DATASET PROFILING

    def profile_dataset(self, state):

        print("\n[Supervisor] Starting dataset profiling...")

        profiler = DatasetProfiler(
            state["dataset_path"]
        )

        df = profiler.load_dataset()

        if df is None:

            raise ValueError(
                "Dataset loading failed."
            )

        profile = profiler.generate_profile()

        print("[Supervisor] Dataset profiling completed.")

        return {

            "df": df,

            "dataset_profile": profile

        }


    # NODE 2: DATA DETECTIVE

    def run_detective(self, state):

        print("\n[Supervisor] Running Data Detective...")

        result = self.detective.investigate(
            state["dataset_profile"]
        )

        findings = result.model_dump()

        print("[Supervisor] Data Detective completed.")

        return {

            "detective_findings": findings

        }


    # NODE 3: STATISTICAL ANALYSIS

    def run_statistical_analysis(self, state):

        print("\n[Supervisor] Running Statistical Agent...")

        results = self.statistical.analyze(
            state["df"]
        )

        print("[Supervisor] Statistical analysis completed.")

        return {

            "statistical_findings": results

        }


    # NODE 4: ANOMALY DETECTION

    def run_anomaly_detection(self, state):

        print("\n[Supervisor] Running Anomaly Agent...")

        results = self.anomaly.analyze(
            state["df"]
        )

        # Convert DataFrames into compact summaries
        # before passing findings to LLM agents.

        anomaly_findings = {

            "total_records": results["total_records"],

            "numerical_features_used":
                results["numerical_features_used"],

            "total_potential_anomalies":
                results["total_potential_anomalies"],

            "iqr_results": {

                col: {

                    "outlier_count":
                        info["outlier_count"],

                    "lower_bound":
                        info["lower_bound"],

                    "upper_bound":
                        info["upper_bound"]

                }

                for col, info in results["iqr_results"].items()

            },

            "zscore_results": {

                col: {

                    "outlier_count":
                        info["outlier_count"],

                    "threshold":
                        info["threshold"]

                }

                for col, info in results["zscore_results"].items()

            },

            "top_potential_anomalies":
                results["potential_anomalies"].head(20).to_dict(
                    orient="records"
                )

        }

        print("[Supervisor] Anomaly detection completed.")

        return {

            "anomaly_findings": anomaly_findings

        }


    # NODE 5: VISUALIZATION

    def run_visualization(self, state):

        print("\n[Supervisor] Running Visualization Agent...")

        figures = self.visualization.generate_visualizations(
            state["df"]
        )

        saved_files = self.visualization.save_visualizations(
            figures
        )

        visualization_findings = {

            "total_charts": len(figures),

            "chart_names": list(figures.keys()),

            "saved_files": saved_files

        }

        print("[Supervisor] Visualization completed.")

        return {

            "visualization_findings":
                visualization_findings

        }


    # NODE 6: HYPOTHESIS GENERATION

    def run_hypothesis_generation(self, state):

        print("\n[Supervisor] Running Hypothesis Agent...")

        result = self.hypothesis.generate_hypotheses(

            dataset_profile=state["dataset_profile"],

            detective_findings=state["detective_findings"],

            statistical_findings=state["statistical_findings"],

            anomaly_findings=state.get(
                "anomaly_findings",
                {
                    "status": "skipped",
                    "reason": "No suitable numerical features available."
                }
            ),

            visualization_findings=state["visualization_findings"]

        )

        findings = result.model_dump()

        print("[Supervisor] Hypothesis generation completed.")

        return {

            "hypothesis_findings": findings

        }


    # NODE 7: SKEPTIC

    def run_skeptic(self, state):

        print("\n[Supervisor] Running Skeptic Agent...")

        result = self.skeptic.evaluate(

            dataset_profile=state["dataset_profile"],

            statistical_findings=state["statistical_findings"],

            anomaly_findings=state.get(
                "anomaly_findings",
                {
                    "status": "skipped",
                    "reason": "Anomaly detection was not required."
                }
            ),

            hypothesis_findings=state["hypothesis_findings"]

        )

        findings = result.model_dump()

        print("[Supervisor] Skeptic evaluation completed.")

        return {

            "skeptic_findings": findings

        }


    # NODE 8: EXPERIMENT PLANNER

    def run_experiment_planner(self, state):

        print("\n[Supervisor] Running Experiment Planner...")

        result = self.experiment_planner.create_experiment_plan(

            dataset_profile=state["dataset_profile"],

            statistical_findings=state["statistical_findings"],

            hypothesis_findings=state["hypothesis_findings"],

            skeptic_findings=state["skeptic_findings"]

        )

        findings = result.model_dump()

        print("[Supervisor] Experiment planning completed.")

        return {

            "experiment_plan": findings

        }


    # NODE 9: FEATURE ENGINEERING

    def run_feature_engineering(self, state):

        print("\n[Supervisor] Running Feature Engineering Agent...")

        results = self.feature_engineering.analyze(
            state["df"]
        )

        # Do not put the complete DataFrame into
        # the LLM-facing research report.

        results.pop(
            "candidate_dataframe",
            None
        )

        print("[Supervisor] Feature engineering analysis completed.")

        return {

            "feature_findings": results

        }

    # Implement the Data Investigation method

    def run_data_investigation(self, state):

        print("\n[Data Investigation] Investigating dataset...")

        df = state.get("df")
        target_column = state.get("target_column")

        investigation_count = state.get(
            "data_investigation_count", 0
        )

        investigation_count += 1

        if df is None or df.empty:
            raise ValueError("Dataset is missing or empty.")

        warnings = []

        # 1. Dataset overview
        rows, columns = df.shape

        # 2. Missing-value analysis
        missing_values = {}

        missing_percentages = (
            df.isnull().mean() * 100
        )

        for column, percentage in missing_percentages.items():

            if percentage > 0:

                missing_values[column] = round(
                    float(percentage), 2
                )

        if missing_values:
            warnings.append(
                "Dataset contains missing values."
            )

        # 3. Duplicate rows
        duplicate_rows = int(df.duplicated().sum())

        if duplicate_rows > 0:
            warnings.append(
                f"Dataset contains {duplicate_rows} duplicate rows."
            )

        # 4. Constant columns
        constant_columns = []

        for column in df.columns:

            if df[column].nunique(dropna=False) <= 1:
                constant_columns.append(column)

        if constant_columns:
            warnings.append(
                "Dataset contains constant columns."
            )

        # 5. High-cardinality categorical columns
        high_cardinality_columns = []

        categorical_columns = df.select_dtypes(
            include=["object", "category", "string"]
        ).columns

        for column in categorical_columns:

            if column == target_column:
                continue

            unique_values = df[column].nunique()

            if unique_values > 50:

                high_cardinality_columns.append({
                    "column": column,
                    "unique_values": int(unique_values)
                })

        if high_cardinality_columns:
            warnings.append(
                "Dataset contains high-cardinality categorical features."
            )

        # 6. Target analysis
        target_analysis = {}

        suspicious_correlations = []

        if target_column and target_column in df.columns:

            target = df[target_column]

            target_analysis = {
                "column": target_column,
                "unique_values": int(target.nunique()),
                "missing_values": int(target.isnull().sum()),
                "distribution": target.value_counts(
                    dropna=False
                ).head(20).to_dict()
            }

            # 7. Categorical feature-target association
            for column in categorical_columns:

                if column == target_column:
                    continue

                valid = df[[column, target_column]].dropna()

                if len(valid) < 10:
                    continue

                unique_values = valid[column].nunique()

                if unique_values <= 1 or unique_values > 50:
                    continue

                relationship = pd.crosstab(
                    valid[column],
                    valid[target_column],
                    normalize="index"
                )

                if relationship.empty:
                    continue

                maximum_dominance = relationship.max(axis=1).max()

                if maximum_dominance >= 0.98:

                    suspicious_correlations.append({
                        "feature": column,
                        "relationship_type": "categorical_target_association",
                        "maximum_target_dominance": round(
                            float(maximum_dominance), 4
                        ),
                        "warning": (
                            "Strong categorical-target association. "
                            "Investigate possible leakage."
                        )
                    })

            # 8. Numerical feature-target correlation
            numeric_columns = df.select_dtypes(
                include=["number"]
            ).columns

            if pd.api.types.is_numeric_dtype(target):

                for column in numeric_columns:

                    if column == target_column:
                        continue

                    valid = df[[column, target_column]].dropna()

                    if len(valid) < 10:
                        continue

                    if valid[column].nunique() <= 1:
                        continue

                    correlation = valid[column].corr(
                        valid[target_column]
                    )

                    if pd.notna(correlation) and abs(correlation) >= 0.95:

                        suspicious_correlations.append({
                            "feature": column,
                            "relationship_type": "numeric_target_correlation",
                            "correlation": round(
                                float(correlation), 4
                            ),
                            "warning": (
                                "Strong numerical correlation with target. "
                                "Investigate possible leakage."
                            )
                        })

        if suspicious_correlations:
            warnings.append(
                "Potential target leakage or unusually strong "
                "feature-target associations detected."
            )

        # 9. Classify warning severity

        classified_warnings = []

        for warning in warnings:

            warning_lower = warning.lower()

            if "leakage" in warning_lower:
                severity = "review"

            elif "duplicate" in warning_lower:
                severity = "review"

            elif "constant" in warning_lower:
                severity = "review"

            elif "missing" in warning_lower:
                severity = "info"

            elif "high-cardinality" in warning_lower:
                severity = "info"

            else:
                severity = "info"

            classified_warnings.append({
                "severity": severity,
                "message": warning
            })

        # 10. Final findings
        findings = {
            "status": "completed",
            "dataset_shape": {
                "rows": int(rows),
                "columns": int(columns)
            },
            "missing_values": missing_values,
            "duplicate_rows": duplicate_rows,
            "constant_columns": constant_columns,
            "high_cardinality_columns": high_cardinality_columns,
            "target_analysis": target_analysis,
            "suspicious_correlations": suspicious_correlations,
            "warnings": classified_warnings
        }

        print("\nData Investigation Summary:")

        for warning in warnings:
            print("WARNING:", warning)

        if not warnings:
            print("No investigation warnings detected.")

        return {
            "data_investigation_findings": findings,
            "data_investigation_count": investigation_count
        }

    # BUILD CONDITIONAL LANGGRAPH WORKFLOW

    def build_graph(self):

        workflow = StateGraph(ResearchState)

        # REGISTER EXISTING NODES

        workflow.add_node(
            "profiling",
            self.profile_dataset
        )

        workflow.add_node(
            "detective",
            self.run_detective
        )

        workflow.add_node(
            "statistical",
            self.run_statistical_analysis
        )

        workflow.add_node(
            "anomaly",
            self.run_anomaly_detection
        )

        workflow.add_node(
            "visualization",
            self.run_visualization
        )

        workflow.add_node(
            "hypothesis",
            self.run_hypothesis_generation
        )

        workflow.add_node(
            "skeptic",
            self.run_skeptic
        )

        workflow.add_node(
            "experiment_planner",
            self.run_experiment_planner
        )

        workflow.add_node(
            "feature_engineering",
            self.run_feature_engineering
        )

        workflow.add_node(
            "experiment_critic",
            self.run_experiment_critic
        )

        workflow.add_node(
            "data_investigation",
            self.run_data_investigation
        )

        # REGISTER NEW ML NODES

        workflow.add_node(
            "ml_research",
            self.run_ml_research
        )

        workflow.add_node(
            "model_development",
            self.run_model_development
        )

        workflow.add_node(
            "model_evaluation",
            self.run_model_evaluation
        )

        workflow.add_node(
            "explainability",
            self.run_explainability
        )

        workflow.add_node(
            "experiment_executor",
            self.run_experiment_executor
        )

        workflow.add_node(
            "research_director",
            self.run_research_director
        )

        # INITIAL WORKFLOW

        workflow.set_entry_point("profiling")

        workflow.add_edge(
            "profiling",
            "detective"
        )

        workflow.add_edge(
            "detective",
            "statistical"
        )

        # CONDITIONAL ANOMALY ROUTING

        workflow.add_conditional_edges(

            "statistical",

            self.route_after_statistical,

            {
                "anomaly": "anomaly",
                "visualization": "visualization"
            }

        )

        workflow.add_edge(
            "anomaly",
            "visualization"
        )

        workflow.add_edge(
            "visualization",
            "hypothesis"
        )

        # CONDITIONAL HYPOTHESIS ROUTING

        workflow.add_conditional_edges(

            "hypothesis",

            self.route_after_hypothesis,

            {
                "skeptic": "skeptic",
                "feature_engineering": "feature_engineering"
            }

        )

        workflow.add_edge(
            "skeptic",
            "experiment_planner"
        )

        workflow.add_edge(
            "experiment_planner",
            "feature_engineering"
        )

        

        # CONDITIONAL ML ROUTING

        workflow.add_conditional_edges(

            "feature_engineering",

            self.route_to_ml,

            {
                "ml_research": "ml_research",
                "end": END
            }

        )

        # ML DEVELOPMENT PIPELINE

        workflow.add_edge(
            "ml_research",
            "model_development"
        )

        workflow.add_edge(
            "model_development",
            "experiment_critic"
        )

        workflow.add_edge(
            "experiment_critic",
            "research_director"
        )

        workflow.add_conditional_edges(
            "research_director",
            self.route_after_research_director,
            {
                "execute_experiment": "experiment_executor",
                "final_evaluation": "model_evaluation",
                "investigate_data": "data_investigation"
            }
        )

        workflow.add_edge(
            "data_investigation",
            "research_director"
        )

        workflow.add_edge(
            "experiment_executor",
            "experiment_critic"
        )

        workflow.add_edge(
            "model_evaluation",
            "explainability"
        )

        workflow.add_edge(
            "explainability",
            END
        )

        return workflow.compile()



    # EXECUTE RESEARCH

    def run(
        self,
        dataset_path,
        target_column=None,
        task_type=None,
        max_experiments=1,
        on_event=None,
        max_data_investigations=1
    ):

        previous_experiments = self.experiment_tracker.get_all_experiments(
            dataset_path
        )

        print(
            f"\nPrevious experiments found: {len(previous_experiments)}"
        )

        initial_state = {
            "dataset_path": dataset_path,
            "target_column": target_column,
            "task_type": task_type,
            "experiment_count": 0,
            "max_experiments": max_experiments,
            "experiment_history": [],
            "previous_experiments": previous_experiments,
            "data_investigation_count": 0,
            "max_data_investigations": max_data_investigations
        }

        print("\n" + "=" * 70)
        print("AUTONOMOUS DATA SCIENTIST SWARM")
        print("=" * 70)

        # Store the accumulated workflow state
        result = dict(initial_state)

        # Stream actual LangGraph node updates
        for event in self.graph.stream(
            initial_state,
            stream_mode="updates"
        ):

            for node_name, node_output in event.items():

                if isinstance(node_output, dict):
                    result.update(node_output)

                # Notify frontend when a node completes
                if on_event is not None:
                    on_event(node_name, node_output)

        print("\nRESEARCH WORKFLOW COMPLETED")

        return result


    # ROUTING 1: DECIDE WHETHER ANOMALY DETECTION IS NEEDED

    def route_after_statistical(self, state):

        df = state["df"]

        numerical_columns = df.select_dtypes(
            include="number"
        )

        # Keep only columns with actual variation
        usable_columns = [
            col
            for col in numerical_columns.columns
            if numerical_columns[col].notna().any()
            and numerical_columns[col].nunique(dropna=True) > 1
        ]

        if usable_columns:

            print(
                "\n[Supervisor] Numerical features available."
                " Routing to Anomaly Agent."
            )

            return "anomaly"

        print(
            "\n[Supervisor] No suitable numerical features."
            " Skipping Anomaly Agent."
        )

        return "visualization"


    # ROUTING 2: DECIDE WHETHER HYPOTHESES NEED REVIEW

    def route_after_hypothesis(self, state):

        hypotheses = state.get(
            "hypothesis_findings",
            {}
        ).get(
            "hypotheses",
            []
        )

        if hypotheses:

            print(
                "\n[Supervisor] Research hypotheses found."
                " Routing to Skeptic Agent."
            )

            return "skeptic"

        print(
            "\n[Supervisor] No hypotheses generated."
            " Skipping Skeptic and Experiment Planner."
        )

        return "feature_engineering"

    # ROUTING: SHOULD WE START ML DEVELOPMENT?

    def route_to_ml(self, state):

        target_column = state.get("target_column")

        if not target_column:

            print(
                "\n[Supervisor] No prediction target specified."
                " Skipping ML development."
            )

            return "end"

        if target_column not in state["df"].columns:

            raise ValueError(
                f"Target column '{target_column}' "
                "does not exist in the dataset."
            )

        print(
            "\n[Supervisor] Prediction target specified."
            " Starting ML research."
        )

        return "ml_research"


    # NODE: ML RESEARCH

    def run_ml_research(self, state):

        print("\n[Supervisor] Running ML Research Agent...")

        result, target_information = self.ml_research.research(

            df=state["df"],

            target_column=state["target_column"],

            dataset_profile=state["dataset_profile"],

            feature_findings=state["feature_findings"],

            statistical_findings=state["statistical_findings"]

        )

        findings = result.model_dump()

        print("\n[Supervisor] ML Research completed.")

        print("Recommended problem type:", findings["problem_type"])

        return {

            "ml_research_findings": findings,

            "target_information": target_information

        }


    # NODE: MODEL DEVELOPMENT

    def run_model_development(self, state):

        print("\n[Supervisor] Starting Model Development...")

        research_findings = state["ml_research_findings"]

        # Use an explicitly supplied task type if available.
        # Otherwise use the ML Research Agent's recommendation.

        task_type = state.get("task_type")

        if not task_type:

            task_type = str(
                research_findings["problem_type"]
            ).strip().lower()

        if task_type not in ["classification", "regression"]:

            raise ValueError(
                f"Unsupported ML problem type: {task_type}. "
                "Expected classification or regression."
            )

        self.model_developer = ModelDeveloperAgent(

            target_column=state["target_column"],

            task_type=task_type

        )

        results = self.model_developer.train_models(
            state["df"]
        )

        cv_results = self.model_developer.cross_validate_best_model()

        report = self.model_developer.generate_report()

        model_path = self.model_developer.save_best_model()

        findings = {

            "task_type": task_type,

            "target_column": state["target_column"],

            "best_model": report["best_model"],

            "model_comparison": results,

            "cross_validation": cv_results,

            "training_rows": report["training_rows"],

            "testing_rows": report["testing_rows"],

            "model_path": model_path

        }

        print("\n[Supervisor] Model Development completed.")

        return {

            "model_development_findings": findings

        }


    # NODE: MODEL EVALUATION

    def run_model_evaluation(self, state):

        print("\n[Supervisor] Running Model Evaluation...")

        results = self.model_evaluation.evaluate(
            self.model_developer
        )

        # Convert nested data into JSON-compatible values.

        metrics = results["evaluation_metrics"]

        if "confusion_matrix" in metrics:
            metrics["confusion_matrix"] = np.asarray(
                metrics["confusion_matrix"]
            ).tolist()

        print("\n[Supervisor] Model Evaluation completed.")

        return {

            "model_evaluation_findings": results

        }


    # NODE: EXPLAINABILITY

    def run_explainability(self, state):

        print("\n[Supervisor] Running Explainability Agent...")

        results = self.explainability.analyze(
            self.model_developer
        )

        importance_df = results["permutation_importance"]

        shap_results = results["shap_explanations"]

        # Convert DataFrame into JSON-compatible records.

        findings = {

            "best_model": results["best_model"],

            "permutation_importance":
                importance_df.to_dict(orient="records"),

            "shap_status":
                shap_results["status"],

            "shap_error":
                shap_results.get("error"),

            "visualizations":
                results["visualizations"]

        }

        print("\n[Supervisor] Explainability completed.")

        return {

            "explainability_findings": findings

        }

    # Experiment critic
    def run_experiment_critic(self, state):

        print("\n[Experiment Critic] Reviewing model development results...")

        findings = self.experiment_critic.evaluate(
            state["model_development_findings"]
        )

        print("\nExperiment Critic Decision:")
        print(findings["decision"])

        print("Explanation:", findings["explanation"])
        print("Next action:", findings["next_action"])

        return {
            "experiment_critic_findings": findings
        }

    # Experiment Executer
    def run_experiment_executor(self, state):

        print("\n[Experiment Executor] Starting experiment...")

        director_findings = state.get(
            "research_director_findings", {}
        )

        action = director_findings.get("action")

        # Select experiment strategy
        if action == "hyperparameter_optimization":

            result = self.experiment_executor.execute(
                model_developer=self.model_developer
            )

        elif action == "alternative_model":

            result = self.experiment_executor.try_alternative_models(
                model_developer=self.model_developer
            )

        else:

            raise ValueError(
                f"Unsupported experiment action: {action}"
            )

        # Save experiment to SQLite database
        if result.get("status") == "completed":

            model_name = (
                result.get("model")
                or result.get("selected_model")
                or self.model_developer.best_model_name
                or "Unknown"
            )

            self.experiment_tracker.save_experiment(
                dataset_path=state["dataset_path"],
                model_name=model_name,
                strategy=action,
                result=result
            )

        experiment_count = state.get("experiment_count", 0) + 1

        history = list(state.get("experiment_history", []))
        history.append(result)

        # Update model development findings
        updated_findings = dict(
            state["model_development_findings"]
        )

        comparison = dict(
            updated_findings.get("model_comparison", {})
        )

        if result.get("status") == "completed":

            if action == "hyperparameter_optimization":

                model_name = result["model"]

                comparison[model_name] = {
                    **comparison.get(model_name, {}),
                    "cv_mean": result["best_cv_score"],
                    "cv_std": result["cv_std"],
                    "selection_score": result["best_cv_score"],
                    "scoring_metric": result["scoring_metric"],
                    "tuned": True
                }

            elif action == "alternative_model":

                comparison.update(
                    result.get("model_results", {})
                )

                selected_model = result.get("selected_model")

                if selected_model:

                    comparison[selected_model] = {
                        **comparison.get(selected_model, {}),
                        "cv_mean": result.get("best_cv_score"),
                        "cv_std": result.get("cv_std"),
                        "selection_score": result.get("best_cv_score"),
                        "scoring_metric": result.get("scoring_metric"),
                        "tuned": False
                    }

        updated_findings["model_comparison"] = comparison

        print("\nExperiment status:", result["status"])
        print("Experiment count:", experiment_count)

        return {
            "experiment_count": experiment_count,
            "experiment_history": history,
            "model_development_findings": updated_findings
        }
    # route_after_experiment_critic

    def route_after_experiment_critic(self, state):

        findings = state.get(
            "experiment_critic_findings", {}
        )

        decision = findings.get("decision")

        experiment_count = state.get("experiment_count", 0)

        max_experiments = state.get("max_experiments", 1)

        if (
            decision == "needs_investigation"
            and experiment_count < max_experiments
        ):

            print("\n[Supervisor] Another experiment is required.")

            return "execute_experiment"

        print("\n[Supervisor] Proceeding to final evaluation.")

        return "final_evaluation"

    # Research Director execution method

    def run_research_director(self, state):

        print("\n[Research Director] Deciding next research action...")

        findings = self.research_director.decide(
            critic_findings=state.get(
                "experiment_critic_findings", {}
            ),
            experiment_count=state.get(
                "experiment_count", 0
            ),
            feature_findings=state.get(
                "feature_findings", {}
            ),
            previous_experiments=state.get(
                "previous_experiments", []
            ),
            data_investigation_findings=state.get(
                "data_investigation_findings", {}
            ),
            max_experiments=state.get(
                "max_experiments",
                self.research_director.max_experiments
            )
        )

        print("\nResearch Director Decision:")
        print("Action:", findings["action"])
        print("Reason:", findings["reason"])

        return {
            "research_director_findings": findings
        }

    # route_after_research_director

    def route_after_research_director(self, state):

        findings = state.get(
            "research_director_findings", {}
        )

        action = findings.get("action")

        experiment_count = state.get(
            "experiment_count", 0
        )

        max_experiments = state.get(
            "max_experiments", 1
        )

        # 1. DATA INVESTIGATION

        if action == "investigate_data":

            investigation_count = state.get(
                "data_investigation_count", 0
            )

            max_investigations = state.get(
                "max_data_investigations", 1
            )

            if investigation_count >= max_investigations:

                print(
                    "\n[Supervisor] Data investigation limit reached."
                )

                return "final_evaluation"

            return "investigate_data"

        # 2. STOP DECISION

        if action == "stop":

            print(
                "\n[Supervisor] Research Director requested termination."
            )

            print(
                "Reason:",
                findings.get("reason", "No reason provided.")
            )

            print(
                "Priority:",
                findings.get("priority", "none")
            )

            return "final_evaluation"

        # 3. EXPERIMENT LIMIT

        if experiment_count >= max_experiments:

            print("\n[Supervisor] Experiment budget exhausted.")

            return "final_evaluation"

        # 4. EXPERIMENT EXECUTION

        if action in [
            "hyperparameter_optimization",
            "alternative_model"
        ]:

            print(
                f"\n[Supervisor] Executing strategy: {action}"
            )

            return "execute_experiment"

        # 5. UNKNOWN ACTION

        print(
            f"\n[Supervisor] Unsupported strategy: {action}"
        )

        return "final_evaluation"