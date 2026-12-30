import os
import tempfile
import streamlit as st
import pandas as pd
import time
import json

from orchestration.supervisor import ResearchSupervisor
from memory.experiment_tracker import ExperimentTracker

# PAGE CONFIGURATION

st.set_page_config(
    page_title="Autonomous Data Scientist",
    layout="wide"
)


# APPLICATION HEADER

st.title(" Autonomous Data Scientist Swarm")

st.markdown(
    """
    Your AI-powered data science research team.

    Upload a dataset and let specialized agents investigate,
    analyze, experiment and develop machine learning models.
    """
)

st.divider()


# SIDEBAR CONFIGURATION

st.sidebar.title("Research Configuration")

task_type = st.sidebar.selectbox(
    "Select ML Task",
    ["Automatic", "Classification", "Regression"]
)

max_experiments = st.sidebar.slider(
    "Maximum Experiments",
    min_value=1,
    max_value=5,
    value=3
)


# DATASET UPLOAD

st.header("1. Upload Dataset")

uploaded_file = st.file_uploader(
    "Upload CSV Dataset",
    type=["csv"]
)


if uploaded_file is not None:

    try:

        df = pd.read_csv(uploaded_file)

        if df.empty:
            st.error("The uploaded dataset is empty.")

        elif len(df.columns) == 0:
            st.error("The dataset contains no columns.")

        else:

            st.success("Dataset uploaded successfully!")

            # Dataset statistics

            col1, col2, col3 = st.columns(3)

            col1.metric("Rows", df.shape[0])

            col2.metric("Columns", df.shape[1])

            col3.metric(
                "Missing Values",
                int(df.isnull().sum().sum())
            )

            st.subheader("Dataset Preview")

            st.dataframe(
                df.head(10),
                use_container_width=True
            )

            st.divider()

            # TARGET CONFIGURATION

            st.header("2. Research Configuration")

            if len(df.columns) < 2:

                st.warning(
                    "The dataset must contain at least two columns."
                )

            else:

                target_column = st.selectbox(
                    "Select Target Column",
                    options=df.columns.tolist(),
                    index=len(df.columns) - 1
                )

                st.write("Selected Task:", task_type)

                st.write("Maximum Experiments:", max_experiments)

                st.divider()

                # START AUTONOMOUS RESEARCH

                if st.button(
                    " Start Autonomous Research",
                    use_container_width=True
                ):

                    if df[target_column].isnull().all():

                        st.error(
                            "The selected target column contains only missing values."
                        )

                    else:

                        dataset_path = None

                        try:

                            # Save uploaded CSV temporarily

                            with tempfile.NamedTemporaryFile(
                                mode="wb",
                                suffix=".csv",
                                delete=False
                            ) as temp_file:

                                temp_file.write(
                                    uploaded_file.getvalue()
                                )

                                dataset_path = temp_file.name

                            # Prepare backend arguments

                            selected_target = target_column

                            selected_task = (
                                None if task_type == "Automatic"
                                else task_type.lower()
                            )

                            # Initialize supervisor

                            supervisor = ResearchSupervisor()

                            # Execute autonomous workflow

                            # LIVE EXECUTION DASHBOARD

                            st.header("3. Live Agent Execution")

                            status_box = st.status(
                                "Autonomous research in progress...",
                                expanded=True
                            )

                            completed_agents = []
                            agent_timeline = []

                            workflow_start_time = time.time()

                            def update_dashboard(node_name, node_output):

                                completed_agents.append(node_name)

                                current_time = time.time()

                                elapsed_time = round(
                                    current_time - workflow_start_time,
                                    2
                                )

                                # Record individual node execution information
                                agent_timeline.append({
                                    "Sequence": len(completed_agents),
                                    "Agent / Node": node_name.replace("_", " ").title(),
                                    "Elapsed Time (seconds)": elapsed_time,
                                    "Status": "Completed"
                                })

                                status_box.write(
                                    f" Completed: {node_name.replace('_', ' ').title()}"
                                )

                                status_box.write(
                                    f"Total completed nodes: {len(completed_agents)}"
                                )


                            try:

                                results = supervisor.run(
                                    dataset_path=dataset_path,
                                    target_column=selected_target,
                                    task_type=selected_task,
                                    max_experiments=max_experiments,
                                    on_event=update_dashboard
                                )

                                status_box.update(
                                    label="Research workflow completed!",
                                    state="complete",
                                    expanded=False
                                )

                            except Exception:

                                status_box.update(
                                    label="Research workflow failed.",
                                    state="error",
                                    expanded=True
                                )

                                raise

                            st.success(
                                "Autonomous research workflow completed!"
                            )

                            # AGENT EXECUTION TIMELINE

                            st.header("3. Agent Execution Timeline")

                            if agent_timeline:

                                timeline_df = pd.DataFrame(agent_timeline)

                                st.subheader("Execution Sequence")

                                st.dataframe(
                                    timeline_df,
                                    use_container_width=True,
                                    hide_index=True
                                )

                                # AGENT PERFORMANCE SUMMARY

                                st.subheader("Agent Performance Summary")

                                if not timeline_df.empty:

                                    performance_df = timeline_df[
                                        ["Agent / Node", "Elapsed Time (seconds)", "Status"]
                                    ].copy()

                                    st.dataframe(
                                        performance_df,
                                        use_container_width=True,
                                        hide_index=True
                                    )

                                    st.subheader("Execution Time Trend")

                                    chart_df = timeline_df[
                                        ["Agent / Node", "Elapsed Time (seconds)"]
                                    ]

                                    st.line_chart(
                                        chart_df.set_index("Agent / Node")
                                    )

                                st.subheader("Agent Execution Order")

                                execution_order = [
                                    item["Agent / Node"]
                                    for item in agent_timeline
                                ]

                                st.write(
                                    " ➜ ".join(execution_order)
                                )

                                total_time = round(
                                    time.time() - workflow_start_time,
                                    2
                                )

                                col1, col2 = st.columns(2)

                                col1.metric(
                                    "Completed Nodes",
                                    len(agent_timeline)
                                )

                                col2.metric(
                                    "Total Execution Time",
                                    f"{total_time} seconds"
                                )

                            else:

                                st.info("No agent execution events were recorded.")

                            # DISPLAY RESULTS

                            st.header("3. Research Results")

                            # MODEL PERFORMANCE DASHBOARD

                            model_findings = results.get(
                                "model_development_findings",
                                {}
                            )

                            if model_findings:

                                st.subheader("🏆 Model Performance")

                                # Basic information

                                col1, col2, col3 = st.columns(3)

                                col1.metric(
                                    "Best Model",
                                    model_findings.get("best_model", "N/A")
                                )

                                col2.metric(
                                    "ML Task",
                                    model_findings.get("task_type", "N/A").title()
                                )

                                col3.metric(
                                    "Target Column",
                                    model_findings.get("target_column", "N/A")
                                )

                                st.divider()

                                # Cross-validation results

                                cv_results = model_findings.get(
                                    "cross_validation",
                                    {}
                                )

                                if cv_results:

                                    st.subheader("Cross-Validation Performance")

                                    cv_col1, cv_col2, cv_col3 = st.columns(3)

                                    cv_col1.metric(
                                        "Scoring Metric",
                                        cv_results.get("scoring_metric", "N/A")
                                    )

                                    cv_col2.metric(
                                        "Mean CV Score",
                                        f"{cv_results.get('mean_score', 0):.4f}"
                                    )

                                    cv_col3.metric(
                                        "Standard Deviation",
                                        f"{cv_results.get('standard_deviation', 0):.4f}"
                                    )

                                    scores = cv_results.get("scores", [])

                                    if scores:

                                        cv_df = pd.DataFrame({
                                            "Fold": [
                                                f"Fold {i + 1}"
                                                for i in range(len(scores))
                                            ],
                                            "Score": scores
                                        })

                                        st.bar_chart(
                                            cv_df.set_index("Fold")
                                        )

                                st.divider()

                                # Model comparison

                                st.subheader("Model Comparison")

                                model_comparison = model_findings.get(
                                    "model_comparison",
                                    {}
                                )

                                if model_comparison:

                                    comparison_rows = []

                                    for model_name, model_result in model_comparison.items():

                                        row = {
                                            "Model": model_name,
                                            "Selection Score": model_result.get(
                                                "selection_score"
                                            )
                                        }

                                        row.update(
                                            model_result.get("metrics", {})
                                        )

                                        comparison_rows.append(row)

                                    comparison_df = pd.DataFrame(comparison_rows)

                                    st.dataframe(
                                        comparison_df,
                                        use_container_width=True,
                                        hide_index=True
                                    )

                                    # Visual comparison

                                    if "Selection Score" in comparison_df.columns:

                                        chart_df = comparison_df[
                                            ["Model", "Selection Score"]
                                        ].dropna()

                                        if not chart_df.empty:

                                            st.subheader("Model Score Comparison")

                                            st.bar_chart(
                                                chart_df.set_index("Model")
                                            )

                                st.divider()

                                # Dataset split information

                                st.subheader("Training Information")

                                info_col1, info_col2 = st.columns(2)

                                info_col1.metric(
                                    "Training Rows",
                                    model_findings.get("training_rows", 0)
                                )

                                info_col2.metric(
                                    "Testing Rows",
                                    model_findings.get("testing_rows", 0)
                                )

                            else:

                                st.info(
                                    "Model development results are not available. "
                                    "The workflow may have skipped ML development."
                                )

                            if not isinstance(results, dict):

                                st.warning(
                                    "The workflow returned an unexpected result format."
                                )

                            else:

                                result_sections = {
                                    "dataset_profile": "Dataset Profile",
                                    "detective_findings": "Data Detective",
                                    "statistical_findings": "Statistical Analysis",
                                    "anomaly_findings": "Anomaly Detection",
                                    "visualization_findings": "Visualization",
                                    "hypothesis_findings": "Hypothesis Generation",
                                    "skeptic_findings": "Skeptic Analysis",
                                    "experiment_plan": "Experiment Plan",
                                    "feature_findings": "Feature Engineering",
                                    "data_investigation_findings": "Data Investigation",
                                    "ml_research_findings": "ML Research",
                                    "model_development_findings": "Model Development",
                                    "experiment_critic_findings": "Experiment Critic",
                                    "research_director_findings": "Research Director",
                                    "model_evaluation_findings": "Model Evaluation",
                                    "explainability_findings": "Explainability"
                                }

                                for key, title in result_sections.items():

                                    findings = results.get(key)

                                    if findings:

                                        with st.expander(title):

                                            st.json(
                                                findings,
                                                expanded=False
                                            )

                                st.success(
                                    "Research results displayed."
                                )

                                # EXPERIMENT HISTORY DASHBOARD

                                st.divider()

                                st.header("4. Experiment History")

                                try:

                                    tracker = ExperimentTracker()

                                    experiment_history = tracker.get_all_experiments(
                                        dataset_path=dataset_path
                                    )

                                    if experiment_history:

                                        history_df = pd.DataFrame(experiment_history)

                                        # Select useful columns for the main dashboard
                                        display_columns = [
                                            "experiment_id",
                                            "model_name",
                                            "strategy",
                                            "experiment_status",
                                            "cv_score",
                                            "scoring_metric",
                                            "created_at"
                                        ]

                                        available_columns = [
                                            column
                                            for column in display_columns
                                            if column in history_df.columns
                                        ]

                                        st.subheader("Previous Experiments")

                                        st.dataframe(
                                            history_df[available_columns],
                                            use_container_width=True,
                                            hide_index=True
                                        )

                                        # Summary metrics
                                        total_experiments = len(history_df)

                                        completed_experiments = (
                                            history_df["experiment_status"] == "completed"
                                        ).sum()

                                        col1, col2, col3 = st.columns(3)

                                        col1.metric(
                                            "Total Experiments",
                                            total_experiments
                                        )

                                        col2.metric(
                                            "Completed Experiments",
                                            int(completed_experiments)
                                        )

                                        col3.metric(
                                            "Failed Experiments",
                                            int(
                                                (
                                                    history_df["experiment_status"] == "failed"
                                                ).sum()
                                            )
                                        )

                                        # Detailed experiment inspection
                                        st.subheader("Experiment Details")

                                        for index, experiment in enumerate(experiment_history):

                                            experiment_label = (
                                                f"{experiment.get('model_name', 'Unknown Model')} "
                                                f"| {experiment.get('strategy', 'Unknown Strategy')} "
                                                f"| {experiment.get('created_at', 'Unknown Date')}"
                                            )

                                            with st.expander(experiment_label):

                                                st.write(
                                                    "**Experiment ID:**",
                                                    experiment.get("experiment_id")
                                                )

                                                st.write(
                                                    "**Status:**",
                                                    experiment.get("experiment_status")
                                                )

                                                st.write(
                                                    "**CV Score:**",
                                                    experiment.get("cv_score")
                                                )

                                                st.write(
                                                    "**Scoring Metric:**",
                                                    experiment.get("scoring_metric")
                                                )

                                                st.write("**Configuration:**")

                                                try:
                                                    configuration = json.loads(
                                                        experiment.get("configuration") or "{}"
                                                    )
                                                    st.json(configuration)

                                                except (json.JSONDecodeError, TypeError):
                                                    st.write(
                                                        experiment.get("configuration")
                                                    )

                                    else:

                                        st.info(
                                            "No previous experiments found for this dataset. "
                                            "Run the autonomous research workflow to generate "
                                            "experiment history."
                                        )

                                except Exception as e:

                                    st.error(
                                        f"Unable to load experiment history: {str(e)}"
                                    )



                        except Exception as error:

                            st.error(
                                f"Research workflow failed: {error}"
                            )

                            st.exception(error)

                        finally:

                            # Remove temporary dataset

                            if (
                                dataset_path
                                and os.path.exists(dataset_path)
                            ):

                                os.remove(dataset_path)

    except Exception as error:

        st.error(
            f"Dataset loading failed: {error}"
        )

        st.exception(error)

else:

    st.info("Upload a CSV dataset to begin.")