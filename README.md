# Autonomous_Data_Scientist

A Multi-Agent AI System for Autonomous Data Analysis, Research & Machine Learning Experimentation

An intelligent multi-agent system designed to automate the data science research workflow. It uses specialized AI agents, LangGraph orchestration, statistical analysis, machine learning, and persistent experiment memory to investigate datasets, generate hypotheses, develop models, and iteratively improve model performance.

The system aims to move beyond traditional automated machine learning by incorporating research-driven reasoning, hypothesis validation, critical evaluation, and autonomous experiment selection.

Key Features:

Multi-Agent Architecture: Specialized agents handle different stages of the data science workflow.

Automated Data Profiling: Identifies dataset structure, data types, missing values, duplicates, and statistical characteristics.

Statistical Analysis: Performs correlation analysis, group comparisons, categorical association analysis, and multiple-testing correction.

Anomaly Detection: Identifies unusual observations and potential data-quality issues.

Hypothesis Generation: Generates research hypotheses based on discovered data patterns.

Skeptic Agent: Challenges hypotheses by identifying potential confounding factors, weak evidence, and unsupported conclusions.

Feature Engineering: Investigates and recommends useful transformations and features.

Autonomous ML Research: Selects suitable machine learning approaches for classification and regression tasks.

Experiment Critic: Evaluates model performance and cross-validation stability.

Research Director: Decides whether to optimize hyperparameters, explore alternative models, investigate data issues, or stop experimentation.

Experiment Memory: Stores historical experiments in SQLite and uses SHA256 dataset fingerprinting.

Interactive Dashboard: Provides a Streamlit interface for uploading datasets and monitoring research workflows.



