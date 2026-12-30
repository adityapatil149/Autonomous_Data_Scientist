# Autonomous_Data_Scientist

### A Multi-Agent AI System for Autonomous Data Analysis, Research & Machine Learning Experimentation

An intelligent multi-agent system designed to automate the data science research workflow. It uses specialized AI agents, LangGraph orchestration, statistical analysis, machine learning, and persistent experiment memory to investigate datasets, generate hypotheses, develop models, and iteratively improve model performance.

The system aims to move beyond traditional automated machine learning by incorporating research-driven reasoning, hypothesis validation, critical evaluation, and autonomous experiment selection.

---

## Key Features

- **Multi-Agent Architecture:** Specialized agents handle different stages of the data science workflow.
- **Automated Data Profiling:** Identifies dataset structure, data types, missing values, duplicates, and statistical characteristics.
- **Statistical Analysis:** Performs correlation analysis, group comparisons, categorical association analysis, and multiple-testing correction.
- **Anomaly Detection:** Identifies unusual observations and potential data-quality issues.
- **Hypothesis Generation:** Generates research hypotheses based on discovered data patterns.
- **Skeptic Agent:** Challenges hypotheses by identifying potential confounding factors, weak evidence, and unsupported conclusions.
- **Feature Engineering:** Investigates and recommends useful transformations and features.
- **Autonomous ML Research:** Selects suitable machine learning approaches for classification and regression tasks.
- **Experiment Critic:** Evaluates model performance and cross-validation stability.
- **Research Director:** Decides whether to optimize hyperparameters, explore alternative models, investigate data issues, or stop experimentation.
- **Experiment Memory:** Stores historical experiments in SQLite and uses SHA256 dataset fingerprinting.
- **Interactive Dashboard:** Provides a Streamlit interface for uploading datasets and monitoring research workflows.

---

## Multi-Agent Architecture

The system consists of specialized agents coordinated through LangGraph.

| Agent | Responsibility |
|---|---|
| Data Detective | Examines dataset structure and quality |
| Statistical Agent | Performs statistical analysis |
| Anomaly Agent | Detects unusual observations |
| Visualization Agent | Identifies and visualizes patterns |
| Hypothesis Agent | Generates testable hypotheses |
| Skeptic Agent | Challenges hypotheses and evaluates evidence |
| Experiment Planner | Converts hypotheses into experiments |
| Feature Engineering Agent | Investigates useful features |
| Data Investigation Agent | Examines data-quality concerns |
| ML Research Agent | Recommends suitable ML approaches |
| Model Developer | Trains and compares ML models |
| Experiment Critic | Evaluates model performance and stability |
| Research Director | Selects the next research action |
| Experiment Executor | Executes model optimization and alternative-model experiments |
| Model Evaluation Agent | Evaluates the selected model |
| Explainability Agent | Explains model predictions and feature contributions |

---

## Workflow

```text
              CSV Dataset
                   |
                   v
             Data Profiling
                   |
                   v
              Data Detective
                   |
                   v
           Statistical Analysis
                   |
                   v
            Anomaly Detection
                   |
                   v
             Visualization
                   |
                   v
          Hypothesis Generation
                   |
                   v
              Skeptic Agent
                   |
                   v
           Experiment Planning
                   |
                   v
           Feature Engineering
                   |
                   v
              ML Research
                   |
                   v
            Model Development
                   |
                   v
            Experiment Critic
                   |
                   v
            Research Director
                   |
          +--------+---------+
          |        |         |
          v        v         v
       Optimize  Alternative Investigate
       Model     Model       Data
          |        |         |
          +--------+---------+
                   |
                   v
            Experiment Critic
                   |
                   v
           Final Model Evaluation
                   |
                   v
             Explainability
                   |
                   v
              Final Results
```
---

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Agent Orchestration | LangGraph |
| LLM Integration | LangChain, OpenAI API |
| Machine Learning | Scikit-learn |
| Data Processing | Pandas, NumPy |
| Statistical Analysis | SciPy, Statsmodels |
| Model Explainability | SHAP |
| Experiment Tracking | SQLite |
| Dashboard | Streamlit |
| Testing | Pytest |

---

## Autonomous Experimentation

One of the central components is the Research Director.

It evaluates experiment results and determines the next action.

Possible decisions include:

| Decision | Description |
|---|---|
| `hyperparameter_optimization` | Improve the current model through parameter tuning |
| `alternative_model` | Explore another machine learning algorithm |
| `investigate_data` | Investigate potential data-quality or feature-related issues |
| `stop` | Stop experimentation when further improvement is not justified |

### Experiment Memory

The system uses SQLite to maintain experiment history.

SHA256 fingerprinting identifies datasets based on file content, helping distinguish different datasets and retrieve relevant historical experiments.

Stored information includes:

- Experiment ID
- Dataset fingerprint
- Model name
- Experiment strategy
- Cross-validation score
- Cross-validation standard deviation
- Model configuration
- Experiment findings
- Execution status
- Creation timestamp

---

## Interactive Streamlit Dashboard

The project includes an interactive web application built using **Streamlit**, allowing users to interact with the Autonomous Data Scientist without writing Python code.

The dashboard acts as the user interface between the uploaded dataset and the LangGraph-powered multi-agent research workflow.

### Dashboard Capabilities

- **Dataset Upload:** Upload CSV datasets directly through the interface.
- **Task Selection:** Select Automatic, Classification, or Regression task modes.
- **Experiment Configuration:** Configure the maximum number of autonomous experiments.
- **Workflow Execution:** Trigger the multi-agent research workflow through the Streamlit interface.
- **Research Progress:** Display workflow execution events and agent findings.
- **Model Performance:** Review model comparison results, cross-validation scores, and stability metrics.
- **Experiment History:** Retrieve previously executed experiments from SQLite.
- **Research Results:** Access statistical findings, generated hypotheses, data investigation results, and model evaluation outputs.

---

## Project Objectives

The project explores how agentic AI can improve traditional data science workflows through:

1. Collaborative specialized agents.
2. Research-driven hypothesis generation.
3. Evidence-based statistical investigation.
4. Autonomous machine learning experimentation.
5. Historical experiment tracking.
6. Iterative decision-making using shared state.
7. Explainable machine learning results.

---
