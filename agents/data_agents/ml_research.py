import os
import json

import pandas as pd

from typing import List

from dotenv import load_dotenv
from pydantic import BaseModel, Field

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate


load_dotenv()


# Structured ML research recommendations
class MLResearchReport(BaseModel):

    problem_type: str = Field(
        description="Classification, regression, clustering, or other ML task"
    )

    problem_explanation: str = Field(
        description="Why this problem type is appropriate"
    )

    baseline_models: List[str] = Field(
        description="Simple models that should be tested first"
    )

    advanced_models: List[str] = Field(
        description="More advanced candidate algorithms"
    )

    preprocessing_recommendations: List[str] = Field(
        description="Recommended preprocessing operations"
    )

    feature_selection_recommendations: List[str] = Field(
        description="Recommended feature selection strategies"
    )

    validation_strategy: List[str] = Field(
        description="Recommended model validation approaches"
    )

    evaluation_metrics: List[str] = Field(
        description="Recommended evaluation metrics and why they matter"
    )

    class_imbalance_strategy: List[str] = Field(
        description="Recommended approaches for class imbalance"
    )

    hyperparameter_optimization: List[str] = Field(
        description="Recommended hyperparameter optimization approaches"
    )

    potential_risks: List[str] = Field(
        description="Potential ML development risks"
    )

    recommended_experiment_order: List[str] = Field(
        description="Recommended order for ML experiments"
    )


class MLResearchAgent:

    def __init__(self):

        api_key = os.getenv("OPENAI_API_KEY")

        if not api_key:
            raise ValueError(
                "OPENAI_API_KEY not found in environment variables."
            )

        model_name = os.getenv(
            "ML_RESEARCH_MODEL",
            "gpt-4o-mini"
        )

        self.llm = ChatOpenAI(
            model=model_name,
            temperature=0
        )

        self.structured_llm = self.llm.with_structured_output(
            MLResearchReport
        )

        self.prompt = ChatPromptTemplate.from_messages([

            (
                "system",
                """
                You are an experienced Machine Learning Research Scientist.

                Your responsibility is to design an appropriate
                machine learning experimentation strategy.

                You will receive:

                1. Dataset information.
                2. A user-selected prediction target.
                3. Target variable statistics.
                4. Feature engineering findings.
                5. Statistical investigation results.

                Your responsibilities:

                - Identify the ML problem type.
                - Recommend baseline algorithms.
                - Recommend advanced algorithms.
                - Suggest preprocessing strategies.
                - Recommend feature selection techniques.
                - Design validation strategies.
                - Select appropriate evaluation metrics.
                - Address class imbalance.
                - Recommend hyperparameter optimization.
                - Identify possible ML risks.
                - Design an experiment sequence.

                IMPORTANT RULES:

                - Never invent dataset columns or statistics.
                - Never assume every dataset needs ML.
                - Respect the user-selected target column.
                - Do not assume a target is suitable without examining it.
                - Distinguish classification from regression.
                - Consider the number of observations and features.
                - Consider class imbalance.
                - Consider categorical and numerical variables.
                - Consider high-cardinality features.
                - Consider possible data leakage.
                - Do not recommend accuracy as the only metric.
                - Do not recommend SMOTE or resampling before
                  splitting the data.
                - Recommend preprocessing inside a training pipeline.
                - Do not claim that a model has been trained.
                - Prefer simple baseline models before complex models.
                - Explain why algorithms are appropriate.

                For time-dependent datasets, consider time-based
                validation rather than random splitting.

                For classification, consider stratified validation
                where appropriate.

                Your output must be a research strategy,
                not fabricated model results.
                """
            ),

            (
                "human",
                """
                Design an ML experimentation strategy.

                DATASET PROFILE:
                {dataset_profile}

                TARGET COLUMN:
                {target_column}

                TARGET INFORMATION:
                {target_information}

                FEATURE ENGINEERING FINDINGS:
                {feature_findings}

                STATISTICAL FINDINGS:
                {statistical_findings}

                Generate a structured ML research report.
                """
            )

        ])

        self.chain = self.prompt | self.structured_llm

    # Calculate target information using Python
    def analyze_target(self, df, target_column):

        if target_column not in df.columns:

            raise ValueError(
                f"Target column '{target_column}' not found."
            )

        target = df[target_column]

        non_missing = target.dropna()

        unique_count = int(non_missing.nunique())

        information = {

            "target_column": target_column,

            "data_type": str(target.dtype),

            "total_rows": len(target),

            "missing_values": int(target.isna().sum()),

            "unique_values": unique_count,

            "unique_value_examples": [
                str(value)
                for value in non_missing.unique()[:20]
            ]

        }

        # Classification candidate information
        if (
            target.dtype == "object"
            or target.dtype.name == "category"
            or target.dtype == "bool"
        ):

            information["value_distribution"] = (
                target.value_counts(
                    dropna=False
                ).to_dict()
            )

            information["potential_task"] = (
                "Classification candidate"
            )

        # Numerical target information
        elif pd.api.types.is_numeric_dtype(target):

            information["value_distribution"] = (
                target.value_counts(
                    dropna=False
                ).head(20).to_dict()
            )

            information["target_statistics"] = (
                target.describe().to_dict()
            )

            information["potential_task"] = (
                "Numerical target: regression or classification "
                "depending on its meaning and cardinality"
            )

        else:

            information["potential_task"] = (
                "Requires further investigation"
            )

        if unique_count <= 1:

            information["warning"] = (
                "Target has one or zero distinct non-missing values. "
                "It is unsuitable for ordinary supervised prediction."
            )

        return information

    # Generate research recommendations
    def research(
        self,
        df,
        target_column,
        dataset_profile,
        feature_findings,
        statistical_findings
    ):

        target_information = self.analyze_target(
            df,
            target_column
        )

        if target_information["unique_values"] <= 1:

            raise ValueError(
                "Target column must contain at least two "
                "distinct non-missing values."
            )

        input_data = {

            "dataset_profile": dataset_profile,

            "target_column": target_column,

            "target_information": target_information,

            "feature_findings": feature_findings,

            "statistical_findings": statistical_findings

        }

        serialized_data = {

            key: json.dumps(
                value,
                indent=2,
                default=str
            )

            for key, value in input_data.items()

        }

        result = self.chain.invoke(
            serialized_data
        )

        return result, target_information

    # Display recommendations
    def display_report(self, report, target_information):

        print("\n" + "=" * 70)

        print("ML RESEARCH REPORT")

        print("=" * 70)

        print("\nTarget Information:")

        print(
            json.dumps(
                target_information,
                indent=4,
                default=str
            )
        )

        print("\nProblem Type:")
        print(report.problem_type)

        print("\nProblem Explanation:")
        print(report.problem_explanation)

        sections = {

            "BASELINE MODELS":
                report.baseline_models,

            "ADVANCED MODELS":
                report.advanced_models,

            "PREPROCESSING":
                report.preprocessing_recommendations,

            "FEATURE SELECTION":
                report.feature_selection_recommendations,

            "VALIDATION STRATEGY":
                report.validation_strategy,

            "EVALUATION METRICS":
                report.evaluation_metrics,

            "CLASS IMBALANCE":
                report.class_imbalance_strategy,

            "HYPERPARAMETER OPTIMIZATION":
                report.hyperparameter_optimization,

            "POTENTIAL RISKS":
                report.potential_risks,

            "RECOMMENDED EXPERIMENT ORDER":
                report.recommended_experiment_order

        }

        for title, items in sections.items():

            print("\n" + "=" * 70)

            print(title)

            print("=" * 70)

            for item in items:

                print("-", item)