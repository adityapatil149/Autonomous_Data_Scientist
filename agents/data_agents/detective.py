import os
import json

from dotenv import load_dotenv
from pydantic import BaseModel, Field
from typing import List

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate


# Load environment variables
load_dotenv()


# 1. Define Agent Output Structure

class DatasetInvestigation(BaseModel):

    dataset_description: str = Field(
        description="What the dataset appears to represent"
    )

    column_interpretations: List[str] = Field(
        description="Interpretation of important dataset columns"
    )

    data_quality_issues: List[str] = Field(
        description="Potential data quality problems"
    )

    interesting_observations: List[str] = Field(
        description="Interesting patterns identified from dataset statistics"
    )

    potential_target_columns: List[str] = Field(
        description="Columns that could potentially be prediction targets"
    )

    possible_ml_tasks: List[str] = Field(
        description="Potential ML problem types"
    )

    recommended_investigations: List[str] = Field(
        description="Recommended next investigations"
    )

    uncertainties: List[str] = Field(
        description="Things that cannot be reliably inferred from available information"
    )


# 2. Data Detective Agent

class DataDetectiveAgent:

    def __init__(self):

        api_key = os.getenv("OPENAI_API_KEY")

        if not api_key:
            raise ValueError(
                "OPENAI_API_KEY not found in environment variables."
            )

        model_name = os.getenv(
            "DETECTIVE_MODEL",
            "gpt-4o-mini"
        )

        self.llm = ChatOpenAI(
            model=model_name,
            temperature=0
        )

        self.structured_llm = self.llm.with_structured_output(
            DatasetInvestigation
        )

        self.prompt = ChatPromptTemplate.from_messages([

            (
                "system",
                """
                You are an expert Data Scientist acting as
                an autonomous Data Detective Agent.

                Your responsibility is to investigate unfamiliar
                tabular datasets.

                You will receive a structured dataset profile
                generated using Python.

                Your tasks:

                1. Understand what the dataset represents.
                2. Interpret important columns.
                3. Identify potential data quality issues.
                4. Identify interesting observations.
                5. Suggest possible target columns.
                6. Identify potential ML problem types.
                7. Recommend further investigations.
                8. Clearly communicate uncertainties.

                IMPORTANT RULES:

                - Never invent statistics.
                - Never assume column meanings without evidence.
                - Do not assume every dataset requires ML.
                - Do not confuse correlation with causation.
                - Distinguish confirmed findings from hypotheses.
                - Do not assume a column is a target merely
                  because it is named 'target' or 'label'.
                - Consider whether columns are identifiers,
                  timestamps, numerical variables or categories.
                - If information is insufficient, explicitly
                  mention the uncertainty.

                You must work with unfamiliar schemas.
                Never assume a particular dataset structure.
                """
            ),

            (
                "human",
                """
                Investigate the following dataset profile.

                DATASET PROFILE:

                {dataset_profile}

                Provide a structured investigation.
                """
            )

        ])

        self.chain = self.prompt | self.structured_llm


    # 3. Investigate Dataset

    def investigate(self, dataset_profile):

        try:

            profile_json = json.dumps(
                dataset_profile,
                indent=2,
                default=str
            )

            result = self.chain.invoke({

                "dataset_profile": profile_json

            })

            return result

        except Exception as e:

            print("Data Detective Error:", str(e))

            raise


    # 4. Display Investigation

    def display_report(self, result):

        print("\n" + "=" * 60)

        print("DATA DETECTIVE INVESTIGATION")

        print("=" * 60)

        print("\nDATASET DESCRIPTION")

        print(result.dataset_description)

        print("\nCOLUMN INTERPRETATIONS")

        for item in result.column_interpretations:
            print("-", item)

        print("\nDATA QUALITY ISSUES")

        for item in result.data_quality_issues:
            print("-", item)

        print("\nINTERESTING OBSERVATIONS")

        for item in result.interesting_observations:
            print("-", item)

        print("\nPOTENTIAL TARGET COLUMNS")

        for item in result.potential_target_columns:
            print("-", item)

        print("\nPOSSIBLE ML TASKS")

        for item in result.possible_ml_tasks:
            print("-", item)

        print("\nRECOMMENDED INVESTIGATIONS")

        for item in result.recommended_investigations:
            print("-", item)

        print("\nUNCERTAINTIES")

        for item in result.uncertainties:
            print("-", item)

        print("\n" + "=" * 60)