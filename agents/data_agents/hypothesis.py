import os
import json

from typing import List

from dotenv import load_dotenv
from pydantic import BaseModel, Field

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate


load_dotenv()


# Structure of an individual hypothesis
class ResearchHypothesis(BaseModel):

    hypothesis: str = Field(
        description="A clear, testable research hypothesis"
    )

    supporting_evidence: List[str] = Field(
        description="Existing findings that support investigating this hypothesis"
    )

    variables_involved: List[str] = Field(
        description="Dataset columns involved in the hypothesis"
    )

    expected_relationship: str = Field(
        description="Expected direction or nature of the relationship"
    )

    statistical_test: str = Field(
        description="Suggested statistical test or analysis method"
    )

    alternative_explanation: List[str] = Field(
        description="Other possible explanations or confounding factors"
    )

    investigation_priority: str = Field(
        description="High, Medium, or Low"
    )


# Complete hypothesis report
class HypothesisReport(BaseModel):

    hypotheses: List[ResearchHypothesis] = Field(
        description="List of testable research hypotheses"
    )

    research_gaps: List[str] = Field(
        description="Important questions that existing findings cannot answer"
    )

    recommended_next_steps: List[str] = Field(
        description="Recommended experiments or investigations"
    )


class HypothesisAgent:

    def __init__(self):

        api_key = os.getenv("OPENAI_API_KEY")

        if not api_key:
            raise ValueError(
                "OPENAI_API_KEY not found in environment variables."
            )

        model_name = os.getenv(
            "HYPOTHESIS_MODEL",
            "gpt-4o-mini"
        )

        self.llm = ChatOpenAI(
            model=model_name,
            temperature=0
        )

        self.structured_llm = self.llm.with_structured_output(
            HypothesisReport
        )

        self.prompt = ChatPromptTemplate.from_messages([

            (
                "system",
                """
                You are an expert Data Scientist and Research Scientist.

                You are responsible for generating testable research
                hypotheses from dataset investigation results.

                You will receive findings from multiple data analysis
                components.

                Your responsibilities:

                1. Identify interesting patterns.
                2. Generate meaningful, testable hypotheses.
                3. Identify the variables involved.
                4. Identify evidence supporting each hypothesis.
                5. Suggest suitable statistical tests.
                6. Identify alternative explanations.
                7. Prioritize hypotheses for further investigation.
                8. Identify unanswered research questions.

                IMPORTANT RULES:

                - Never invent findings or statistics.
                - Use only the evidence provided.
                - Every hypothesis must be testable.
                - Distinguish observations from explanations.
                - Correlation does not establish causation.
                - Do not claim causation from observational data.
                - Do not generate hypotheses using nonexistent columns.
                - Consider possible confounding variables.
                - Avoid repeating the same hypothesis in different words.
                - Do not assume every dataset requires machine learning.
                - If evidence is insufficient, explicitly state that.
                - Statistical significance alone does not establish
                  practical importance.

                Generate hypotheses that can be investigated
                through actual experiments or statistical tests.
                """
            ),

            (
                "human",
                """
                Generate research hypotheses using the following
                investigation results.

                DATASET PROFILE:
                {dataset_profile}

                DATA DETECTIVE FINDINGS:
                {detective_findings}

                STATISTICAL FINDINGS:
                {statistical_findings}

                ANOMALY FINDINGS:
                {anomaly_findings}

                VISUALIZATION INFORMATION:
                {visualization_findings}

                Generate a structured hypothesis report.
                """
            )

        ])

        self.chain = self.prompt | self.structured_llm

    def generate_hypotheses(
        self,
        dataset_profile,
        detective_findings,
        statistical_findings,
        anomaly_findings,
        visualization_findings
    ):

        try:

            input_data = {

                "dataset_profile": dataset_profile,

                "detective_findings": detective_findings,

                "statistical_findings": statistical_findings,

                "anomaly_findings": anomaly_findings,

                "visualization_findings": visualization_findings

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

            return result

        except Exception as e:

            print("Hypothesis Agent Error:", str(e))

            raise

    def display_report(self, report):

        print("\n" + "=" * 70)

        print("HYPOTHESIS GENERATION REPORT")

        print("=" * 70)

        for index, hypothesis in enumerate(
            report.hypotheses,
            start=1
        ):

            print(f"\nHYPOTHESIS {index}")

            print("-" * 70)

            print("\nHypothesis:")
            print(hypothesis.hypothesis)

            print("\nSupporting Evidence:")

            for evidence in hypothesis.supporting_evidence:
                print("-", evidence)

            print("\nVariables:")

            for variable in hypothesis.variables_involved:
                print("-", variable)

            print("\nExpected Relationship:")
            print(hypothesis.expected_relationship)

            print("\nSuggested Statistical Test:")
            print(hypothesis.statistical_test)

            print("\nAlternative Explanations:")

            for explanation in hypothesis.alternative_explanation:
                print("-", explanation)

            print("\nPriority:")
            print(hypothesis.investigation_priority)

        print("\n" + "=" * 70)

        print("RESEARCH GAPS")

        print("=" * 70)

        for gap in report.research_gaps:
            print("-", gap)

        print("\n" + "=" * 70)

        print("RECOMMENDED NEXT STEPS")

        print("=" * 70)

        for step in report.recommended_next_steps:
            print("-", step)