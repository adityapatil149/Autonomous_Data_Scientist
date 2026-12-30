import os
import json

from typing import List

from dotenv import load_dotenv
from pydantic import BaseModel, Field

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate


load_dotenv()


class ExperimentPlan(BaseModel):

    experiment_name: str = Field(
        description="A short name for the experiment"
    )

    research_question: str = Field(
        description="The research question being investigated"
    )

    hypothesis: str = Field(
        description="The hypothesis being tested"
    )

    null_hypothesis: str = Field(
        description="The null hypothesis"
    )

    alternative_hypothesis: str = Field(
        description="The alternative hypothesis"
    )

    independent_variables: List[str] = Field(
        description="Independent or explanatory variables"
    )

    dependent_variables: List[str] = Field(
        description="Dependent or outcome variables"
    )

    control_variables: List[str] = Field(
        description="Potential confounding variables to control or investigate"
    )

    statistical_methods: List[str] = Field(
        description="Recommended statistical tests and analysis methods"
    )

    evaluation_metrics: List[str] = Field(
        description="Metrics used to evaluate the experiment"
    )

    validation_checks: List[str] = Field(
        description="Checks required before trusting the result"
    )

    acceptance_criteria: List[str] = Field(
        description="Conditions under which evidence would support the hypothesis"
    )

    rejection_criteria: List[str] = Field(
        description="Conditions under which evidence would contradict the hypothesis"
    )

    limitations: List[str] = Field(
        description="Limitations of the proposed experiment"
    )

    priority: str = Field(
        description="High, Medium, or Low"
    )


class ExperimentPlannerReport(BaseModel):

    experiments: List[ExperimentPlan] = Field(
        description="Proposed experiments for investigating hypotheses"
    )

    execution_order: List[str] = Field(
        description="Recommended order for executing experiments"
    )

    overall_recommendations: List[str] = Field(
        description="Recommendations for the research process"
    )


class ExperimentPlannerAgent:

    def __init__(self):

        api_key = os.getenv("OPENAI_API_KEY")

        if not api_key:
            raise ValueError(
                "OPENAI_API_KEY not found in environment variables."
            )

        model_name = os.getenv(
            "EXPERIMENT_MODEL",
            "gpt-4o-mini"
        )

        self.llm = ChatOpenAI(
            model=model_name,
            temperature=0
        )

        self.structured_llm = self.llm.with_structured_output(
            ExperimentPlannerReport
        )

        self.prompt = ChatPromptTemplate.from_messages([

            (
                "system",
                """
                You are an expert experimental scientist and
                statistical research planner.

                Your responsibility is to convert research hypotheses
                into rigorous, testable experiment plans.

                You will receive:

                1. Dataset information.
                2. Statistical findings.
                3. Research hypotheses.
                4. Skeptic Agent critiques.

                Your responsibilities:

                - Formulate research questions.
                - Define null and alternative hypotheses.
                - Identify independent and dependent variables.
                - Identify possible confounders.
                - Recommend appropriate statistical methods.
                - Define evaluation metrics.
                - Establish validation checks.
                - Define evidence-based acceptance and rejection criteria.
                - Prioritize experiments.

                IMPORTANT RULES:

                - Never invent dataset columns.
                - Never invent experimental results.
                - Do not claim experiments have been executed.
                - Select tests according to variable types and assumptions.
                - Distinguish association from causation.
                - Consider sample size and missing data.
                - Consider multiple hypothesis testing.
                - Do not assume statistical significance alone proves importance.
                - If the dataset does not support an experiment,
                  explicitly identify the limitation.
                - Avoid suggesting causal conclusions from observational data.

                For acceptance and rejection criteria, distinguish
                statistical evidence from practical significance.

                Your output must contain proposed experiments,
                not fabricated results.
                """
            ),

            (
                "human",
                """
                Create an experiment plan using the following information.

                DATASET PROFILE:
                {dataset_profile}

                STATISTICAL FINDINGS:
                {statistical_findings}

                HYPOTHESIS FINDINGS:
                {hypothesis_findings}

                SKEPTIC REVIEW:
                {skeptic_findings}

                Generate a structured experiment plan.
                """
            )

        ])

        self.chain = self.prompt | self.structured_llm

    def create_experiment_plan(
        self,
        dataset_profile,
        statistical_findings,
        hypothesis_findings,
        skeptic_findings
    ):

        try:

            input_data = {

                "dataset_profile": dataset_profile,

                "statistical_findings": statistical_findings,

                "hypothesis_findings": hypothesis_findings,

                "skeptic_findings": skeptic_findings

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

            print("Experiment Planner Error:", str(e))

            raise

    def display_report(self, report):

        print("\n" + "=" * 70)

        print("EXPERIMENT PLANNER REPORT")

        print("=" * 70)

        for index, experiment in enumerate(
            report.experiments,
            start=1
        ):

            print(f"\nEXPERIMENT {index}")

            print("-" * 70)

            print("\nName:")
            print(experiment.experiment_name)

            print("\nResearch Question:")
            print(experiment.research_question)

            print("\nHypothesis:")
            print(experiment.hypothesis)

            print("\nNull Hypothesis:")
            print(experiment.null_hypothesis)

            print("\nAlternative Hypothesis:")
            print(experiment.alternative_hypothesis)

            print("\nIndependent Variables:")
            for variable in experiment.independent_variables:
                print("-", variable)

            print("\nDependent Variables:")
            for variable in experiment.dependent_variables:
                print("-", variable)

            print("\nControl Variables:")
            for variable in experiment.control_variables:
                print("-", variable)

            print("\nStatistical Methods:")
            for method in experiment.statistical_methods:
                print("-", method)

            print("\nEvaluation Metrics:")
            for metric in experiment.evaluation_metrics:
                print("-", metric)

            print("\nValidation Checks:")
            for check in experiment.validation_checks:
                print("-", check)

            print("\nAcceptance Criteria:")
            for criterion in experiment.acceptance_criteria:
                print("-", criterion)

            print("\nRejection Criteria:")
            for criterion in experiment.rejection_criteria:
                print("-", criterion)

            print("\nLimitations:")
            for limitation in experiment.limitations:
                print("-", limitation)

            print("\nPriority:")
            print(experiment.priority)

        print("\n" + "=" * 70)

        print("EXECUTION ORDER")

        print("=" * 70)

        for step in report.execution_order:
            print("-", step)

        print("\n" + "=" * 70)

        print("OVERALL RECOMMENDATIONS")

        print("=" * 70)

        for recommendation in report.overall_recommendations:
            print("-", recommendation)