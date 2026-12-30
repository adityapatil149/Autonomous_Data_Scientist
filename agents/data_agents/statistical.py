import pandas as pd
import numpy as np

from scipy import stats
from statsmodels.stats.multitest import multipletests


class StatisticalAgent:

    def __init__(self, alpha=0.05):

        self.alpha = alpha

    # 1. Numerical Correlation Analysis

    def correlation_analysis(self, df):

        results = []

        numerical_columns = df.select_dtypes(
            include=np.number
        ).columns.tolist()

        for i in range(len(numerical_columns)):

            for j in range(i + 1, len(numerical_columns)):

                col1 = numerical_columns[i]
                col2 = numerical_columns[j]

                data = df[[col1, col2]].dropna()

                if len(data) < 3:
                    continue

                if data[col1].nunique() < 2 or data[col2].nunique() < 2:
                    continue

                # Pearson correlation
                pearson_r, pearson_p = stats.pearsonr(
                    data[col1], data[col2]
                )

                # Spearman correlation
                spearman_r, spearman_p = stats.spearmanr(
                    data[col1], data[col2]
                )

                results.append({

                    "variable_1": col1,
                    "variable_2": col2,

                    "sample_size": len(data),

                    "pearson_correlation": round(
                        float(pearson_r), 4
                    ),

                    "pearson_p_value": float(pearson_p),

                    "spearman_correlation": round(
                        float(spearman_r), 4
                    ),

                    "spearman_p_value": float(spearman_p)

                })

        return results

    # 2. Cohen's d Effect Size

    def cohens_d(self, group1, group2):

        n1 = len(group1)
        n2 = len(group2)

        if n1 < 2 or n2 < 2:
            return None

        var1 = group1.var(ddof=1)
        var2 = group2.var(ddof=1)

        pooled_std = np.sqrt(
            ((n1 - 1) * var1 + (n2 - 1) * var2)
            / (n1 + n2 - 2)
        )

        if pooled_std == 0:
            return None

        return float(
            (group1.mean() - group2.mean()) / pooled_std
        )

    # 3. Numeric vs Categorical Analysis

    def group_comparison(self, df):

        results = []

        numerical_columns = df.select_dtypes(
            include=np.number
        ).columns.tolist()

        categorical_columns = df.select_dtypes(
            include=["object", "category", "bool"]
        ).columns.tolist()

        for num_col in numerical_columns:

            for cat_col in categorical_columns:

                data = df[[num_col, cat_col]].dropna()

                groups = [
                    group[num_col].values
                    for _, group in data.groupby(cat_col)
                ]

                group_names = [
                    str(name)
                    for name, _ in data.groupby(cat_col)
                ]

                if len(groups) < 2:
                    continue

                if any(len(group) < 2 for group in groups):
                    continue

                # Two independent groups
                if len(groups) == 2:

                    statistic, p_value = stats.mannwhitneyu(
                        groups[0],
                        groups[1],
                        alternative="two-sided"
                    )

                    effect_size = self.cohens_d(
                        pd.Series(groups[0]),
                        pd.Series(groups[1])
                    )

                    test_name = "Mann-Whitney U"

                # More than two independent groups
                else:

                    statistic, p_value = stats.kruskal(
                        *groups
                    )

                    effect_size = None

                    test_name = "Kruskal-Wallis"

                results.append({

                    "numerical_variable": num_col,

                    "categorical_variable": cat_col,

                    "groups": group_names,

                    "test": test_name,

                    "statistic": float(statistic),

                    "p_value": float(p_value),

                    "effect_size_cohens_d": effect_size,

                    "sample_size": len(data)

                })

        return results

    # 4. Categorical Association

    def cramers_v(self, contingency_table):

        chi2 = stats.chi2_contingency(
            contingency_table,
            correction=False
        )[0]

        n = contingency_table.to_numpy().sum()

        if n == 0:
            return None

        r, k = contingency_table.shape

        denominator = min(k - 1, r - 1)

        if denominator <= 0:
            return None

        return float(
            np.sqrt(chi2 / (n * denominator))
        )

    def categorical_analysis(self, df):

        results = []

        categorical_columns = df.select_dtypes(
            include=["object", "category", "bool"]
        ).columns.tolist()

        for i in range(len(categorical_columns)):

            for j in range(i + 1, len(categorical_columns)):

                col1 = categorical_columns[i]
                col2 = categorical_columns[j]

                data = df[[col1, col2]].dropna()

                if len(data) < 2:
                    continue

                if data[col1].nunique() < 2 or data[col2].nunique() < 2:
                    continue

                contingency_table = pd.crosstab(
                    data[col1],
                    data[col2]
                )

                chi2, p_value, dof, expected = (
                    stats.chi2_contingency(contingency_table)
                )

                results.append({

                    "variable_1": col1,

                    "variable_2": col2,

                    "test": "Chi-square",

                    "chi_square_statistic": float(chi2),

                    "p_value": float(p_value),

                    "degrees_of_freedom": int(dof),

                    "cramers_v": self.cramers_v(
                        contingency_table
                    ),

                    "sample_size": len(data),

                    "minimum_expected_frequency": float(
                        expected.min()
                    )

                })

        return results

    # 5. Multiple Testing Correction

    def correct_p_values(self, results):

        import math

        if not results:
            return results

        valid_indices = []
        p_values = []

        # Identify valid p-values
        for i, result in enumerate(results):

            raw_p_value = result.get("p_value")

            try:
                p_value = float(raw_p_value)

                if math.isfinite(p_value) and 0 <= p_value <= 1:

                    valid_indices.append(i)
                    p_values.append(p_value)

                else:
                    result["adjusted_p_value"] = None
                    result["statistically_significant"] = False

            except (TypeError, ValueError):

                result["adjusted_p_value"] = None
                result["statistically_significant"] = False

        # Nothing valid to correct
        if not p_values:
            return results

        # Apply Benjamini-Hochberg correction
        rejected, adjusted_p, _, _ = multipletests(
            p_values,
            alpha=self.alpha,
            method="fdr_bh"
        )

        # Update only results with valid p-values
        for position, original_index in enumerate(valid_indices):

            results[original_index]["adjusted_p_value"] = float(
                adjusted_p[position]
            )

            results[original_index]["statistically_significant"] = bool(
                rejected[position]
            )

        return results

    # 6. Complete Statistical Analysis

    def analyze(self, df):

        correlation_results = self.correlation_analysis(df)

        group_results = self.group_comparison(df)

        categorical_results = self.categorical_analysis(df)

        # Correct Pearson p-values independently
        pearson_results = [
            {"p_value": result["pearson_p_value"]}
            for result in correlation_results
            if result.get("pearson_p_value") is not None
        ]

        self.correct_p_values(pearson_results)

        pearson_index = 0

        for result in correlation_results:

            if result.get("pearson_p_value") is not None:

                result["pearson_adjusted_p_value"] = (
                    pearson_results[pearson_index]["adjusted_p_value"]
                )

                result["pearson_significant"] = (
                    pearson_results[pearson_index]["statistically_significant"]
                )

                pearson_index += 1

        # Correct Spearman p-values independently
        spearman_results = [
            {"p_value": result["spearman_p_value"]}
            for result in correlation_results
            if result.get("spearman_p_value") is not None
        ]

        self.correct_p_values(spearman_results)

        spearman_index = 0

        for result in correlation_results:

            if result.get("spearman_p_value") is not None:

                result["spearman_adjusted_p_value"] = (
                    spearman_results[spearman_index]["adjusted_p_value"]
                )

                result["spearman_significant"] = (
                    spearman_results[spearman_index]["statistically_significant"]
                )

                spearman_index += 1

        # Correct other statistical tests
        group_results = self.correct_p_values(group_results)

        categorical_results = self.correct_p_values(categorical_results)

        return {
            "correlations": correlation_results,
            "group_comparisons": group_results,
            "categorical_associations": categorical_results
        }