import numpy as np
import pandas as pd

from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer


class AnomalyAgent:

    def __init__(self, contamination=0.05):

        self.contamination = contamination

    # 1. Prepare Numerical Data

    def prepare_data(self, df):

        numerical_df = df.select_dtypes(
            include=np.number
        ).copy()

        # Remove infinite values
        numerical_df = numerical_df.replace(
            [np.inf, -np.inf],
            np.nan
        )

        # Remove columns containing only missing values
        numerical_df = numerical_df.dropna(
            axis=1,
            how="all"
        )

        # Remove constant columns
        numerical_df = numerical_df.loc[
            :,
            numerical_df.nunique(dropna=True) > 1
        ]

        if numerical_df.empty:
            raise ValueError(
                "No suitable numerical columns found."
            )

        # Handle missing values
        imputer = SimpleImputer(strategy="median")

        processed_data = imputer.fit_transform(
            numerical_df
        )

        processed_df = pd.DataFrame(
            processed_data,
            columns=numerical_df.columns,
            index=df.index
        )

        return processed_df

    
    # 2. IQR Outlier Detection
    

    def iqr_detection(self, df):

        results = {}

        for col in df.columns:

            q1 = df[col].quantile(0.25)

            q3 = df[col].quantile(0.75)

            iqr = q3 - q1

            lower_bound = q1 - 1.5 * iqr

            upper_bound = q3 + 1.5 * iqr

            outliers = df[
                (df[col] < lower_bound) |
                (df[col] > upper_bound)
            ]

            results[col] = {

                "outlier_count": int(len(outliers)),

                "lower_bound": float(lower_bound),

                "upper_bound": float(upper_bound),

                "outlier_indices": outliers.index.tolist()

            }

        return results

   
    # 3. Z-Score Detection
   

    def zscore_detection(self, df, threshold=3):

        results = {}

        for col in df.columns:

            mean = df[col].mean()

            std = df[col].std()

            if std == 0 or pd.isna(std):
                continue

            z_scores = (df[col] - mean) / std

            outliers = df[
                np.abs(z_scores) > threshold
            ]

            results[col] = {

                "outlier_count": int(len(outliers)),

                "threshold": threshold,

                "outlier_indices": outliers.index.tolist()

            }

        return results

   
    # 4. Isolation Forest
    

    def isolation_forest_detection(self, df):

        if len(df) < 3:
            raise ValueError(
                "Isolation Forest requires at least 3 observations."
            )

        model = IsolationForest(

            n_estimators=100,

            contamination=self.contamination,

            random_state=42

        )

        predictions = model.fit_predict(df)

        scores = model.decision_function(df)

        results = pd.DataFrame({

            "row_index": df.index,

            "anomaly": predictions == -1,

            "anomaly_score": scores

        })

        results["anomaly"] = results["anomaly"].astype(bool)

        return results

    
    # 5. Complete Anomaly Investigation
    

    def analyze(self, df):

        processed_df = self.prepare_data(df)

        iqr_results = self.iqr_detection(
            processed_df
        )

        zscore_results = self.zscore_detection(
            processed_df
        )

        isolation_results = self.isolation_forest_detection(
            processed_df
        )

        # Aggregate anomaly flags
        anomaly_summary = pd.DataFrame(
            index=processed_df.index
        )

        anomaly_summary["iqr_flags"] = 0

        anomaly_summary["zscore_flags"] = 0

        for col in processed_df.columns:

            iqr_indices = iqr_results[col][
                "outlier_indices"
            ]

            anomaly_summary.loc[
                iqr_indices, "iqr_flags"
            ] += 1

            zscore_indices = zscore_results.get(
                col, {}
            ).get("outlier_indices", [])

            anomaly_summary.loc[
                zscore_indices, "zscore_flags"
            ] += 1

        isolation_results = isolation_results.set_index(
            "row_index"
        )

        anomaly_summary["isolation_forest_anomaly"] = (
            isolation_results["anomaly"]
        )

        anomaly_summary["isolation_forest_score"] = (
            isolation_results["anomaly_score"]
        )

        # Combine all findings
        anomaly_summary["total_flags"] = (
            anomaly_summary["iqr_flags"]
            + anomaly_summary["zscore_flags"]
            + anomaly_summary["isolation_forest_anomaly"].astype(int)
        )

        anomaly_summary["potential_anomaly"] = (
            anomaly_summary["total_flags"] > 0
        )

        anomalous_rows = anomaly_summary[
            anomaly_summary["potential_anomaly"]
        ]

        return {

            "total_records": len(df),

            "numerical_features_used": processed_df.columns.tolist(),

            "iqr_results": iqr_results,

            "zscore_results": zscore_results,

            "isolation_forest_results": isolation_results.reset_index(),

            "anomaly_summary": anomaly_summary.reset_index(),

            "potential_anomalies": anomalous_rows.reset_index(),

            "total_potential_anomalies": int(
                len(anomalous_rows)
            )

        }