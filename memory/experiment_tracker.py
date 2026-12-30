import sqlite3
import json
import uuid
import hashlib

from datetime import datetime
from pathlib import Path
from contextlib import contextmanager


class ExperimentTracker:

    def __init__(self, db_path="memory/experiments.db"):

        self.db_path = db_path

        Path(db_path).parent.mkdir(
            parents=True,
            exist_ok=True
        )

        self.create_table()

    # DATABASE CONNECTION

    @contextmanager
    def get_connection(self):

        conn = sqlite3.connect(self.db_path)

        try:

            yield conn
            conn.commit()

        except Exception:

            conn.rollback()
            raise

        finally:

            conn.close()

    # DATASET FINGERPRINT

    def generate_dataset_fingerprint(self, dataset_path):

        sha256 = hashlib.sha256()

        with open(dataset_path, "rb") as file:

            for chunk in iter(
                lambda: file.read(8192),
                b""
            ):

                sha256.update(chunk)

        return sha256.hexdigest()

    # CREATE TABLE

    def create_table(self):

        with self.get_connection() as conn:

            conn.execute("""
                CREATE TABLE IF NOT EXISTS experiments (

                    experiment_id TEXT PRIMARY KEY,

                    dataset_path TEXT,

                    dataset_fingerprint TEXT,

                    model_name TEXT,

                    strategy TEXT,

                    experiment_status TEXT,

                    cv_score REAL,

                    cv_std REAL,

                    configuration TEXT,

                    findings TEXT,

                    created_at TEXT,

                    scoring_metric TEXT

                )
            """)

            columns = [
                row[1]
                for row in conn.execute(
                    "PRAGMA table_info(experiments)"
                ).fetchall()
            ]

            if "dataset_fingerprint" not in columns:

                conn.execute("""
                    ALTER TABLE experiments
                    ADD COLUMN dataset_fingerprint TEXT
                """)

            if "scoring_metric" not in columns:

                conn.execute("""
                    ALTER TABLE experiments
                    ADD COLUMN scoring_metric TEXT
                """)

    # SAVE EXPERIMENT

    def save_experiment(
        self,
        dataset_path,
        model_name,
        strategy,
        result
    ):

        experiment_id = str(uuid.uuid4())

        dataset_fingerprint = self.generate_dataset_fingerprint(
            dataset_path
        )

        configuration = result.get(
            "best_parameters",
            {}
        )

        if not configuration:

            configuration = result.get(
                "model_results",
                {}
            )

        cv_score = result.get(
            "best_cv_score",
            result.get("cv_score")
        )

        cv_std = result.get(
            "cv_std"
        )

        scoring_metric = result.get(
            "scoring_metric"
        )

        experiment_status = result.get(
            "experiment_status",
            result.get("status", "completed")
        )

        created_at = datetime.now().isoformat()

        findings = result

        with self.get_connection() as conn:

            conn.execute("""
                INSERT INTO experiments (

                    experiment_id,
                    dataset_path,
                    dataset_fingerprint,
                    model_name,
                    strategy,
                    experiment_status,
                    cv_score,
                    cv_std,
                    configuration,
                    findings,
                    created_at,
                    scoring_metric

                )

                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)

            """, (

                experiment_id,
                str(dataset_path),
                dataset_fingerprint,
                model_name,
                strategy,
                experiment_status,
                cv_score,
                cv_std,
                json.dumps(configuration, default=str),
                json.dumps(findings, default=str),
                created_at,
                scoring_metric

            ))

        return experiment_id

    # GET ALL EXPERIMENTS

    def get_all_experiments(self, dataset_path=None):

        with self.get_connection() as conn:

            conn.row_factory = sqlite3.Row

            if dataset_path:

                dataset_fingerprint = self.generate_dataset_fingerprint(
                    dataset_path
                )

                rows = conn.execute("""
                    SELECT *
                    FROM experiments
                    WHERE dataset_fingerprint = ?
                    ORDER BY created_at DESC
                """, (
                    dataset_fingerprint,
                )).fetchall()

            else:

                rows = conn.execute("""
                    SELECT *
                    FROM experiments
                    ORDER BY created_at DESC
                """).fetchall()

        return [dict(row) for row in rows]

    # GET BEST EXPERIMENTS

    def get_best_experiments(
        self,
        dataset_path=None,
        limit=5
    ):

        query = """
            SELECT *
            FROM experiments
            WHERE experiment_status = 'completed'
            AND cv_score IS NOT NULL
        """

        parameters = []

        if dataset_path:

            dataset_fingerprint = self.generate_dataset_fingerprint(
                dataset_path
            )

            query += " AND dataset_fingerprint = ?"

            parameters.append(dataset_fingerprint)

        query += """
            ORDER BY cv_score DESC
            LIMIT ?
        """

        parameters.append(limit)

        with self.get_connection() as conn:

            conn.row_factory = sqlite3.Row

            rows = conn.execute(
                query,
                parameters
            ).fetchall()

        return [dict(row) for row in rows]