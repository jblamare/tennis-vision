"""Per-session Parquet + DuckDB storage and query layer."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

from tennis_vision.indexing.pose import empty_poses_df
from tennis_vision.schemas import SessionMetadata


def empty_ball_df() -> pd.DataFrame:
    """Return an empty ball-tracking DataFrame with the canonical schema."""
    return pd.DataFrame(
        {
            "frame_idx": pd.Series(dtype="int64"),
            "timestamp_sec": pd.Series(dtype="float64"),
            "x": pd.Series(dtype="float64"),
            "y": pd.Series(dtype="float64"),
            "conf": pd.Series(dtype="float64"),
            "is_bounce": pd.Series(dtype="bool"),
        }
    )


class SessionStore:
    """Manages cached Tier 1 session artifacts in Parquet and DuckDB."""

    def __init__(self, data_dir: Path = Path("data/sessions")) -> None:
        self.data_dir = Path(data_dir)

    def session_dir(self, session_id: str) -> Path:
        return self.data_dir / session_id

    def db_path(self, session_id: str) -> Path:
        return self.session_dir(session_id) / "session.duckdb"

    def meta_path(self, session_id: str) -> Path:
        return self.session_dir(session_id) / "meta.json"

    def exists(self, session_id: str) -> bool:
        sdir = self.session_dir(session_id)
        return (
            (sdir / "meta.json").exists()
            and (sdir / "rallies.parquet").exists()
            and (sdir / "poses.parquet").exists()
            and (sdir / "session.duckdb").exists()
        )

    def save_session(
        self,
        meta: SessionMetadata,
        rallies_df: pd.DataFrame,
        poses_df: pd.DataFrame,
        ball_df: pd.DataFrame | None = None,
    ) -> Path:
        """Persist session metadata, Parquet tables, and materialized DuckDB database."""
        sdir = self.session_dir(meta.session_id)
        sdir.mkdir(parents=True, exist_ok=True)

        rallies_path = sdir / "rallies.parquet"
        poses_path = sdir / "poses.parquet"
        ball_path = sdir / "ball.parquet"
        duckdb_path = sdir / "session.duckdb"

        rallies_df.to_parquet(rallies_path, index=False)
        (poses_df if poses_df is not None else empty_poses_df()).to_parquet(poses_path, index=False)
        (ball_df if ball_df is not None else empty_ball_df()).to_parquet(ball_path, index=False)

        self.meta_path(meta.session_id).write_text(meta.model_dump_json(indent=2), encoding="utf-8")

        if duckdb_path.exists():
            duckdb_path.unlink()
        con = duckdb.connect(str(duckdb_path))
        try:
            con.execute(
                "CREATE TABLE rallies AS SELECT * FROM read_parquet(?)",
                [str(rallies_path.resolve())],
            )
            con.execute(
                "CREATE TABLE poses AS SELECT * FROM read_parquet(?)",
                [str(poses_path.resolve())],
            )
            con.execute(
                "CREATE TABLE ball AS SELECT * FROM read_parquet(?)",
                [str(ball_path.resolve())],
            )
        finally:
            con.close()

        return sdir

    def load_meta(self, session_id: str) -> SessionMetadata:
        path = self.meta_path(session_id)
        if not path.exists():
            raise FileNotFoundError(f"Session metadata not found: {path}")
        return SessionMetadata.model_validate(json.loads(path.read_text(encoding="utf-8")))

    def list_rallies(self, session_id: str) -> list[dict[str, Any]]:
        """Query DuckDB for detected rallies and player court-position summaries."""
        df = self.query_sql(session_id, "SELECT * FROM rallies ORDER BY rally_id")
        return df.to_dict(orient="records")

    def query_poses(
        self,
        session_id: str,
        start_sec: float,
        end_sec: float,
        player: str = "near",
    ) -> pd.DataFrame:
        """Query DuckDB for pose rows within [start_sec, end_sec] for a player or track."""
        db = self.db_path(session_id)
        if not db.exists():
            raise FileNotFoundError(f"Session database not found: {db}")

        player_key = str(player).strip().lower()
        con = duckdb.connect(str(db), read_only=True)
        try:
            if player_key in {"near", "far", "other", "primary"}:
                role = "near" if player_key == "primary" else player_key
                df = con.execute(
                    """
                    SELECT * FROM poses
                    WHERE timestamp_sec >= ? AND timestamp_sec <= ? AND player_role = ?
                    ORDER BY timestamp_sec, det_conf DESC
                    """,
                    [float(start_sec), float(end_sec), role],
                ).fetchdf()
                if not df.empty:
                    df = df.drop_duplicates(subset=["frame_idx"], keep="first").reset_index(
                        drop=True
                    )
                return df

            if player_key.startswith("track_"):
                tid = int(player_key.removeprefix("track_"))
            elif player_key.isdigit():
                tid = int(player_key)
            else:
                raise ValueError(
                    f"Unknown player selector '{player}'. Use 'near', 'far', 'other', "
                    "'primary', 'track_<id>', or a numeric track_id."
                )

            return con.execute(
                """
                SELECT * FROM poses
                WHERE timestamp_sec >= ? AND timestamp_sec <= ? AND track_id = ?
                ORDER BY timestamp_sec, det_conf DESC
                """,
                [float(start_sec), float(end_sec), tid],
            ).fetchdf()
        finally:
            con.close()

    def query_sql(self, session_id: str, sql: str) -> pd.DataFrame:
        """Run a read-only SQL query against the session DuckDB database."""
        db = self.db_path(session_id)
        if not db.exists():
            raise FileNotFoundError(f"Session database not found: {db}")
        con = duckdb.connect(str(db), read_only=True)
        try:
            return con.execute(sql).fetchdf()
        finally:
            con.close()
