"""Sandboxed Python execution tool with read-only access to session DuckDB/Parquet."""

from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from tennis_vision.store import SessionStore

_FORBIDDEN_PATTERNS: tuple[tuple[str, str], ...] = (
    (r"\bsubprocess\b", "subprocess"),
    (r"\bsocket\b", "socket"),
    (r"\burllib\b", "urllib"),
    (r"\brequests\b", "requests"),
    (r"\bhttpx\b", "httpx"),
    (r"\bshutil\.rmtree\b", "shutil.rmtree"),
    (r"\bos\.system\b", "os.system"),
    (r"\bos\.remove\b", "os.remove"),
    (r"\bos\.unlink\b", "os.unlink"),
)

_PYTHON_PRELUDE = '''\
import json
import math
import os
from pathlib import Path

import duckdb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DB_PATH = Path(os.environ["TENNIS_DB_PATH"])
POSES_PARQUET = os.environ["TENNIS_POSES_PARQUET"]
RALLIES_PARQUET = os.environ["TENNIS_RALLIES_PARQUET"]
OUTPUTS_DIR = Path(os.environ["TENNIS_OUTPUTS_DIR"])
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
conn = duckdb.connect(str(DB_PATH), read_only=True)


def save_chart(filename: str) -> str:
    safe_name = Path(filename).name or "chart.png"
    if Path(safe_name).suffix.lower() not in {".png", ".svg", ".jpg", ".jpeg"}:
        safe_name = f"{safe_name}.png"
    dest = OUTPUTS_DIR / safe_name
    plt.tight_layout()
    plt.savefig(dest, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[saved_chart] {dest}")
    return str(dest)


try:
'''

_PYTHON_EPILOGUE = """\
finally:
    conn.close()
"""


def _truncate(text: str, max_chars: int = 4000) -> str:
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + f"\n... [truncated {len(text) - max_chars:,} chars]"


def _truncate_tail(text: str, max_chars: int = 4000) -> str:
    if len(text) <= max_chars:
        return text
    return f"... [truncated {len(text) - max_chars:,} leading chars]\n" + text[-max_chars:]


def _indent_code(code: str, spaces: int = 4) -> str:
    prefix = " " * spaces
    return "\n".join(f"{prefix}{line}" if line.strip() else "" for line in code.splitlines())


def run_python(
    store: SessionStore,
    session_id: str,
    code: str,
    *,
    outputs_dir: Path = Path("outputs"),
    timeout_sec: int = 20,
) -> dict[str, Any]:
    """Execute Python with read-only access to the session DuckDB/Parquet tables."""
    if not code or not code.strip():
        return {"ok": False, "stdout": "", "stderr": "Empty Python code.", "saved_charts": []}

    for pattern, label in _FORBIDDEN_PATTERNS:
        if re.search(pattern, code):
            return {
                "ok": False,
                "stdout": "",
                "stderr": f"Blocked forbidden operation in sandboxed Python: '{label}'.",
                "saved_charts": [],
            }

    sdir = store.session_dir(session_id).resolve()
    db_path = sdir / "session.duckdb"
    if not db_path.exists():
        return {
            "ok": False,
            "stdout": "",
            "stderr": f"Session database not found: {db_path}",
            "saved_charts": [],
        }

    out_dir = Path(outputs_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    script_body = _PYTHON_PRELUDE + _indent_code(code, spaces=4) + "\n" + _PYTHON_EPILOGUE

    env = os.environ.copy()
    env.update(
        {
            "TENNIS_DB_PATH": str(db_path),
            "TENNIS_POSES_PARQUET": str(sdir / "poses.parquet"),
            "TENNIS_RALLIES_PARQUET": str(sdir / "rallies.parquet"),
            "TENNIS_OUTPUTS_DIR": str(out_dir),
            "MPLBACKEND": "Agg",
        }
    )

    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tmp:
        tmp.write(script_body)
        script_path = Path(tmp.name)

    try:
        proc = subprocess.run(
            [sys.executable, str(script_path)],
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            env=env,
            check=False,
        )
        stdout = proc.stdout or ""
        stderr = proc.stderr or ""
        saved_charts = [
            line.removeprefix("[saved_chart]").strip()
            for line in stdout.splitlines()
            if line.startswith("[saved_chart]")
        ]
        return {
            "ok": proc.returncode == 0,
            "stdout": _truncate(stdout),
            "stderr": _truncate_tail(stderr),
            "saved_charts": saved_charts,
        }
    except subprocess.TimeoutExpired:
        return {
            "ok": False,
            "stdout": "",
            "stderr": f"Python execution timed out after {timeout_sec}s.",
            "saved_charts": [],
        }
    finally:
        script_path.unlink(missing_ok=True)
