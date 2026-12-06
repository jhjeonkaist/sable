"""Deterministic offline fixtures for the sable evaluation set.

Everything is generated from a fixed seed, so every machine builds the same
database and the ground truth can be computed from it.

Domain: a generic lab that processes samples in runs. Each run has five steps,
each step uses an instrument, and each run ends with a few measurements.
"""

from __future__ import annotations

import csv
import random
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path

SEED = 1234
N_RUNS = 120
STEP_NAMES = ["prep", "incubate", "wash", "stain", "read"]
INSTRUMENTS = ["I-1", "I-2", "I-3", "I-4", "I-5"]
PROTOCOLS = ["P-A", "P-B", "P-C"]
OPERATORS = ["op1", "op2", "op3", "op4"]
START = datetime(2026, 1, 5, 8, 0)
TS = "%Y-%m-%d %H:%M"

INSTRUMENT_META = {
    # instrument: (site, installed_at, last_maintenance)
    "I-1": ("S-North", "2024-03-01", "2026-02-10 09:00"),
    "I-2": ("S-South", "2024-06-15", "2026-02-20 07:00"),
    "I-3": ("S-East", "2023-11-20", "2026-02-25 12:00"),
    "I-4": ("S-South", "2025-01-08", "2026-03-01 08:00"),
    "I-5": ("S-North", "2025-05-30", "2026-01-28 10:00"),
}

# Aliases served by the custom `resolve_alias` tool.
ALIASES = {"K9": "I-4", "M2": "I-1", "Z7": "I-3", "Q1": "I-5"}

# Spec ranges served by the custom `lookup_spec` tool.
SPECS = {
    "P-A": {"viability": (0.70, 0.95), "od600": (0.4, 1.6)},
    "P-B": {"viability": (0.65, 0.95), "od600": (0.5, 1.8)},
    "P-C": {"viability": (0.75, 0.98), "od600": (0.3, 1.5)},
}

OUTLIER_RUN = "R-0073"
DROPOUT_RUNS = {"R-0011", "R-0044", "R-0089", "R-0102"}


def _run_id(i: int) -> str:
    return f"R-{i:04d}"


def build(workdir: str | Path) -> dict:
    """Write lab.db, runs.csv and measurements.csv into workdir. Return paths."""
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    db_path = workdir / "lab.db"
    if db_path.exists():
        db_path.unlink()

    rng = random.Random(SEED)
    con = sqlite3.connect(db_path)
    cur = con.cursor()
    cur.executescript(
        """
        CREATE TABLE instruments (instrument TEXT PRIMARY KEY, site TEXT, installed_at TEXT, last_maintenance TEXT);
        CREATE TABLE runs (run_id TEXT PRIMARY KEY, sample_id TEXT, protocol TEXT, operator TEXT, started_at TEXT);
        CREATE TABLE steps (run_id TEXT, step_no INTEGER, step_name TEXT, instrument TEXT,
                            started_at TEXT, ended_at TEXT, status TEXT);
        CREATE TABLE measurements (run_id TEXT, metric TEXT, value REAL, measured_at TEXT);
        """
    )
    for inst, (site, inst_at, maint) in INSTRUMENT_META.items():
        cur.execute("INSERT INTO instruments VALUES (?,?,?,?)", (inst, site, inst_at, maint))

    t = START
    for i in range(1, N_RUNS + 1):
        rid = _run_id(i)
        sample = f"S-{(i + 1) // 2:03d}"
        protocol = PROTOCOLS[rng.randrange(3)]
        operator = OPERATORS[rng.randrange(4)]
        cur.execute("INSERT INTO runs VALUES (?,?,?,?,?)", (rid, sample, protocol, operator, t.strftime(TS)))

        st = t
        for n, name in enumerate(STEP_NAMES, start=1):
            inst = INSTRUMENTS[rng.randrange(5)]
            dur = {"prep": 20, "incubate": 90, "wash": 15, "stain": 30, "read": 10}[name]
            dur = dur + rng.randrange(-5, 16)
            en = st + timedelta(minutes=dur)
            # Failures: more likely for op3 and on I-2.
            p_fail = 0.03 + (0.05 if operator == "op3" else 0) + (0.03 if inst == "I-2" else 0)
            status = "FAIL" if rng.random() < p_fail else "PASS"
            cur.execute(
                "INSERT INTO steps VALUES (?,?,?,?,?,?,?)",
                (rid, n, name, inst, st.strftime(TS), en.strftime(TS), status),
            )
            st = en + timedelta(minutes=rng.randrange(2, 12))

        base_yield = {"P-A": 0.80, "P-B": 0.72, "P-C": 0.85}[protocol]
        y = round(base_yield + rng.gauss(0, 0.05), 4)
        if rid == OUTLIER_RUN:
            y = 1.62
        if rid in DROPOUT_RUNS:
            y = round(0.05 + rng.random() * 0.1, 4)
        od = round(1.0 + rng.gauss(0, 0.3), 4)
        via = round(min(0.99, max(0.4, 0.82 + rng.gauss(0, 0.07))), 4)
        # Missing values: od600 ~15%, viability ~5%, yield ~2%.
        if rng.random() < 0.02 and rid not in DROPOUT_RUNS and rid != OUTLIER_RUN:
            y = None
        if rng.random() < 0.15:
            od = None
        if rng.random() < 0.05:
            via = None
        mt = st.strftime(TS)
        for metric, val in (("yield", y), ("od600", od), ("viability", via)):
            cur.execute("INSERT INTO measurements VALUES (?,?,?,?)", (rid, metric, val, mt))

        t = t + timedelta(hours=rng.randrange(14, 24))

    con.commit()

    with open(workdir / "runs.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run_id", "sample_id", "protocol", "operator", "started_at"])
        w.writerows(cur.execute("SELECT * FROM runs ORDER BY run_id"))
    with open(workdir / "measurements.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run_id", "metric", "value", "measured_at"])
        for row in cur.execute("SELECT * FROM measurements ORDER BY run_id, metric"):
            w.writerow(["" if v is None else v for v in row])
    con.close()
    return {"workdir": str(workdir), "db": str(db_path), "runs_csv": str(workdir / "runs.csv"),
            "measurements_csv": str(workdir / "measurements.csv")}


# ---- custom tools exposed to the agent in some tasks ------------------------


def lookup_spec(protocol: str) -> dict:
    """Return the specification limits for a protocol.

    Args:
        protocol: Protocol code such as "P-A".

    Returns:
        Mapping from metric name to [low, high] inclusive limits.
    """
    from sable_eval.fixtures import SPECS

    return {k: list(v) for k, v in SPECS[protocol].items()}


def resolve_alias(code: str) -> str:
    """Resolve an instrument alias code to the canonical instrument id.

    Args:
        code: Alias code such as "K9".

    Returns:
        Canonical instrument id such as "I-4".
    """
    from sable_eval.fixtures import ALIASES

    return ALIASES[code]


TOOL_SCHEMAS = {
    "lookup_spec": {
        "name": "lookup_spec",
        "description": "Return specification limits for a protocol as {metric: [low, high]} (inclusive).",
        "required_parameters": [{"name": "protocol", "type": "str", "description": "Protocol code, e.g. P-A", "default": None}],
        "optional_parameters": [],
    },
    "resolve_alias": {
        "name": "resolve_alias",
        "description": "Resolve an instrument alias code (e.g. K9) to its canonical instrument id (e.g. I-4).",
        "required_parameters": [{"name": "code", "type": "str", "description": "Alias code", "default": None}],
        "optional_parameters": [],
    },
}
TOOLS = {"lookup_spec": lookup_spec, "resolve_alias": resolve_alias}
