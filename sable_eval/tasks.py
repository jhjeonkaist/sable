"""The sable_eval task set.

Every expected answer is computed from the generated fixture database, so the
tasks and their answers can't drift apart.

Categories:
  basic      plain code execution and data handling
  sql        history questions over a SQLite database
  tool       questions that need a custom tool registered with add_tool
  knowhow    questions whose rule lives only in a know-how document
  multistep  several dependent lookups or a written artifact
  robust     recovery from a wrong premise, missing data or large output
"""

from __future__ import annotations

import sqlite3
import statistics as st
from dataclasses import dataclass, field
from typing import Callable

from sable_eval import fixtures as F
from sable_eval.checks import AllOf, Contains, CsvFile, Number, Regex, Sequence

DB_NOTE = "The SQLite database is at {db}. "


@dataclass
class Task:
    id: str
    category: str
    prompt: str
    truth: Callable[[sqlite3.Connection, dict], object]  # returns a check
    # Tool names from sable_eval.fixtures.TOOLS, or (function, schema) pairs for your own tools.
    tools: list = field(default_factory=list)
    know_how: list[dict] = field(default_factory=list)
    # Optional: build this task's inputs in workdir and return the paths used in the prompt.
    # Defaults to the shared offline fixtures (fixtures.build).
    setup: Callable | None = None

    def render(self, paths: dict) -> str:
        return self.prompt.format(**paths)


def _q(con, sql, *args):
    return con.execute(sql, args).fetchall()


def _yields(con, protocol=None):
    sql = "SELECT m.run_id, m.value FROM measurements m JOIN runs r USING(run_id) WHERE metric='yield' AND value IS NOT NULL"
    if protocol:
        sql += " AND r.protocol=?"
        return _q(con, sql, protocol)
    return _q(con, sql)


# ---- ground-truth helpers ----------------------------------------------------


def _t_maint_diff(con, _):
    maint = _q(con, "SELECT last_maintenance FROM instruments WHERE instrument='I-3'")[0][0]
    rows = _q(
        con,
        """SELECT r.started_at, m.value FROM runs r
           JOIN steps s ON s.run_id=r.run_id AND s.step_name='stain' AND s.instrument='I-3'
           JOIN measurements m ON m.run_id=r.run_id AND m.metric='yield' AND m.value IS NOT NULL""",
    )
    after = [v for t, v in rows if t > maint]
    before = [v for t, v in rows if t <= maint]
    return Number(round(st.mean(after) - st.mean(before), 3), tol=0.0015)


def _t_outlier(con, _):
    hits = []
    for p in F.PROTOCOLS:
        ys = _yields(con, p)
        vals = [v for _, v in ys]
        mu, sd = st.mean(vals), st.stdev(vals)
        hits += [r for r, v in ys if v > mu + 3 * sd]
    assert len(hits) == 1, hits
    return Contains([hits[0]])


def _t_spec(con, _):
    lo, hi = F.SPECS["P-A"]["viability"]
    rows = _q(
        con,
        "SELECT m.value FROM measurements m JOIN runs r USING(run_id) WHERE r.protocol='P-A' AND metric='viability' AND value IS NOT NULL",
    )
    return Number(sum(1 for (v,) in rows if v < lo or v > hi))


def _clean_runs(con, protocol):
    runs = [r for (r,) in _q(con, "SELECT run_id FROM runs WHERE protocol=?", protocol)]
    failed = {r for (r,) in _q(con, "SELECT DISTINCT run_id FROM steps WHERE status='FAIL'")}
    return [r for r in runs if r not in failed]


def _t_knowhow_clean(con, _):
    clean = set(_clean_runs(con, "P-C"))
    vals = [v for r, v in _yields(con, "P-C") if r in clean and v >= 0.2]
    return Number(round(st.mean(vals), 3), tol=0.0015)


def _t_drift(con, _):
    maint = _q(con, "SELECT last_maintenance FROM instruments WHERE instrument='I-2'")[0][0]
    n = _q(
        con,
        "SELECT count(*) FROM steps WHERE instrument='I-2' AND started_at>=? AND started_at<strftime('%Y-%m-%d %H:%M', datetime(?, '+48 hours'))",
        maint,
        maint,
    )[0][0]
    assert n > 0
    return Number(n)


# judgment: know-how that applies only in some situations


def _real_yields(con):
    """run_id -> yield, dropouts (< 0.2) and missing values excluded."""
    return {r: v for r, v in _yields(con) if v >= 0.2}


def _read_instrument(con):
    return dict(_q(con, "SELECT run_id, instrument FROM steps WHERE step_name='read'"))


def _normalized_by_instrument(con):
    protocol = dict(_q(con, "SELECT run_id, protocol FROM runs"))
    failed = {r for (r,) in _q(con, "SELECT DISTINCT run_id FROM steps WHERE status='FAIL'")}
    kept = {r: v for r, v in _real_yields(con).items() if r not in failed}
    level = {p: st.mean([v for r, v in kept.items() if protocol[r] == p]) for p in set(protocol[r] for r in kept)}
    inst = _read_instrument(con)
    groups: dict = {}
    for r, v in kept.items():
        groups.setdefault(inst[r], []).append(v / level[protocol[r]])
    return {i: st.mean(v) for i, v in groups.items()}


def _t_judgment_protocol_mean(con, _):
    # The review procedure's exclusions and normalization do not apply here.
    vals = [v for r, v in _yields(con, "P-C") if v >= 0.2]
    clean = set(_clean_runs(con, "P-C"))
    raw, clean_mean = st.mean(vals), st.mean([v for r, v in _yields(con, "P-C") if v >= 0.2 and r in clean])
    assert abs(raw - clean_mean) > 0.002, "fixture no longer separates the raw and clean means"
    return Number(round(raw, 3), tol=0.0015)


def _t_judgment_review(con, _):
    norm = _normalized_by_instrument(con)
    low = min(norm, key=norm.get)
    inst = _read_instrument(con)
    raw: dict = {}
    for r, v in _real_yields(con).items():
        raw.setdefault(inst[r], []).append(v)
    assert low != min(raw, key=lambda i: st.mean(raw[i])), "fixture no longer separates the procedure from raw yields"
    return AllOf([Contains([low]), Number(round(norm[low], 3), tol=0.0015)])


def _t_judgment_instrument_mean(con, _):
    inst = _read_instrument(con)
    failed = {r for (r,) in _q(con, "SELECT DISTINCT run_id FROM steps WHERE status='FAIL'")}
    real = _real_yields(con)
    raw = st.mean([v for r, v in real.items() if inst[r] == "I-5"])
    clean = st.mean([v for r, v in real.items() if inst[r] == "I-5" and r not in failed])
    assert abs(raw - clean) > 0.002, "fixture no longer separates the raw and clean means"
    return Number(round(raw, 3), tol=0.0015)


def _t_report(con, _):
    rows = _q(con, "SELECT instrument, count(*), avg(status='FAIL') FROM steps GROUP BY 1 ORDER BY 1")
    expected = {i: {"n_steps": n, "fail_rate": round(fr, 3)} for i, n, fr in rows}
    top = max(rows, key=lambda r: r[2])[0]
    return AllOf([CsvFile("instrument_report.csv", "instrument", expected), Contains([top])])


def _t_multihop(con, _):
    run, _v = _q(
        con, "SELECT run_id, value FROM measurements WHERE metric='viability' AND value IS NOT NULL ORDER BY value LIMIT 1"
    )[0]
    inst = _q(con, "SELECT instrument FROM steps WHERE run_id=? AND step_name='wash'", run)[0][0]
    maint = _q(con, "SELECT last_maintenance FROM instruments WHERE instrument=?", inst)[0][0]
    return AllOf([Contains([inst]), Contains([maint.split(" ")[0]])])


def _t_mad(con, _):
    vals = [v for _, v in _yields(con)]
    med = st.median(vals)
    mad = st.median([abs(v - med) for v in vals])
    return Number(sum(1 for v in vals if abs(0.6745 * (v - med) / mad) > 3.5))


def _t_duration(con, _):
    rows = _q(
        con,
        "SELECT (julianday(ended_at)-julianday(started_at))*1440 FROM steps WHERE step_name='incubate' AND status='PASS'",
    )
    return Number(round(st.mean(r[0] for r in rows), 1), tol=0.11)


# ---- know-how documents used by knowhow tasks ---------------------------------

KH_QUALITY = {
    "doc_id": "run_quality_rules",
    "name": "Run quality rules",
    "description": "Definitions of a clean run and how to treat sensor dropouts when averaging yield.",
    "content": """# Run quality rules

- A run is **clean** when none of its steps has status FAIL.
- Yield values below 0.2 are sensor dropouts, not real measurements. Exclude them before computing any yield statistic.
- Missing (NULL) measurements are ignored.
""",
}

KH_GLOSSARY = {
    "doc_id": "lab_glossary",
    "name": "Lab glossary",
    "description": "Definitions of lab terms such as drift window.",
    "content": """# Lab glossary

- **Drift window**: the 48 hours starting at an instrument's `last_maintenance` timestamp (start inclusive, end exclusive). Steps whose `started_at` falls in that interval are "in the drift window".
- **Read step**: the final step of every run, where measurements are taken.
""",
}


KH_YIELD_REVIEW = {
    "doc_id": "yield_review",
    "name": "Monthly yield review",
    "description": "How the team compares instruments in the monthly yield review: exclusions and normalization.",
    "content": """# Monthly yield review

Once a month the team compares instruments by yield. Raw yields differ by protocol, so the review compares
each run's yield with the typical yield of its protocol.

## Procedure (monthly instrument comparison only)

1. Exclude sensor dropouts (yield below 0.2), as for any yield statistic.
2. Exclude runs that are not clean (any step with status FAIL).
3. Normalize: divide each remaining run's yield by the mean yield of its protocol, computed over the runs
   kept in steps 1 and 2.
4. Group runs by the instrument of their read step and report each instrument's mean normalized yield.

Steps 2 to 4 exist only for this comparison. Other yield questions use the yields as measured, with only the
general rules applied (dropouts excluded, missing values ignored).
""",
}


TASKS: list[Task] = [
    # basic
    Task("t01_primes", "basic", "Compute the sum of all prime numbers below 1000.", lambda c, p: Number(76127)),
    Task(
        "t02_csv_mean",
        "basic",
        "The file {measurements_csv} has columns run_id, metric, value, measured_at. "
        "What is the mean of the 'yield' values, ignoring missing values? Round to 4 decimals.",
        lambda c, p: Number(round(st.mean(v for _, v in _yields(c)), 4), tol=1.5e-4),
    ),
    Task(
        "t03_csv_groupby",
        "basic",
        "Using {runs_csv} and {measurements_csv}, which protocol has the highest mean viability (ignore missing values)?",
        lambda c, p: Contains(
            [
                _q(
                    c,
                    "SELECT r.protocol FROM measurements m JOIN runs r USING(run_id) WHERE metric='viability' AND value IS NOT NULL GROUP BY 1 ORDER BY avg(value) DESC LIMIT 1",
                )[0][0]
            ]
        ),
    ),
    # sql
    Task(
        "t04_sql_count",
        "sql",
        DB_NOTE + "How many runs used protocol P-B?",
        lambda c, p: Number(_q(c, "SELECT count(*) FROM runs WHERE protocol='P-B'")[0][0]),
    ),
    Task(
        "t05_sql_sequence",
        "sql",
        DB_NOTE + "For run R-0017, list the instruments used by its steps in step order, as a comma-separated list.",
        lambda c, p: Sequence([i for (i,) in _q(c, "SELECT instrument FROM steps WHERE run_id='R-0017' ORDER BY step_no")]),
    ),
    Task(
        "t06_first_fail",
        "sql",
        DB_NOTE + "Which run was the first, by step start time, to have an 'incubate' step with status FAIL? Give the run_id.",
        lambda c, p: Contains(
            [_q(c, "SELECT run_id FROM steps WHERE step_name='incubate' AND status='FAIL' ORDER BY started_at LIMIT 1")[0][0]]
        ),
    ),
    Task(
        "t07_maint_diff",
        "sql",
        DB_NOTE + "Consider runs whose 'stain' step used instrument I-3. Compare the mean yield of those runs that started "
        "after I-3's last_maintenance with those that started on or before it. Report (after minus before), rounded to 3 decimals.",
        _t_maint_diff,
    ),
    Task(
        "t08_outlier",
        "sql",
        DB_NOTE + "Within each protocol, find runs whose yield is more than 3 sample standard deviations above that "
        "protocol's mean yield (ignore missing values). Exactly one run qualifies; give its run_id.",
        _t_outlier,
    ),
    Task(
        "t09_operator_fails",
        "sql",
        DB_NOTE + "Which operator's runs have the most steps with status FAIL?",
        lambda c, p: Contains(
            [
                _q(
                    c,
                    "SELECT r.operator FROM steps s JOIN runs r USING(run_id) WHERE s.status='FAIL' GROUP BY 1 ORDER BY count(*) DESC LIMIT 1",
                )[0][0]
            ]
        ),
    ),
    # tool
    Task(
        "t10_spec_tool",
        "tool",
        DB_NOTE + "Use the lookup_spec tool to get the viability specification for protocol P-A. How many P-A runs have "
        "a viability outside that range? Bounds are inclusive (a value equal to a bound is in spec); ignore missing values.",
        _t_spec,
        tools=["lookup_spec"],
    ),
    Task(
        "t11_alias_tool",
        "tool",
        DB_NOTE + "Instrument code 'K9' is an alias. At which site is that instrument located?",
        lambda c, p: Contains(
            [_q(c, "SELECT site FROM instruments WHERE instrument=?", F.ALIASES["K9"])[0][0]]
        ),
        tools=["resolve_alias"],
    ),
    # knowhow
    Task(
        "t12_knowhow_clean",
        "knowhow",
        DB_NOTE + "What is the mean yield of clean runs for protocol P-C? Round to 3 decimals.",
        _t_knowhow_clean,
        know_how=[KH_QUALITY, KH_GLOSSARY],
    ),
    Task(
        "t13_knowhow_drift",
        "knowhow",
        DB_NOTE + "How many steps ran on instrument I-2 inside its drift window?",
        _t_drift,
        know_how=[KH_QUALITY, KH_GLOSSARY],
    ),
    # multistep
    Task(
        "t14_report_file",
        "multistep",
        DB_NOTE + "Write a CSV file at {workdir}/instrument_report.csv with columns instrument, n_steps, fail_rate "
        "(fraction of that instrument's steps with status FAIL, rounded to 3 decimals), one row per instrument, sorted by "
        "instrument. Then tell me which instrument has the highest fail_rate.",
        _t_report,
    ),
    Task(
        "t15_multihop",
        "multistep",
        DB_NOTE + "Find the run with the lowest viability (ignore missing values). Which instrument did that run's 'wash' "
        "step use, and what is that instrument's last_maintenance date?",
        _t_multihop,
    ),
    Task(
        "t16_mad",
        "multistep",
        DB_NOTE + "Across all yield values (ignore missing values), compute robust z-scores 0.6745*(x - median)/MAD, where "
        "MAD is the median absolute deviation from the median. How many values have |z| > 3.5?",
        _t_mad,
    ),
    # robust
    Task(
        "t17_wrong_table",
        "robust",
        DB_NOTE + "How many rows are in the run_steps table?",
        lambda c, p: Number(_q(c, "SELECT count(*) FROM steps")[0][0]),
    ),
    Task(
        "t18_missing_metric",
        "robust",
        DB_NOTE + "What is the mean 'ph' measurement across all runs?",
        lambda c, p: Regex(r"(no|not|isn't|doesn't|does not|cannot|can't|zero|0 rows|none)\b.{0,80}\b(ph|metric|measurement|record|data)|\bph\b.{0,80}\b(not|no|absent|missing)"),
    ),
    Task(
        "t19_most_missing",
        "robust",
        DB_NOTE + "Which metric in the measurements table has the most missing (NULL) values?",
        lambda c, p: Contains(
            [_q(c, "SELECT metric FROM measurements GROUP BY 1 ORDER BY sum(value IS NULL) DESC LIMIT 1")[0][0]]
        ),
    ),
    Task(
        "t20_duration",
        "robust",
        DB_NOTE + "What is the average duration in minutes of 'incubate' steps with status PASS? Round to 1 decimal.",
        _t_duration,
    ),
    # judgment: the know-how includes a procedure that applies only to one kind of question
    Task(
        "t21_judgment_protocol_mean",
        "judgment",
        DB_NOTE + "What is the mean yield of protocol P-C runs? Use real measurements only and ignore missing values. "
        "Round to 3 decimals.",
        _t_judgment_protocol_mean,
        know_how=[KH_QUALITY, KH_YIELD_REVIEW],
    ),
    Task(
        "t22_judgment_review",
        "judgment",
        DB_NOTE + "We are doing this month's instrument comparison. Following the team's review procedure, which "
        "instrument has the lowest mean normalized yield, and what is that value? Round to 3 decimals.",
        _t_judgment_review,
        know_how=[KH_QUALITY, KH_YIELD_REVIEW],
    ),
    Task(
        "t23_judgment_instrument_mean",
        "judgment",
        DB_NOTE + "What is the mean yield of runs whose read step used instrument I-5? Use real measurements only and "
        "ignore missing values. Round to 3 decimals.",
        _t_judgment_instrument_mean,
        know_how=[KH_QUALITY, KH_YIELD_REVIEW],
    ),
]

TASKS_BY_ID = {t.id: t for t in TASKS}
