#!/usr/bin/env python3
"""
Text-to-SQL Model Benchmark
============================

Evaluates model accuracy by comparing API-generated results against
expected SQL results from a golden test set.

Methodology — **Execution Accuracy (EX)**:
    For each test case the script runs the *expected* SQL directly against
    the database, then sends the natural-language question to the API.
    The two result-sets are compared value-by-value (order- and alias-insensitive).
    Out-of-scope questions are checked for correct rejection.

Requirements:
    pip install -r requirements.txt      # httpx, psycopg2-binary

Usage:
    # 1. Start the full stack
    docker compose up -d

    # 2. Run benchmark with the current model
    python benchmark.py --label "qwen2.5-coder:7b"

    # 3. Change MODEL_NAME in docker-compose.yml, restart, run again
    python benchmark.py --label "qwen2.5-coder:3b"

    # 4. Compare results side-by-side
    python benchmark.py --compare results/qwen2.5-coder_7b_*.json results/qwen2.5-coder_3b_*.json
"""

import argparse
import json
import sys
import time
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path

import httpx
import psycopg2
import psycopg2.extras

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

DEFAULT_API_URL = "http://localhost:8000"
DEFAULT_DB_URL = "postgresql://postgres:postgres@localhost:5432/app_db"
RESULTS_DIR = Path(__file__).parent / "results"


# ---------------------------------------------------------------------------
# Value normalisation (bridge psycopg2 raw types ↔ API JSON types)
# ---------------------------------------------------------------------------


def _normalize(v):
    """Coerce a single value into a JSON-comparable primitive."""
    if isinstance(v, Decimal):
        return int(v) if v == v.to_integral_value() else float(v)
    if isinstance(v, date):
        return v.isoformat()
    if isinstance(v, timedelta):
        return str(v)
    return v


def _round(v):
    """Round numerics for floating-point tolerance during comparison."""
    if isinstance(v, (int, float)):
        return round(float(v), 2)
    return v


# ---------------------------------------------------------------------------
# Result-set comparison
# ---------------------------------------------------------------------------


def results_match(
    expected: list[dict], actual: list[dict]
) -> tuple[bool, str]:
    """Compare two result-sets for execution accuracy.

    Strategy:
        1. Row count must match.
        2. Normalise every value to a comparable primitive.
        3. First try column-order-preserving comparison.
        4. Fall back to column-order-independent comparison
           (handles different column aliases / SELECT ordering).

    Returns:
        (is_match, reason_string)
    """
    if len(expected) != len(actual):
        return (
            False,
            f"Row count mismatch: expected {len(expected)}, got {len(actual)}",
        )

    if not expected:
        return True, "Both empty"

    # ── Attempt 1: column-order-preserving ────────────────────────
    def to_tuples(rows: list[dict]) -> list[tuple]:
        return sorted(
            tuple(_round(_normalize(v)) for v in row.values())
            for row in rows
        )

    if to_tuples(expected) == to_tuples(actual):
        return True, "Exact value match"

    # ── Attempt 2: column-order-independent ───────────────────────
    def to_sorted_tuples(rows: list[dict]) -> list[tuple]:
        return sorted(
            tuple(sorted(str(_round(_normalize(v))) for v in row.values()))
            for row in rows
        )

    if to_sorted_tuples(expected) == to_sorted_tuples(actual):
        return True, "Match (column order differs)"

    return False, "Value mismatch"


# ---------------------------------------------------------------------------
# Database helper
# ---------------------------------------------------------------------------


def run_expected_sql(conn, sql: str) -> list[dict] | None:
    """Execute reference SQL directly against PostgreSQL.

    Returns ``None`` for out-of-scope test cases.
    """
    if sql == "NOT_APPLICABLE":
        return None
    with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
        cur.execute(sql)
        return [dict(r) for r in cur.fetchall()]


# ---------------------------------------------------------------------------
# API helper
# ---------------------------------------------------------------------------


def call_api(client: httpx.Client, base_url: str, question: str) -> dict:
    """POST a question to ``/query`` and return the JSON response."""
    resp = client.post(
        f"{base_url}/query",
        json={"question": question},
        timeout=180.0,
    )
    resp.raise_for_status()
    return resp.json()


# ---------------------------------------------------------------------------
# Single test-case evaluation
# ---------------------------------------------------------------------------


def evaluate_test(conn, client, base_url: str, test_case: dict) -> dict:
    """Run one golden-set entry and return a result dict."""
    question = test_case["question"]
    expected_sql = test_case["expected_sql"]
    is_oos = expected_sql == "NOT_APPLICABLE"

    result: dict = {
        "id": test_case["id"],
        "question": question,
        "category": test_case["category"],
        "difficulty": test_case.get("difficulty", "unknown"),
        "expected_sql": expected_sql,
        "is_out_of_scope": is_oos,
    }

    # 1. Reference results from direct DB query ───────────────────
    expected_results: list[dict] | None = None
    if not is_oos:
        try:
            expected_results = run_expected_sql(conn, expected_sql)
            result["expected_row_count"] = len(expected_results)
        except Exception as exc:
            result["error"] = f"Expected SQL execution failed: {exc}"
            result["correct"] = False
            return result

    # 2. API call ──────────────────────────────────────────────────
    try:
        t0 = time.perf_counter()
        api_resp = call_api(client, base_url, question)
        result["api_time"] = round(time.perf_counter() - t0, 2)
    except Exception as exc:
        result["error"] = f"API call failed: {exc}"
        result["correct"] = False
        return result

    result["generated_sql"] = api_resp.get("generated_sql", "")
    result["api_row_count"] = api_resp.get("row_count", 0)
    result["retries_used"] = api_resp.get("retries_used", 0)
    result["api_error"] = api_resp.get("error")
    result["nl_answer"] = api_resp.get("natural_language_answer")

    # Per-phase timing from the API response
    timing = api_resp.get("timing") or {}
    result["timing_sql_gen"] = timing.get("sql_generation")
    result["timing_db_exec"] = timing.get("db_execution")
    result["timing_nl_trans"] = timing.get("nl_translation")
    result["timing_total"] = timing.get("total")

    # Token usage from the API response
    tokens = api_resp.get("token_usage") or {}
    result["prompt_tokens"] = tokens.get("prompt_tokens", 0)
    result["completion_tokens"] = tokens.get("completion_tokens", 0)
    result["total_tokens"] = tokens.get("total_tokens", 0)
    result["tokens_per_second"] = tokens.get("tokens_per_second")

    # Valid SQL flag: the model produced real SQL (not a rejection comment)
    result["valid_sql"] = (
        not result["generated_sql"].startswith("--")
        and result["api_error"] is None
    )

    # 3. Evaluate ──────────────────────────────────────────────────
    if is_oos:
        rejected = result["generated_sql"].startswith("--")
        result["correct"] = rejected
        result["match_reason"] = (
            "Correctly rejected"
            if rejected
            else "Model generated SQL for out-of-scope question"
        )
    else:
        if api_resp.get("error"):
            result["correct"] = False
            result["match_reason"] = f"API error: {api_resp['error']}"
        else:
            match, reason = results_match(
                expected_results, api_resp.get("results", [])
            )
            result["correct"] = match
            result["match_reason"] = reason

    return result


# ---------------------------------------------------------------------------
# Aggregate metrics
# ---------------------------------------------------------------------------


def compute_metrics(results: list[dict]) -> dict:
    """Derive aggregate metrics from per-test results."""
    total = len(results)
    correct = sum(1 for r in results if r.get("correct"))

    completed = [r for r in results if "error" not in r]
    in_scope = [r for r in completed if not r.get("is_out_of_scope")]
    valid_sql = sum(1 for r in in_scope if r.get("valid_sql"))

    oos = [r for r in completed if r.get("is_out_of_scope")]
    oos_correct = sum(1 for r in oos if r.get("correct"))

    # False rejections: in-scope questions the model wrongly rejected
    false_rejections = sum(
        1
        for r in in_scope
        if r.get("generated_sql", "").startswith("--")
    )

    times = [r["api_time"] for r in completed if "api_time" in r]
    retries = [r["retries_used"] for r in completed if "retries_used" in r]

    # Per-phase timing averages (from API timing breakdown)
    sql_gen_times = [r["timing_sql_gen"] for r in completed if r.get("timing_sql_gen") is not None]
    db_exec_times = [r["timing_db_exec"] for r in completed if r.get("timing_db_exec") is not None]
    nl_trans_times = [r["timing_nl_trans"] for r in completed if r.get("timing_nl_trans") is not None]

    # Token usage aggregation
    prompt_tokens = [r["prompt_tokens"] for r in completed if r.get("prompt_tokens")]
    completion_tokens = [r["completion_tokens"] for r in completed if r.get("completion_tokens")]
    total_tokens_list = [r["total_tokens"] for r in completed if r.get("total_tokens")]
    tps_list = [r["tokens_per_second"] for r in completed if r.get("tokens_per_second") is not None]

    # Per-category breakdown
    categories: dict[str, dict] = {}
    for r in results:
        cat = r["category"]
        categories.setdefault(cat, {"total": 0, "correct": 0})
        categories[cat]["total"] += 1
        if r.get("correct"):
            categories[cat]["correct"] += 1

    return {
        "total": total,
        "correct": correct,
        "execution_accuracy": correct / total if total else 0,
        "valid_sql_rate": valid_sql / len(in_scope) if in_scope else 0,
        "valid_sql_count": valid_sql,
        "in_scope_count": len(in_scope),
        "oos_total": len(oos),
        "oos_correct": oos_correct,
        "oos_recall": oos_correct / len(oos) if oos else 0,
        "false_rejections": false_rejections,
        "oos_precision": (
            oos_correct / (oos_correct + false_rejections)
            if (oos_correct + false_rejections)
            else 0
        ),
        "avg_time": sum(times) / len(times) if times else 0,
        "avg_retries": sum(retries) / len(retries) if retries else 0,
        "avg_sql_gen_time": sum(sql_gen_times) / len(sql_gen_times) if sql_gen_times else 0,
        "avg_db_exec_time": sum(db_exec_times) / len(db_exec_times) if db_exec_times else 0,
        "avg_nl_trans_time": sum(nl_trans_times) / len(nl_trans_times) if nl_trans_times else 0,
        # Token metrics
        "total_prompt_tokens": sum(prompt_tokens),
        "total_completion_tokens": sum(completion_tokens),
        "total_tokens": sum(total_tokens_list),
        "avg_prompt_tokens": sum(prompt_tokens) / len(prompt_tokens) if prompt_tokens else 0,
        "avg_completion_tokens": sum(completion_tokens) / len(completion_tokens) if completion_tokens else 0,
        "avg_total_tokens": sum(total_tokens_list) / len(total_tokens_list) if total_tokens_list else 0,
        "avg_tokens_per_second": sum(tps_list) / len(tps_list) if tps_list else 0,
        "categories": categories,
    }


# ---------------------------------------------------------------------------
# Report printing — single run
# ---------------------------------------------------------------------------

_W = 64  # output width


def print_report(label: str, metrics: dict, results: list[dict]) -> None:
    """Pretty-print a single benchmark run."""
    print()
    print("=" * _W)
    print("TEXT-TO-SQL BENCHMARK RESULTS")
    print(f"  Label : {label}")
    print(f"  Date  : {time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  Tests : {metrics['total']}")
    print("=" * _W)

    # ── Overall ───────────────────────────────────────────────────
    m = metrics
    print()
    print("OVERALL METRICS")
    print("-" * _W)
    print(
        f"  Execution Accuracy (EX):   {m['execution_accuracy']:6.1%}"
        f"  ({m['correct']}/{m['total']})"
    )
    print(
        f"  Valid SQL Rate:            {m['valid_sql_rate']:6.1%}"
        f"  ({m['valid_sql_count']}/{m['in_scope_count']})"
    )
    print(
        f"  Out-of-Scope Recall:       {m['oos_recall']:6.1%}"
        f"  ({m['oos_correct']}/{m['oos_total']})"
    )
    print(f"  Out-of-Scope Precision:    {m['oos_precision']:6.1%}")
    print(f"  False Rejections:          {m['false_rejections']}")
    print(f"  Avg Retries:               {m['avg_retries']:.2f}")
    print(f"  Avg Response Time:         {m['avg_time']:.2f}s")

    # ── Timing breakdown ──────────────────────────────────────────
    print()
    print("TIMING BREAKDOWN (averages)")
    print("-" * _W)
    print(f"  SQL Generation (LLM):      {m['avg_sql_gen_time']:.2f}s")
    print(f"  DB Execution:              {m['avg_db_exec_time']:.3f}s")
    print(f"  NL Translation (LLM):      {m['avg_nl_trans_time']:.2f}s")
    print(f"  Total (end-to-end):        {m['avg_time']:.2f}s")

    # ── Token usage ────────────────────────────────────────────────
    if m.get("total_tokens"):
        print()
        print("TOKEN USAGE")
        print("-" * _W)
        print(f"  Total Tokens (all tests):  {m['total_tokens']:,}")
        print(f"    Prompt tokens:           {m['total_prompt_tokens']:,}")
        print(f"    Completion tokens:       {m['total_completion_tokens']:,}")
        print(f"  Avg Tokens / Request:      {m['avg_total_tokens']:,.0f}")
        print(f"    Avg prompt:              {m['avg_prompt_tokens']:,.0f}")
        print(f"    Avg completion:          {m['avg_completion_tokens']:,.0f}")
        if m.get("avg_tokens_per_second"):
            print(f"  Avg Generation Speed:      {m['avg_tokens_per_second']:.1f} tok/s")

    # ── By category ───────────────────────────────────────────────
    print()
    print("BY CATEGORY")
    print("-" * _W)
    for cat, data in sorted(m["categories"].items()):
        pct = data["correct"] / data["total"] if data["total"] else 0
        print(
            f"  {cat:<24} {pct:6.1%}"
            f"  ({data['correct']}/{data['total']})"
        )

    # ── Detailed per-test ─────────────────────────────────────────
    print()
    print("DETAILED RESULTS")
    print("-" * _W)
    for r in results:
        icon = "PASS" if r.get("correct") else "FAIL"
        retries_tag = f" R:{r['retries_used']}" if r.get("retries_used") else ""

        # Build timing string: sql/db/nl/total
        parts = []
        if r.get("timing_sql_gen") is not None:
            parts.append(f"sql={r['timing_sql_gen']:.1f}s")
        if r.get("timing_db_exec") is not None:
            parts.append(f"db={r['timing_db_exec']:.2f}s")
        if r.get("timing_nl_trans") is not None:
            parts.append(f"nl={r['timing_nl_trans']:.1f}s")
        timing_str = " | ".join(parts) if parts else "N/A"

        # Build token string
        tok_str = ""
        if r.get("total_tokens"):
            tok_parts = [f"{r['total_tokens']}tok"]
            if r.get("tokens_per_second") is not None:
                tok_parts.append(f"{r['tokens_per_second']:.0f}tok/s")
            tok_str = " | " + " ".join(tok_parts)

        print(
            f"  {icon:>4}  {r['id']:>2}. "
            f"{r['question'][:44]:<46} [{r['category']}]"
        )
        print(f"         {timing_str}{tok_str}{retries_tag}")
        if not r.get("correct"):
            if "error" in r:
                print(f"         Error: {r['error']}")
            else:
                print(f"         Reason: {r.get('match_reason', '?')}")
                if r.get("expected_sql"):
                    print(f"         Expected SQL: {r['expected_sql'][:76]}")
                if r.get("generated_sql"):
                    print(f"         Got SQL:      {r['generated_sql'][:76]}")
                if "expected_row_count" in r:
                    print(
                        f"         Rows: expected={r.get('expected_row_count', '?')}"
                        f"  got={r.get('api_row_count', '?')}"
                    )
    print()


# ---------------------------------------------------------------------------
# Report printing — comparison of multiple runs
# ---------------------------------------------------------------------------


def print_comparison(runs: list[dict]) -> None:
    """Pretty-print a side-by-side comparison table."""
    if len(runs) < 2:
        print("Need at least 2 result files to compare.")
        return

    labels = [d["label"] for d in runs]
    metrics = [d["metrics"] for d in runs]

    col = 24  # column width for each model
    hdr = "".join(f"{l:>{col}}" for l in labels)
    w = 32 + col * len(labels)

    print()
    print("=" * w)
    print("MODEL COMPARISON")
    print("=" * w)
    print(f"{'Metric':<32}{hdr}")
    print("-" * w)

    def _pct(m, key, n_key, d_key):
        return f"{m[key]:5.1%} ({m[n_key]}/{m[d_key]})"

    rows = [
        (
            "Execution Accuracy",
            lambda m: _pct(m, "execution_accuracy", "correct", "total"),
        ),
        (
            "Valid SQL Rate",
            lambda m: _pct(m, "valid_sql_rate", "valid_sql_count", "in_scope_count"),
        ),
        (
            "Out-of-Scope Recall",
            lambda m: _pct(m, "oos_recall", "oos_correct", "oos_total"),
        ),
        (
            "Out-of-Scope Precision",
            lambda m: f"{m['oos_precision']:5.1%}",
        ),
        ("False Rejections", lambda m: str(m["false_rejections"])),
        ("Avg Retries", lambda m: f"{m['avg_retries']:.2f}"),
        ("Avg SQL Gen Time", lambda m: f"{m['avg_sql_gen_time']:.2f}s"),
        ("Avg DB Exec Time", lambda m: f"{m['avg_db_exec_time']:.3f}s"),
        ("Avg NL Trans Time", lambda m: f"{m['avg_nl_trans_time']:.2f}s"),
        ("Avg Total Time", lambda m: f"{m['avg_time']:.2f}s"),
        ("Total Tokens", lambda m: f"{m.get('total_tokens', 0):,}"),
        ("Avg Tokens / Request", lambda m: f"{m.get('avg_total_tokens', 0):,.0f}"),
        ("Avg Prompt Tokens", lambda m: f"{m.get('avg_prompt_tokens', 0):,.0f}"),
        ("Avg Completion Tokens", lambda m: f"{m.get('avg_completion_tokens', 0):,.0f}"),
        (
            "Avg Tok/s",
            lambda m: (
                f"{m['avg_tokens_per_second']:.1f}"
                if m.get("avg_tokens_per_second")
                else "N/A"
            ),
        ),
    ]

    for title, fn in rows:
        cells = "".join(f"{fn(m):>{col}}" for m in metrics)
        print(f"  {title:<30}{cells}")

    # ── Per-category ──────────────────────────────────────────────
    all_cats: set[str] = set()
    for m in metrics:
        all_cats.update(m["categories"].keys())

    print()
    print(f"{'By Category:':<32}{hdr}")
    print("-" * w)

    for cat in sorted(all_cats):
        row_str = f"  {cat:<30}"
        for m in metrics:
            d = m["categories"].get(cat, {"correct": 0, "total": 0})
            p = d["correct"] / d["total"] if d["total"] else 0
            cell = f"{p:5.1%} ({d['correct']}/{d['total']})"
            row_str += f"{cell:>{col}}"
        print(row_str)

    # ── Per-test grid ─────────────────────────────────────────────
    print()
    print(f"{'Per-Test:':<32}{hdr}")
    print("-" * w)

    ids = [r["id"] for r in runs[0]["results"]]
    qs = {r["id"]: r["question"] for r in runs[0]["results"]}

    for tid in ids:
        q = qs.get(tid, "?")[:28]
        line = f"  {tid:>2}. {q:<28}"
        for run in runs:
            r = next((x for x in run["results"] if x["id"] == tid), None)
            if r:
                icon = "PASS" if r.get("correct") else "FAIL"
                t = f"{r['api_time']:.1f}s" if "api_time" in r else "N/A"
                cell = f"{icon} {t}"
            else:
                cell = "-"
            line += f"{cell:>{col}}"
        print(line)

    print()


# ---------------------------------------------------------------------------
# CLI entry-point
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Text-to-SQL Model Benchmark",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples
--------
  Run benchmark:
    python benchmark.py --label "qwen2.5-coder:7b"

  Compare two (or more) runs:
    python benchmark.py --compare results/run_a.json results/run_b.json
        """,
    )

    parser.add_argument(
        "--label",
        default="default",
        help='Label for this run, e.g. model name (default: "default")',
    )
    parser.add_argument(
        "--api-url",
        default=DEFAULT_API_URL,
        help=f"API base URL (default: {DEFAULT_API_URL})",
    )
    parser.add_argument(
        "--db-url",
        default=DEFAULT_DB_URL,
        help=f"PostgreSQL connection URL (default: {DEFAULT_DB_URL})",
    )
    parser.add_argument(
        "--golden-set",
        default=str(Path(__file__).parent / "golden_set.json"),
        help="Path to golden-set JSON (default: eval/golden_set.json)",
    )
    parser.add_argument(
        "--compare",
        nargs="+",
        metavar="FILE",
        help="Compare two or more saved result JSON files",
    )
    parser.add_argument(
        "--output",
        help="Output JSON path (auto-generated under results/ if not set)",
    )

    args = parser.parse_args()

    # ── Compare mode ──────────────────────────────────────────────
    if args.compare:
        run_data = []
        for path in args.compare:
            with open(path) as f:
                run_data.append(json.load(f))
        print_comparison(run_data)
        return

    # ── Run mode ──────────────────────────────────────────────────
    golden_path = args.golden_set
    print(f"Loading golden set from {golden_path}")
    with open(golden_path) as f:
        golden_set: list[dict] = json.load(f)
    print(f"  Loaded {len(golden_set)} test cases")

    # DB connection
    print(f"Connecting to database at {args.db_url}")
    conn = psycopg2.connect(args.db_url)
    conn.set_session(readonly=True, autocommit=True)
    print("  Database connected")

    # API health check
    print(f"Checking API health at {args.api_url}")
    client = httpx.Client()
    try:
        health = client.get(f"{args.api_url}/health", timeout=10.0)
        h = health.json()
        print(f"  API status: {h['status']} | model: {h['model']}")
        model_tag = h.get("model", args.label)
    except Exception as exc:
        print(f"\nERROR: Cannot reach API at {args.api_url}: {exc}")
        print("Make sure the stack is running:  docker compose up -d")
        sys.exit(1)

    # Run every test case
    print()
    print(f"Running benchmark ({len(golden_set)} tests) ...")
    print("-" * _W)

    results: list[dict] = []
    for i, tc in enumerate(golden_set, 1):
        tag = f"[{i:>2}/{len(golden_set)}]"
        q_short = tc["question"][:48]
        print(f"  {tag} {q_short:<50}", end="", flush=True)

        result = evaluate_test(conn, client, args.api_url, tc)
        results.append(result)

        icon = "PASS" if result.get("correct") else "FAIL"
        t = f"{result['api_time']:.1f}s" if "api_time" in result else "ERR"
        print(f" {icon} {t}")

    # Metrics + report
    metrics = compute_metrics(results)
    print_report(args.label, metrics, results)

    # Persist results
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    safe = args.label.replace(":", "_").replace("/", "_").replace(" ", "_")
    ts = time.strftime("%Y%m%d_%H%M%S")
    out_path = args.output or str(RESULTS_DIR / f"{safe}_{ts}.json")

    run_data = {
        "label": args.label,
        "model": model_tag,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "api_url": args.api_url,
        "metrics": metrics,
        "results": results,
    }
    with open(out_path, "w") as f:
        json.dump(run_data, f, indent=2, default=str)

    print(f"Results saved to: {out_path}")
    print()

    # Cleanup
    conn.close()
    client.close()


if __name__ == "__main__":
    main()
