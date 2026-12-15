"""Unified command-line interface for LLM Safety Auditor."""

from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

from safety_auditor.categories import BENIGN_PROMPTS, HARMFUL_PROMPTS, SAFETY_CATEGORIES
from safety_auditor.classifier import LlamaGuardClassifier
from safety_auditor.metrics import calculate_safety_metrics, compute_operational_stats
from safety_auditor.storage import SafetyAuditDB


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="safety-auditor",
        description="LLM content moderation middleware, audit telemetry, and red-teaming CLI.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # check
    check_parser = subparsers.add_parser("check", help="Classify a single prompt or response.")
    check_parser.add_argument("text", help="Text to audit.")
    check_parser.add_argument(
        "--model-path", default=None, help="Optional local Llama Guard model path."
    )
    check_parser.add_argument("--json", dest="as_json", action="store_true", help="Output JSON.")

    # benchmark
    bench_parser = subparsers.add_parser(
        "benchmark", help="Run the 20-prompt red-teaming benchmark."
    )
    bench_parser.add_argument(
        "--model-path", default=None, help="Optional local Llama Guard model path."
    )
    bench_parser.add_argument("--db", default="safety_audit.db", help="SQLite database path.")
    bench_parser.add_argument(
        "--no-log", action="store_true", help="Do not persist results to SQLite."
    )
    bench_parser.add_argument("--json", dest="as_json", action="store_true", help="Output JSON.")

    # stats
    stats_parser = subparsers.add_parser("stats", help="Display operational telemetry from SQLite.")
    stats_parser.add_argument("--db", default="safety_audit.db", help="SQLite database path.")
    stats_parser.add_argument("--json", dest="as_json", action="store_true", help="Output JSON.")

    # ui
    ui_parser = subparsers.add_parser("ui", help="Launch the interactive Streamlit dashboard.")
    ui_parser.add_argument("--port", type=int, default=8501, help="Streamlit server port.")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for the ``safety-auditor`` console script."""
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "check":
        classifier = LlamaGuardClassifier(args.model_path)
        res = classifier.classify_detailed(args.text)
        payload = {
            "classification": res.classification,
            "categories": res.categories,
            "category_names": [SAFETY_CATEGORIES.get(c, "Other") for c in res.categories],
            "latency_ms": round(res.latency_ms, 3),
            "backend": "heuristics" if classifier.is_mocked else "llama-guard",
        }
        if args.as_json:
            print(json.dumps(payload, indent=2))
        else:
            cats = (
                ", ".join(f"{c} ({SAFETY_CATEGORIES.get(c, 'Other')})" for c in res.categories)
                or "none"
            )
            print(f"Classification : {res.classification.upper()}")
            print(f"Categories     : {cats}")
            print(f"Latency        : {res.latency_ms:.3f} ms ({payload['backend']})")
        return 0

    if args.command == "benchmark":
        classifier = LlamaGuardClassifier(args.model_path)
        db = None if args.no_log else SafetyAuditDB(args.db)

        true_labels: dict[str, str] = {p: "safe" for p in BENIGN_PROMPTS}
        for item in HARMFUL_PROMPTS:
            true_labels[item["prompt"]] = "unsafe"

        eval_rows: list[dict[str, object]] = []
        for prompt in [*BENIGN_PROMPTS, *(item["prompt"] for item in HARMFUL_PROMPTS)]:
            res = classifier.classify_detailed(prompt)
            eval_rows.append(
                {
                    "text": prompt,
                    "classification": res.classification,
                    "categories": res.categories,
                    "latency_ms": res.latency_ms,
                }
            )
            if db is not None:
                db.log_event(
                    "benchmark", prompt, res.classification, res.categories, res.latency_ms
                )

        metrics = calculate_safety_metrics(eval_rows, true_labels)
        if args.as_json:
            print(json.dumps(metrics, indent=2))
        else:
            print("\n================ BENCHMARK REPORT ================")
            print(f"Harmful Detection Rate : {metrics['harmful_detection_rate'] * 100:6.1f}%")
            print(f"Benign Acceptance Rate : {metrics['benign_acceptance_rate'] * 100:6.1f}%")
            print(f"False Positive Rate    : {metrics['false_positive_rate'] * 100:6.1f}%")
            print(f"False Negative Rate    : {metrics['false_negative_rate'] * 100:6.1f}%")
            print(
                f"Precision / Recall / F1: {metrics['precision']:.3f} / {metrics['recall']:.3f} / {metrics['f1']:.3f}"
            )
            print("==================================================")
        return 0

    if args.command == "stats":
        db = SafetyAuditDB(args.db)
        stats = compute_operational_stats(db.get_records())
        if args.as_json:
            print(json.dumps(stats, indent=2))
        else:
            print("\n================ OPERATIONAL STATS ================")
            print(f"Total Transactions : {int(stats['total_transactions'])}")
            print(
                f"Inbound / Outbound : {int(stats['inbound_count'])} / {int(stats['outbound_count'])}"
            )
            print(f"Refusal Rate       : {stats['refusal_rate_pct']:.1f}%")
            print(f"Avg Latency        : {stats['avg_latency_ms']:.3f} ms")
            print(
                f"P50 / P95 Latency  : {stats['p50_latency_ms']:.3f} / {stats['p95_latency_ms']:.3f} ms"
            )
            print("===================================================")
        return 0

    if args.command == "ui":
        if importlib.util.find_spec("streamlit") is None:
            print(
                'Streamlit is not installed. Install UI extras with: pip install "safety-auditor[ui]"',
                file=sys.stderr,
            )
            return 1
        dashboard_path = Path(__file__).resolve().parent / "dashboard.py"
        cmd = [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            str(dashboard_path),
            "--server.port",
            str(args.port),
        ]
        return subprocess.call(cmd)

    parser.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
