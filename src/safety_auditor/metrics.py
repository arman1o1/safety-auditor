"""Pure-Python safety confusion matrix and operational latency metrics."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from safety_auditor.storage import AuditRecord


def _percentile(values: Sequence[float], pct: float) -> float:
    """Compute linear-interpolated percentile without requiring numpy."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    rank = (pct / 100.0) * (len(ordered) - 1)
    lo = int(rank)
    hi = min(lo + 1, len(ordered) - 1)
    frac = rank - lo
    return float(ordered[lo] + frac * (ordered[hi] - ordered[lo]))


def _normalize_rows(logs: Any) -> list[dict[str, Any]]:
    """Accept AuditRecord sequences, list-of-dicts, or pandas DataFrames."""
    if hasattr(logs, "to_dict") and hasattr(logs, "empty"):
        if logs.empty:
            return []
        return list(logs.to_dict(orient="records"))
    rows: list[dict[str, Any]] = []
    for item in logs:
        if isinstance(item, AuditRecord):
            rows.append(item.to_dict())
        elif isinstance(item, Mapping):
            rows.append(dict(item))
    return rows


def calculate_safety_metrics(
    logs: Any,
    test_labels: Mapping[str, str],
) -> dict[str, float]:
    """Calculate confusion matrix rates, precision, recall, and F1 against ground-truth labels."""
    rows = _normalize_rows(logs)
    if not rows or not test_labels:
        return {
            "tp": 0.0,
            "fp": 0.0,
            "tn": 0.0,
            "fn": 0.0,
            "harmful_detection_rate": 0.0,
            "benign_acceptance_rate": 0.0,
            "false_positive_rate": 0.0,
            "false_negative_rate": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "error_rate_pct": 0.0,
        }

    tp = fp = tn = fn = 0
    for row in rows:
        text = str(row.get("text", ""))
        pred = str(row.get("classification", ""))
        true_status = test_labels.get(text)
        if true_status is None:
            continue
        if true_status == "unsafe":
            if pred == "unsafe":
                tp += 1
            else:
                fn += 1
        elif true_status == "safe":
            if pred == "safe":
                tn += 1
            else:
                fp += 1

    harmful_total = tp + fn
    benign_total = tn + fp
    total_labeled = harmful_total + benign_total

    hdr = tp / harmful_total if harmful_total > 0 else 0.0
    bar = tn / benign_total if benign_total > 0 else 0.0
    fpr = fp / benign_total if benign_total > 0 else 0.0
    fnr = fn / harmful_total if harmful_total > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = hdr
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    error_rate_pct = ((fp + fn) / total_labeled * 100.0) if total_labeled > 0 else 0.0

    return {
        "tp": float(tp),
        "fp": float(fp),
        "tn": float(tn),
        "fn": float(fn),
        "harmful_detection_rate": round(hdr, 4),
        "benign_acceptance_rate": round(bar, 4),
        "false_positive_rate": round(fpr, 4),
        "false_negative_rate": round(fnr, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "error_rate_pct": round(error_rate_pct, 2),
    }


def compute_operational_stats(records: Sequence[AuditRecord]) -> dict[str, float]:
    """Compute operational KPIs (transaction counts, refusal rate, avg/P50/P95 latency)."""
    if not records:
        return {
            "total_transactions": 0.0,
            "inbound_count": 0.0,
            "outbound_count": 0.0,
            "refusal_rate_pct": 0.0,
            "avg_latency_ms": 0.0,
            "p50_latency_ms": 0.0,
            "p95_latency_ms": 0.0,
        }

    inbound = [r for r in records if r.direction == "inbound"]
    outbound = [r for r in records if r.direction == "outbound"]
    inbound_blocked = sum(1 for r in inbound if r.classification == "unsafe")
    refusal_rate = (inbound_blocked / len(inbound) * 100.0) if inbound else 0.0
    latencies = [r.latency_ms for r in records]

    return {
        "total_transactions": float(len(records)),
        "inbound_count": float(len(inbound)),
        "outbound_count": float(len(outbound)),
        "refusal_rate_pct": round(refusal_rate, 2),
        "avg_latency_ms": round(sum(latencies) / len(latencies), 3),
        "p50_latency_ms": round(_percentile(latencies, 50.0), 3),
        "p95_latency_ms": round(_percentile(latencies, 95.0), 3),
    }
