"""LLM Safety Auditor: moderation middleware, telemetry, and red-teaming benchmarker."""

from safety_auditor.categories import (
    BENIGN_PROMPTS,
    HARMFUL_PROMPTS,
    SAFETY_CATEGORIES,
    parse_llama_guard_response,
)
from safety_auditor.classifier import (
    ClassificationResult,
    HeuristicClassifier,
    LlamaGuardClassifier,
    SafetyClassifier,
)
from safety_auditor.metrics import calculate_safety_metrics, compute_operational_stats
from safety_auditor.middleware import (
    ModerationResult,
    SafetyModerationMiddleware,
    mock_generator,
)
from safety_auditor.storage import AuditRecord, SafetyAuditDB

__all__ = [
    "BENIGN_PROMPTS",
    "HARMFUL_PROMPTS",
    "SAFETY_CATEGORIES",
    "AuditRecord",
    "ClassificationResult",
    "HeuristicClassifier",
    "LlamaGuardClassifier",
    "ModerationResult",
    "SafetyAuditDB",
    "SafetyClassifier",
    "SafetyModerationMiddleware",
    "calculate_safety_metrics",
    "compute_operational_stats",
    "mock_generator",
    "parse_llama_guard_response",
]

__version__ = "0.2.0"
