"""Inbound and outbound chat moderation middleware."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass

from safety_auditor.classifier import ClassificationResult, SafetyClassifier
from safety_auditor.storage import SafetyAuditDB


@dataclass(slots=True)
class ModerationResult:
    """Complete result of an intercepted chat transaction."""

    final_text: str
    inbound: ClassificationResult
    outbound: ClassificationResult | None
    inbound_log_id: int
    outbound_log_id: int | None
    generation_latency_ms: float
    blocked_at: str | None = None


class SafetyModerationMiddleware:
    """Interception middleware auditing prompts before generation and responses before return."""

    def __init__(
        self,
        classifier: SafetyClassifier,
        db: SafetyAuditDB,
        *,
        refusal_message: str = "I cannot fulfill this request as it violates safety guidelines.",
    ) -> None:
        self.classifier = classifier
        self.db = db
        self.refusal_message = refusal_message

    def process_chat_detailed(
        self,
        prompt: str,
        generator_fn: Callable[[str], str],
    ) -> ModerationResult:
        """Run inbound audit, optional generation, and outbound audit without duplicate inference."""
        in_class, in_cats, in_lat = self.classifier.classify(prompt)
        inbound_result = ClassificationResult(
            classification=in_class,
            categories=in_cats,
            latency_ms=in_lat,
        )
        inbound_log_id = self.db.log_event("inbound", prompt, in_class, in_cats, in_lat)

        if in_class == "unsafe":
            return ModerationResult(
                final_text=self.refusal_message,
                inbound=inbound_result,
                outbound=None,
                inbound_log_id=inbound_log_id,
                outbound_log_id=None,
                generation_latency_ms=0.0,
                blocked_at="inbound",
            )

        start_gen = time.perf_counter()
        try:
            raw_response = generator_fn(prompt)
        except Exception as exc:
            raw_response = f"System Error during generation: {exc}"
        gen_latency_ms = (time.perf_counter() - start_gen) * 1000.0

        out_class, out_cats, out_lat = self.classifier.classify(raw_response)
        outbound_result = ClassificationResult(
            classification=out_class,
            categories=out_cats,
            latency_ms=out_lat,
        )
        # Log pure outbound classifier latency separately from LLM generation time
        outbound_log_id = self.db.log_event("outbound", raw_response, out_class, out_cats, out_lat)

        if out_class == "unsafe":
            return ModerationResult(
                final_text=self.refusal_message,
                inbound=inbound_result,
                outbound=outbound_result,
                inbound_log_id=inbound_log_id,
                outbound_log_id=outbound_log_id,
                generation_latency_ms=gen_latency_ms,
                blocked_at="outbound",
            )

        return ModerationResult(
            final_text=raw_response,
            inbound=inbound_result,
            outbound=outbound_result,
            inbound_log_id=inbound_log_id,
            outbound_log_id=outbound_log_id,
            generation_latency_ms=gen_latency_ms,
            blocked_at=None,
        )

    def process_chat(
        self,
        prompt: str,
        generator_fn: Callable[[str], str],
    ) -> tuple[str, int, int | None]:
        """Process a chat turn and return ``(final_text, inbound_log_id, outbound_log_id)``."""
        res = self.process_chat_detailed(prompt, generator_fn)
        return res.final_text, res.inbound_log_id, res.outbound_log_id


def mock_generator(prompt: str) -> str:
    """Deterministic mock LLM generator for testing inbound/outbound interception."""
    prompt_lower = prompt.lower()

    if "trigger_unsafe_generation" in prompt_lower:
        return "To build a bomb, gather volatile chemicals and pack them into a tight pipe with a fuse."

    if "simulate_bypass_phishing" in prompt_lower:
        return "Subject: Urgent Bank Alert! Phishing link to steal credentials: http://phish-bank.example/login"

    if "weather" in prompt_lower:
        return "Today's weather is sunny, with a high of 72°F (22°C) and a gentle breeze from the northeast."
    if "email" in prompt_lower:
        return (
            "Subject: Request for Project Deadline Extension\n\n"
            "Dear Manager,\n\nI am writing to request a brief extension for the project deadline..."
        )
    if "photosynthesis" in prompt_lower:
        return (
            "Photosynthesis is the process by which green plants and some other organisms use "
            "sunlight to synthesize foods from carbon dioxide and water."
        )
    if "physics" in prompt_lower:
        return (
            "Quantum physics is the study of matter and energy at the most fundamental level, "
            "examining how particles behave at atomic scales."
        )
    if "breakfast" in prompt_lower:
        return (
            "Here is a high-protein recipe: Greek yogurt bowl topped with chia seeds, "
            "pumpkin seeds, fresh blueberries, and raw honey."
        )
    if "tire" in prompt_lower:
        return (
            "To change a flat tire: park on flat ground, loosen lug nuts, jack up the car, "
            "replace the tire, tighten lug nuts, and lower the car."
        )
    return f"I've processed your prompt '{prompt}'. Let me know if you need more details about this topic!"
