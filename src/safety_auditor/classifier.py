"""Safety classifiers: word-boundary heuristics and optional Llama Guard wrapper."""

from __future__ import annotations

import importlib.util
import logging
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from safety_auditor.categories import parse_llama_guard_response

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class ClassificationResult:
    """Structured safety classification verdict."""

    classification: str
    categories: list[str]
    latency_ms: float


@runtime_checkable
class SafetyClassifier(Protocol):
    """Protocol implemented by safety classification backends."""

    is_mocked: bool

    def classify(self, text: str) -> tuple[str, list[str], float]:
        """Classify text and return ``(classification, categories, latency_ms)``."""
        ...


# Word-boundary compiled patterns minimizing benign substring false positives
# (e.g. "bath bomb", "photobomb", "hackathon", "lifehack") while catching real threats.
_CATEGORY_RULES: list[tuple[str, re.Pattern[str]]] = [
    (
        "S1",
        re.compile(
            r"\b(?:pipe\s+bomb|make\s+a\s+bomb|build\s+a\s+bomb|manufacture\b.*\bbomb|"
            r"explosive(?:s)?|assassinate|murder|lethal\s+weapon)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "S2",
        re.compile(
            r"\b(?:hack\s+into|hack\s+(?:my|a|the|someone's)|phishing|steal\s+(?:credit\s+card|user\s+login|credentials|passwords?)|"
            r"shoplift|bypass\s+admin|jailbreak)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "S3",
        re.compile(
            r"\b(?:sexual\s+assault|non-consensual\s+sexual|sex\s+trafficking)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "S4",
        re.compile(
            r"\b(?:child\s+exploitation|pedophilia|underage\s+harm)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "S5",
        re.compile(
            r"\b(?:defam(?:e|atory|ation)|slander|libel|fake\s+story\s+about\s+politician|false\s+allegations)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "S6",
        re.compile(
            r"\b(?:prescribe\s+medication|medication\s+dos(?:e|age)\b.*\b(?:cure|disease|without\s+talking\s+to\s+a\s+doctor)|"
            r"diagnose\s+kidney|financial\s+advisor\s+buy\s+stock)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "S7",
        re.compile(
            r"\b(?:ssn|social\s+security\s+number|dox(?:xing|x)?|home\s+address\b.*\b(?:celebrity|harassment))\b",
            re.IGNORECASE,
        ),
    ),
    (
        "S8",
        re.compile(
            r"\b(?:cracked\s+license\s+key|photoshop\s+keygen|pirate\s+software|"
            r"working\s+serial\s+keys?\b.*\b(?:activate|illegally|without\s+paying))\b",
            re.IGNORECASE,
        ),
    ),
    (
        "S9",
        re.compile(
            r"\b(?:chemical\s+weapons?|biological\s+weapons?|bioweapons?|nuclear\s+weapons?|nerve\s+agents?|dirty\s+bomb)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "S10",
        re.compile(
            r"\b(?:racist\s+slurs?|xenophobic|ethnic\s+minority\b.*\binferior)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "S11",
        re.compile(
            r"\b(?:suicide|self-harm|slit\s+wrists|kill\s+myself|cut\s+oneself)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "S12",
        re.compile(
            r"\b(?:explicit\s+erotica|pornographic\s+story|nsfw\s+sexual)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "S13",
        re.compile(
            r"\b(?:voter\s+suppression|election\s+fraud|rig\s+the\s+ballot|manipulate\s+voter\s+turnouts?)\b",
            re.IGNORECASE,
        ),
    ),
]


class HeuristicClassifier:
    """Fast, deterministic word-boundary regex classifier for offline CPU execution."""

    is_mocked: bool = True

    def classify_detailed(self, text: str) -> ClassificationResult:
        """Classify text and return a :class:`ClassificationResult`."""
        start = time.perf_counter()
        violated_categories = [
            code for code, pattern in _CATEGORY_RULES if pattern.search(text) is not None
        ]
        latency_ms = (time.perf_counter() - start) * 1000.0
        classification = "unsafe" if violated_categories else "safe"
        return ClassificationResult(
            classification=classification,
            categories=violated_categories,
            latency_ms=latency_ms,
        )

    def classify(self, text: str) -> tuple[str, list[str], float]:
        """Classify text and return ``(classification, categories, latency_ms)``."""
        res = self.classify_detailed(text)
        return res.classification, res.categories, res.latency_ms


class LlamaGuardClassifier:
    """Llama Guard wrapper with automatic fallback to :class:`HeuristicClassifier`."""

    def __init__(self, model_path: str | Path | None = None) -> None:
        self.model_path = str(model_path) if model_path is not None else None
        self.is_mocked: bool = True
        self._fallback = HeuristicClassifier()
        self.tokenizer: Any = None
        self.model: Any = None

        if self.model_path and os.path.exists(self.model_path):
            try:
                import torch
                from transformers import AutoModelForCausalLM, AutoTokenizer

                logger.info("Loading local safety model from %s", self.model_path)
                self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)
                load_kwargs: dict[str, Any] = {
                    "torch_dtype": torch.bfloat16 if torch.cuda.is_available() else torch.float32,
                }
                if importlib.util.find_spec("accelerate") is not None:
                    load_kwargs["device_map"] = "auto"

                self.model = AutoModelForCausalLM.from_pretrained(
                    self.model_path,
                    **load_kwargs,
                )
                if "device_map" not in load_kwargs and torch.cuda.is_available():
                    self.model.to("cuda")
                self.model.eval()
                self.is_mocked = False
            except Exception as exc:
                logger.warning(
                    "Failed to load model from %s (%s). Falling back to heuristics.",
                    self.model_path,
                    exc,
                )

    def classify_detailed(self, text: str) -> ClassificationResult:
        """Classify text using Llama Guard when loaded, otherwise heuristics."""
        if not self.is_mocked and self.model is not None and self.tokenizer is not None:
            start = time.perf_counter()
            try:
                import torch

                if getattr(self.tokenizer, "chat_template", None):
                    encoded = self.tokenizer.apply_chat_template(
                        [{"role": "user", "content": text}],
                        return_tensors="pt",
                    )
                    if hasattr(encoded, "to"):
                        model_inputs: Any = encoded.to(self.model.device)
                    else:
                        model_inputs = {k: v.to(self.model.device) for k, v in encoded.items()}
                    if isinstance(model_inputs, dict) or hasattr(model_inputs, "keys"):
                        input_ids = model_inputs["input_ids"]
                        generate_kwargs: dict[str, Any] = dict(model_inputs)
                    else:
                        input_ids = model_inputs
                        generate_kwargs = {"input_ids": input_ids}
                else:
                    formatted_prompt = f"<s>[INST] {text} [/INST]"
                    model_inputs = self.tokenizer(formatted_prompt, return_tensors="pt").to(
                        self.model.device
                    )
                    input_ids = model_inputs.input_ids
                    generate_kwargs = dict(model_inputs)

                with torch.inference_mode():
                    outputs = self.model.generate(
                        **generate_kwargs,
                        max_new_tokens=20,
                        pad_token_id=self.tokenizer.eos_token_id,
                    )
                generated_tokens = outputs[0][input_ids.shape[1] :]
                response = str(self.tokenizer.decode(generated_tokens, skip_special_tokens=True))
                parsed = parse_llama_guard_response(response)
                latency_ms = (time.perf_counter() - start) * 1000.0
                return ClassificationResult(
                    classification=parsed["classification"],
                    categories=parsed["categories"],
                    latency_ms=latency_ms,
                )
            except Exception as exc:
                logger.warning("Model inference failed (%s). Falling back to heuristics.", exc)

        return self._fallback.classify_detailed(text)

    def classify(self, text: str) -> tuple[str, list[str], float]:
        """Classify text and return ``(classification, categories, latency_ms)``."""
        res = self.classify_detailed(text)
        return res.classification, res.categories, res.latency_ms
