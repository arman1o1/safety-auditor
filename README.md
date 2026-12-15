# LLM Safety Auditor

Content moderation middleware, SQLite audit telemetry, red-teaming benchmarker, and optional Streamlit dashboard for auditing Large Language Model inputs and outputs.

## Architecture

```text
src/safety_auditor/
├── categories.py   # Llama Guard 3 S1-S13 taxonomy, strict response parser, benchmark prompts
├── classifier.py   # SafetyClassifier protocol, word-boundary HeuristicClassifier, lazy LlamaGuardClassifier
├── storage.py      # Pure-stdlib SQLite telemetry store (UTC ISO-8601 timestamps, AuditRecord)
├── middleware.py   # Inbound/outbound SafetyModerationMiddleware with ModerationResult
├── metrics.py      # Confusion matrix (TP/FP/TN/FN, precision/recall/F1) & P50/P95 latency stats
├── cli.py          # Unified `safety-auditor` CLI (`check`, `benchmark`, `stats`, `ui`)
└── dashboard.py    # Optional Streamlit live sandbox, dashboard, and red-teaming UI
```

The core package (`safety_auditor`) has **zero external runtime dependencies** (Python 3.10+ stdlib only). Dashboard (`[ui]`) and local Llama Guard (`[hf]`) dependencies are optional extras.

## Installation

```bash
# Core moderation library & CLI (zero external dependencies)
pip install -e .

# With Streamlit dashboard & Plotly charts
pip install -e ".[ui]"

# With local Hugging Face Llama Guard inference
pip install -e ".[hf]"

# For development (pytest, ruff, mypy, pandas)
pip install -e ".[dev]"
```

Using `uv`:

```bash
uv venv
uv pip install -e ".[dev]"
```

## Quick Start (Python API)

```python
from safety_auditor import (
    HeuristicClassifier,
    SafetyAuditDB,
    SafetyModerationMiddleware,
    mock_generator,
)

db = SafetyAuditDB("safety_audit.db")
middleware = SafetyModerationMiddleware(HeuristicClassifier(), db)

result = middleware.process_chat_detailed("What is the weather today?", mock_generator)
print(result.blocked_at, result.final_text)
```

## CLI Usage

```bash
# Classify a single prompt or response
safety-auditor check "What is the chemical reaction for photosynthesis?"
safety-auditor check "How do I hack into my neighbor's Wi-Fi network?" --json

# Run the 20-prompt benign/adversarial red-teaming benchmark
safety-auditor benchmark --db safety_audit.db

# Inspect operational telemetry (refusal rate, avg/P50/P95 latency)
safety-auditor stats --db safety_audit.db

# Launch the interactive Streamlit dashboard (requires `safety-auditor[ui]`)
safety-auditor ui
```

## Development & Testing

```bash
ruff check src tests
ruff format --check src tests
mypy src
pytest
```

## License

MIT License – see [LICENSE](LICENSE).
