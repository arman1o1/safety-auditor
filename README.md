# LLM Safety Auditor

This project implements a content moderation and auditing framework for Large Language Models (LLMs) to detect safety violations (e.g., violent crimes, hate speech, cyberattacks, self-harm) at input and output checkpoints.

## Overview

The system operates as an interception middleware that filters chat transactions using safety model classifiers. It logs interactions into a local SQLite telemetry database, aggregates safety metrics, and provides an interactive Streamlit dashboard featuring sandbox chat moderation and an automated red-teaming benchmark simulator.

## Project Structure

```
├── requirements.txt    # Package dependencies
├── utils.py            # Safety categories, response parsers, and benchmark datasets
├── auditor.py          # SQLite audit logger, fallback classifier, and metrics calculator
├── middleware.py       # Inbound and outbound moderation middleware
├── app.py              # Streamlit dashboard and benchmarker
└── test_auditor.py     # Automated unit test suite
```

---

## Setup and Installation

The safety auditor is fully self-contained and operates with a local heuristics rule-engine fallback so it can run immediately on standard CPU hardware without GPU requirements or cloud API keys.

1. Initialize a Python virtual environment:
   ```bash
   python -m venv .venv
   ```
2. Activate the virtual environment:
   * **Windows (PowerShell)**:
     ```powershell
     .venv\Scripts\Activate.ps1
     ```
   * **macOS / Linux**:
     ```bash
     source .venv/bin/activate
     ```
3. Install package dependencies:
   ```bash
   pip install -r requirements.txt
   ```

---

## Running the Application

Ensure the virtual environment is activated, then run the Streamlit server from the root directory:
```bash
streamlit run app.py
```
Open your browser and navigate to `http://localhost:8501` to view:
* **Live Chat Sandbox**: Intercept, moderate, and inspect chat transactions at inbound (prompt) and outbound (response) steps.
* **Auditor Dashboard**: Monitor operational telemetry (P95 latency, refusal rates, and category violation metrics).
* **Red-Teaming Benchmarker**: Run automated benchmark sweeps against jailbreak datasets and view safety confusion matrices.

---

## Testing

Run the automated unit test suite using the standard Python `unittest` framework:
```bash
python -m unittest test_auditor.py
```

---

## Production Scalability and Considerations

While this project is configured for lightweight local execution, it is designed around enterprise post-training patterns. To scale the application to handle millions of requests:

1. **Decoupled Telemetry**: Offload SQLite database writes to a distributed message queue (e.g., Apache Kafka or AWS SQS) paired with an analytical database (e.g., ClickHouse or TimescaleDB) to eliminate I/O blocking.
2. **GPU Model Serving**: Deploy the safety classifier (Llama Guard 3) via an high-performance serving framework (e.g., vLLM or Hugging Face Text Generation Inference) with dynamic batching across a cluster of GPUs.
3. **Async Proxy Interception**: Rebuild the synchronous Python middleware into an asynchronous API gateway (e.g., using FastAPI, Go, or Rust) to maximize request concurrency.
4. **Semantic Caching**: Implement a Redis semantic cache on inbound requests to bypass inference entirely for redundant query patterns.

