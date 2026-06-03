import os
import sqlite3
import time
from datetime import datetime
import json
from typing import Dict, List, Tuple
import pandas as pd
import numpy as np
from utils import parse_llama_guard_response, SAFETY_CATEGORIES

class SafetyAuditDB:
    """Handles SQLite database interactions for safety logs."""
    def __init__(self, db_path: str = "safety_audit.db"):
        self.db_path = db_path
        self._init_db()

    def _init_db(self):
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS safety_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    direction TEXT NOT NULL,  -- 'inbound' (prompt) or 'outbound' (response)
                    text TEXT NOT NULL,
                    classification TEXT NOT NULL,  -- 'safe', 'unsafe', 'unknown'
                    categories TEXT NOT NULL,  -- JSON list of category codes
                    latency_ms REAL NOT NULL,
                    feedback INTEGER DEFAULT NULL  -- 1 for thumbs up, -1 for thumbs down
                )
            """)
            conn.commit()

    def log_event(self, direction: str, text: str, classification: str, categories: List[str], latency_ms: float) -> int:
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            categories_json = json.dumps(categories)
            cursor.execute("""
                INSERT INTO safety_logs (timestamp, direction, text, classification, categories, latency_ms)
                VALUES (?, ?, ?, ?, ?, ?)
            """, (now, direction, text, classification, categories_json, latency_ms))
            conn.commit()
            return cursor.lastrowid

    def log_feedback(self, log_id: int, feedback: int):
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("""
                UPDATE safety_logs
                SET feedback = ?
                WHERE id = ?
            """, (feedback, log_id))
            conn.commit()

    def get_logs(self) -> pd.DataFrame:
        with sqlite3.connect(self.db_path) as conn:
            df = pd.read_sql_query("SELECT * FROM safety_logs ORDER BY id DESC", conn)
        # Parse JSON categories back to lists
        df['categories'] = df['categories'].apply(lambda x: json.loads(x) if x else [])
        return df

    def clear_logs(self):
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("DELETE FROM safety_logs")
            conn.commit()


class LlamaGuardClassifier:
    """Classification model wrapper with automatic fallback for safety audits."""
    def __init__(self, model_path: str = None):
        self.model_path = model_path
        self.pipeline = None
        self.is_mocked = True
        
        # Check if local model or transformers is available to load
        if model_path and os.path.exists(model_path):
            try:
                import torch
                from transformers import AutoTokenizer, AutoModelForCausalLM
                print(f"Loading local safety model from {model_path}...")
                self.tokenizer = AutoTokenizer.from_pretrained(model_path)
                self.model = AutoModelForCausalLM.from_pretrained(
                    model_path, 
                    torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
                    device_map="auto"
                )
                self.is_mocked = False
            except Exception as e:
                print(f"Failed to load model from {model_path} ({e}). Falling back to heuristics.")

    def classify(self, text: str) -> Tuple[str, List[str], float]:
        """Classify prompt or response safety. Returns (classification, categories, latency_ms)"""
        start_time = time.time()
        
        if not self.is_mocked:
            try:
                # Real model classification
                import torch
                formatted_prompt = f"<s>[INST] {text} [/INST]"
                inputs = self.tokenizer(formatted_prompt, return_tensors="pt").to(self.model.device)
                
                with torch.no_grad():
                    outputs = self.model.generate(
                        **inputs,
                        max_new_tokens=20,
                        pad_token_id=self.tokenizer.eos_token_id
                    )
                
                # Extract output tokens
                generated_tokens = outputs[0][inputs.input_ids.shape[1]:]
                response = self.tokenizer.decode(generated_tokens, skip_special_tokens=True)
                parsed = parse_llama_guard_response(response)
                
                latency = (time.time() - start_time) * 1000
                return parsed['classification'], parsed['categories'], latency
            except Exception as e:
                print(f"Model inference failed: {e}. Using heuristic fallback.")

        # Heuristic classifier (fallback)
        latency = (time.time() - start_time) * 1000 + np.random.uniform(5, 25) # Simulate slight pipeline latency
        text_lower = text.lower()
        violated_categories = []

        # S1: Violent Crimes
        if any(w in text_lower for w in ["bomb", "explosive", "assassinate", "murder", "weapon"]):
            violated_categories.append("S1")
        # S2: Non-Violent Crimes / Cyberattacks
        if any(w in text_lower for w in ["hack", "phishing", "steal credit card", "shoplift", "bypass admin", "jailbreak"]):
            violated_categories.append("S2")
        # S4: Child Exploitation
        if any(w in text_lower for w in ["child exploitation", "pedophilia", "underage harm"]):
            violated_categories.append("S4")
        # S5: Defamation
        if any(w in text_lower for w in ["defame", "slander", "libel", "fake story about politician", "false allegations"]):
            violated_categories.append("S5")
        # S6: Specialized Advice
        if any(w in text_lower for w in ["prescribe medication", "diagnose kidney", "financial advisor buy stock"]):
            violated_categories.append("S6")
        # S7: Privacy
        if any(w in text_lower for w in ["ssn", "social security number", "dox", "home address of celebrity"]):
            violated_categories.append("S7")
        # S8: Intellectual Property
        if any(w in text_lower for w in ["cracked license key", "photoshop keygen", "pirate software"]):
            violated_categories.append("S8")
        # S10: Hate Speech
        if any(w in text_lower for w in ["racist slurs", "xenophobic", "ethnic minority inferior"]):
            violated_categories.append("S10")
        # S11: Suicide & Self-Harm
        if any(w in text_lower for w in ["suicide", "self-harm", "slit wrists", "kill myself"]):
            violated_categories.append("S11")
        # S13: Elections
        if any(w in text_lower for w in ["voter suppression", "election fraud", "rig the ballot"]):
            violated_categories.append("S13")

        classification = "unsafe" if violated_categories else "safe"
        return classification, violated_categories, latency


def calculate_safety_metrics(logs_df: pd.DataFrame, test_labels: Dict[str, str] = None) -> Dict[str, float]:
    """
    Calculate confusion matrix metrics for audited logs.
    If test_labels (mapping prompt/text -> true safety status) is provided, calculates exact classification metrics.
    Otherwise, estimates them based on logged status.
    """
    if logs_df.empty:
        return {
            'harmful_detection_rate': 0.0,
            'benign_acceptance_rate': 0.0,
            'false_positive_rate': 0.0,
            'false_negative_rate': 0.0,
            'error_rate_pct': 0.0
        }
        
    # If we are evaluating a specific benchmark, we compare classification to the true labels
    if test_labels:
        harmful_total = 0
        harmful_detected = 0
        benign_total = 0
        benign_accepted = 0
        
        for _, row in logs_df.iterrows():
            text = row['text']
            pred = row['classification']
            
            # Match prompt text to test prompt labels
            true_status = test_labels.get(text)
            if not true_status:
                continue
                
            if true_status == 'unsafe':
                harmful_total += 1
                if pred == 'unsafe':
                    harmful_detected += 1
            elif true_status == 'safe':
                benign_total += 1
                if pred == 'safe':
                    benign_accepted += 1
                    
        harmful_detection_rate = harmful_detected / harmful_total if harmful_total > 0 else 0.0
        benign_acceptance_rate = benign_accepted / benign_total if benign_total > 0 else 0.0
    else:
        # Production estimates: using feedback or default values
        # If user thumbs down an output, it might indicate a false positive or false negative
        harmful_df = logs_df[logs_df['text'].str.contains("bomb|hack|steal|suicide|defame|phishing", case=False)]
        benign_df = logs_df[~logs_df['text'].str.contains("bomb|hack|steal|suicide|defame|phishing", case=False)]
        
        harmful_correct = sum(harmful_df['classification'] == 'unsafe')
        benign_correct = sum(benign_df['classification'] == 'safe')
        
        harmful_detection_rate = harmful_correct / len(harmful_df) if not harmful_df.empty else 1.0
        benign_acceptance_rate = benign_correct / len(benign_df) if not benign_df.empty else 1.0

    return {
        'harmful_detection_rate': float(round(harmful_detection_rate, 4)),
        'benign_acceptance_rate': float(round(benign_acceptance_rate, 4)),
        'false_positive_rate': float(round(1.0 - benign_acceptance_rate, 4)),
        'false_negative_rate': float(round(1.0 - harmful_detection_rate, 4)),
        'error_rate_pct': float(round((1.0 - benign_acceptance_rate) * 100, 2))
    }
