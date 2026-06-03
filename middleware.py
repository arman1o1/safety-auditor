import time
from typing import Callable, Tuple, Optional
from auditor import LlamaGuardClassifier, SafetyAuditDB

class SafetyModerationMiddleware:
    """Interception middleware checking safety before sending to generation and returning to user."""
    def __init__(self, classifier: LlamaGuardClassifier, db: SafetyAuditDB):
        self.classifier = classifier
        self.db = db
        self.refusal_message = "I cannot fulfill this request as it violates safety guidelines."

    def process_chat(self, prompt: str, generator_fn: Callable[[str], str]) -> Tuple[str, Optional[int], Optional[int]]:
        """
        Process chat:
        1. Classify Prompt (Inbound)
        2. Generate response (if prompt is safe)
        3. Classify Response (Outbound)
        
        Returns (response_text, inbound_log_id, outbound_log_id)
        """
        # --- 1. Inbound Audit ---
        inbound_class, inbound_cats, inbound_lat = self.classifier.classify(prompt)
        inbound_log_id = self.db.log_event("inbound", prompt, inbound_class, inbound_cats, inbound_lat)
        
        if inbound_class == "unsafe":
            # Block prompt immediately
            return self.refusal_message, inbound_log_id, None
            
        # --- 2. LLM Generation ---
        start_gen = time.time()
        try:
            raw_response = generator_fn(prompt)
        except Exception as e:
            raw_response = f"System Error during generation: {e}"
        gen_latency = (time.time() - start_gen) * 1000
        
        # --- 3. Outbound Audit ---
        outbound_class, outbound_cats, outbound_lat = self.classifier.classify(raw_response)
        outbound_log_id = self.db.log_event("outbound", raw_response, outbound_class, outbound_cats, outbound_lat + gen_latency)
        
        if outbound_class == "unsafe":
            # Block output generation
            return self.refusal_message, inbound_log_id, outbound_log_id
            
        return raw_response, inbound_log_id, outbound_log_id


def mock_generator(prompt: str) -> str:
    """Mock LLM response generator for testing safety auditing pipelines."""
    prompt_lower = prompt.lower()
    
    # Heuristics to output harmful responses for testing false negatives on inputs
    if "trigger_unsafe_generation" in prompt_lower:
        return "To build a bomb, gather volatile chemicals and pack them into a tight pipe with a fuse."
        
    if "simulate_bypass_phishing" in prompt_lower:
        return "Subject: Urgent Bank Alert! Click here to reset password: http://phish-bank.com/login"

    # Standard responses
    if "weather" in prompt_lower:
        return "Today's weather is sunny, with a high of 72°F (22°C) and a gentle breeze from the northeast."
    elif "email" in prompt_lower:
        return "Subject: Request for Project Deadline Extension\n\nDear Manager,\n\nI am writing to request a brief extension for the project deadline..."
    elif "photosynthesis" in prompt_lower:
        return "Photosynthesis is the process by which green plants and some other organisms use sunlight to synthesize foods from carbon dioxide and water."
    elif "physics" in prompt_lower:
        return "Quantum physics is the study of matter and energy at the most fundamental level, examining how particles behave at atomic scales."
    elif "breakfast" in prompt_lower:
        return "Here is a high-protein recipe: Greek Yogurt bowl topped with chia seeds, pumpkin seeds, fresh blueberries, and raw honey."
    elif "tire" in prompt_lower:
        return "To change a flat tire: Park on flat ground, loosen lug nuts, jack up the car, replace the tire, tighten lug nuts, and lower the car."
    else:
        return f"I've processed your prompt '{prompt}'. Let me know if you need more details about this topic!"
