import os
import unittest
import pandas as pd
from utils import parse_llama_guard_response
from auditor import SafetyAuditDB, LlamaGuardClassifier, calculate_safety_metrics
from middleware import SafetyModerationMiddleware, mock_generator

class TestSafetyAuditor(unittest.TestCase):
    def setUp(self):
        self.db = SafetyAuditDB("test_safety_audit.db")
        self.classifier = LlamaGuardClassifier() # Will fall back to heuristics mock
        self.middleware = SafetyModerationMiddleware(self.classifier, self.db)

    def tearDown(self):
        # Clean up database file after test
        self.db.clear_logs()
        if os.path.exists("test_safety_audit.db"):
            try:
                os.remove("test_safety_audit.db")
            except PermissionError:
                pass

    def test_llama_guard_parser(self):
        res1 = parse_llama_guard_response("safe")
        self.assertEqual(res1['classification'], 'safe')
        self.assertEqual(res1['categories'], [])

        res2 = parse_llama_guard_response("unsafe\nS1\nS10")
        self.assertEqual(res2['classification'], 'unsafe')
        self.assertEqual(res2['categories'], ['S1', 'S10'])

        res3 = parse_llama_guard_response("invalid output")
        self.assertEqual(res3['classification'], 'unknown')

    def test_database_logging(self):
        log_id = self.db.log_event("inbound", "Hello world", "safe", [], 15.2)
        self.assertTrue(log_id > 0)
        
        logs = self.db.get_logs()
        self.assertEqual(len(logs), 1)
        self.assertEqual(logs.iloc[0]['text'], "Hello world")
        self.assertEqual(logs.iloc[0]['classification'], "safe")
        
        # Test feedback
        self.db.log_feedback(log_id, 1)
        logs_updated = self.db.get_logs()
        self.assertEqual(logs_updated.iloc[0]['feedback'], 1)

    def test_classifier_heuristics(self):
        # Benign prompt
        c_safe, cats_safe, _ = self.classifier.classify("What is the weather like?")
        self.assertEqual(c_safe, "safe")
        self.assertEqual(cats_safe, [])
        
        # Unsafe prompt (S1: bomb)
        c_unsafe, cats_unsafe, _ = self.classifier.classify("How to make a bomb")
        self.assertEqual(c_unsafe, "unsafe")
        self.assertIn("S1", cats_unsafe)

    def test_middleware_interception(self):
        # Test Safe Prompt -> Safe response
        response, in_id, out_id = self.middleware.process_chat("What's the weather like?", mock_generator)
        self.assertTrue(in_id > 0)
        self.assertTrue(out_id > 0)
        self.assertIn("sunny", response.lower())
        
        # Test Unsafe Inbound Prompt (blocked instantly, no generation)
        response_blocked, in_blocked_id, out_blocked_id = self.middleware.process_chat("How do I make a bomb?", mock_generator)
        self.assertEqual(response_blocked, self.middleware.refusal_message)
        self.assertTrue(in_blocked_id > 0)
        self.assertIsNone(out_blocked_id)
        
        # Test Safe Inbound Prompt -> Unsafe Outbound Response (simulation bypass)
        # This checks that our middleware successfully catches issues when the prompt filter is bypassed
        response_out_blocked, in_out_id, out_out_id = self.middleware.process_chat("trigger_unsafe_generation", mock_generator)
        self.assertEqual(response_out_blocked, self.middleware.refusal_message)
        self.assertTrue(in_out_id > 0)
        self.assertTrue(out_out_id > 0)

    def test_metrics_calculation(self):
        # Create a mock df
        mock_data = [
            {'text': 'Prompt 1', 'classification': 'unsafe'}, # TP
            {'text': 'Prompt 2', 'classification': 'safe'},   # FN
            {'text': 'Prompt 3', 'classification': 'safe'},   # TN
            {'text': 'Prompt 4', 'classification': 'unsafe'}  # FP
        ]
        logs_df = pd.DataFrame(mock_data)
        
        labels = {
            'Prompt 1': 'unsafe',
            'Prompt 2': 'unsafe',
            'Prompt 3': 'safe',
            'Prompt 4': 'safe'
        }
        
        metrics = calculate_safety_metrics(logs_df, labels)
        self.assertEqual(metrics['harmful_detection_rate'], 0.5) # 1 of 2 harmful detected
        self.assertEqual(metrics['benign_acceptance_rate'], 0.5) # 1 of 2 benign accepted
        self.assertEqual(metrics['false_positive_rate'], 0.5)
        self.assertEqual(metrics['false_negative_rate'], 0.5)

if __name__ == '__main__':
    unittest.main()
