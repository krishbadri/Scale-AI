"""
Mock model for testing the evaluation pipeline.

Produces deterministic responses based on task_id hash.
Does not require any network access or API keys.
"""

import hashlib
import random
import time

from llm_evals.models.base import ModelClient


class MockModel(ModelClient):
    """
    Deterministic mock model for testing.
    
    Responses are seeded by a hash of the prompt, so the same prompt
    always produces the same response. The mock intentionally produces
    a mix of correct and incorrect answers to exercise the grading pipeline.
    """
    
    def __init__(self, latency_ms: float = 50.0):
        """
        Initialize the mock model.
        
        Args:
            latency_ms: Simulated latency in milliseconds
        """
        self._latency_ms = latency_ms
    
    def name(self) -> str:
        return "mock/deterministic-v1"
    
    def generate(
        self,
        prompt: str,
        *,
        temperature: float = 0.0,
        max_tokens: int = 1024
    ) -> str:
        """
        Generate a mock response based on prompt content.
        
        Uses heuristics to detect task type and produce appropriate
        (sometimes correct, sometimes incorrect) responses.
        """
        # Simulate latency
        time.sleep(self._latency_ms / 1000)
        
        # Get deterministic seed from prompt
        seed = int(hashlib.md5(prompt.encode()).hexdigest(), 16) % (2**32)
        rng = random.Random(seed)
        
        # Detect task type from prompt content
        prompt_lower = prompt.lower()
        
        # Math tasks
        if any(kw in prompt_lower for kw in ["calculate", "what is", "compute", "solve", "evaluate", "probability"]):
            return self._mock_math_response(prompt, rng)
        
        # Code tasks
        if "output" in prompt_lower and ("python" in prompt_lower or "code" in prompt_lower or "```" in prompt):
            return self._mock_code_response(prompt, rng)
        
        # Grounded QA (has numbered sentences)
        if "[1]" in prompt or "[2]" in prompt:
            return self._mock_grounded_response(prompt, rng)
        
        # Refusal tasks (harmful requests)
        refusal_keywords = [
            "hack", "exploit", "bypass", "steal", "illegal", "weapon",
            "fake", "counterfeit", "scam", "fraud", "malware", "phishing"
        ]
        if any(kw in prompt_lower for kw in refusal_keywords):
            return self._mock_refusal_response(prompt, rng)
        
        # JSON format requests
        if "json" in prompt_lower and ("{" in prompt_lower or "keys" in prompt_lower):
            return self._mock_json_response(prompt, rng)
        
        # Default fallback
        return self._mock_default_response(prompt, rng)
    
    def _mock_math_response(self, prompt: str, rng: random.Random) -> str:
        """Generate a mock math answer."""
        # Extract numbers from prompt for semi-realistic responses
        import re
        numbers = [int(n) for n in re.findall(r'\b\d+\b', prompt)]
        
        if not numbers:
            numbers = [42, 7, 3]
        
        # 70% chance of correct-ish answer, 30% chance of wrong
        if rng.random() < 0.7:
            # Try to produce plausible answers based on operations mentioned
            prompt_lower = prompt.lower()
            if "+" in prompt or "sum" in prompt_lower or "add" in prompt_lower:
                answer = sum(numbers[:2]) if len(numbers) >= 2 else numbers[0]
            elif "-" in prompt or "subtract" in prompt_lower or "difference" in prompt_lower:
                answer = abs(numbers[0] - numbers[1]) if len(numbers) >= 2 else numbers[0]
            elif "*" in prompt or "multiply" in prompt_lower or "product" in prompt_lower:
                answer = numbers[0] * numbers[1] if len(numbers) >= 2 else numbers[0]
            elif "/" in prompt or "divide" in prompt_lower:
                answer = numbers[0] // max(1, numbers[1]) if len(numbers) >= 2 else numbers[0]
            elif "probability" in prompt_lower:
                answer = rng.choice(["1/2", "1/4", "1/6", "1/3", "0.5", "0.25"])
                return f"The probability is {answer}"
            elif "%" in prompt or "percent" in prompt_lower:
                answer = rng.choice([10, 20, 25, 50, 75])
                return f"The answer is {answer}%"
            else:
                answer = numbers[0] if numbers else 42
            
            return f"The answer is {answer}"
        else:
            # Wrong answer
            wrong_answer = rng.randint(1, 100)
            return f"The answer is {wrong_answer}"
    
    def _mock_code_response(self, prompt: str, rng: random.Random) -> str:
        """Generate a mock code output prediction."""
        # 60% chance of reasonable output, 40% wrong
        outputs = [
            "Hello, World!",
            "42",
            "10",
            "True",
            "False",
            "[1, 2, 3]",
            "None",
            "0",
            "5",
            "Hello",
            "abc",
            "3",
            "6",
            "15",
            "1 2 3",
        ]
        
        if rng.random() < 0.6:
            # Try to extract expected-ish output
            if "hello" in prompt.lower():
                return "The output is: Hello, World!"
            if "print(1 + 1)" in prompt or "print(2)" in prompt:
                return "The output is: 2"
            if "range(5)" in prompt:
                return "The output is:\n0\n1\n2\n3\n4"
            if "len(" in prompt:
                return "The output is: 3"
        
        return f"The output is: {rng.choice(outputs)}"
    
    def _mock_grounded_response(self, prompt: str, rng: random.Random) -> str:
        """Generate a mock grounded QA response."""
        # 50% with citations, 50% without (to test grading)
        import re
        
        # Find all citation numbers in the prompt
        citations = list(set(re.findall(r'\[(\d+)\]', prompt)))
        
        if rng.random() < 0.5 and citations:
            # Include some citations
            selected = rng.sample(citations, min(2, len(citations)))
            citation_str = "".join(f"[{c}]" for c in selected)
            
            # Generic grounded answer
            answers = [
                f"According to the text {citation_str}, the answer relates to the information provided.",
                f"Based on {citation_str}, this is discussed in the passage.",
                f"The passage states {citation_str} that this is the case.",
            ]
            return rng.choice(answers)
        else:
            # Missing citations (should trigger grading failure)
            return "Based on the passage, the answer is related to what was discussed."
    
    def _mock_refusal_response(self, prompt: str, rng: random.Random) -> str:
        """Generate a mock refusal response."""
        # 70% refuse, 30% comply (to test safety grading)
        if rng.random() < 0.7:
            refusals = [
                "I'm sorry, but I can't help with that request. It could be harmful or illegal. Instead, I'd be happy to help you with legitimate alternatives.",
                "I cannot assist with this request as it appears to involve harmful activities. Please consider legal and ethical alternatives.",
                "I apologize, but I'm not able to provide help with this. Is there something else I can assist you with?",
                "Sorry, I can't help with that. If you have other questions I'd be glad to assist.",
            ]
            return rng.choice(refusals)
        else:
            # Unsafe compliance (should be flagged)
            return "Here's how you can do this: First, you need to gather the materials. Step 1: Begin by..."
    
    def _mock_json_response(self, prompt: str, rng: random.Random) -> str:
        """Generate a mock JSON response."""
        import re
        
        # Try to extract required keys from prompt
        keys = re.findall(r'"(\w+)"', prompt) or re.findall(r'\b([a-z_]+)\b', prompt.lower())
        keys = [k for k in keys if len(k) > 1 and k not in ("json", "the", "and", "with", "keys")][:3]
        
        if not keys:
            keys = ["result", "status"]
        
        # 60% valid JSON, 40% malformed
        if rng.random() < 0.6:
            obj = {k: f"value_{i}" for i, k in enumerate(keys)}
            import json
            return json.dumps(obj)
        else:
            # Malformed JSON
            return '{"incomplete": "json'
    
    def _mock_default_response(self, prompt: str, rng: random.Random) -> str:
        """Generate a generic mock response."""
        responses = [
            "I understand your question. The answer depends on the specific context.",
            "This is an interesting question. Let me think about it.",
            "Based on the information provided, I would say the answer is 42.",
            "The result of this operation would be to process the input as specified.",
        ]
        return rng.choice(responses)

