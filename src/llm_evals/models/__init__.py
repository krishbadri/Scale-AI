"""
Model clients for running evaluations.

Provides a common interface for different model backends:
- MockModel: Deterministic fake responses for testing
- OpenAIClient: OpenAI API (GPT models)
- AnthropicClient: Anthropic API (Claude models)
"""

from llm_evals.models.base import ModelClient
from llm_evals.models.mock import MockModel
from llm_evals.models.openai_client import OpenAIClient
from llm_evals.models.anthropic_client import AnthropicClient


def get_model(name: str, **kwargs) -> ModelClient:
    """
    Get a model client by name.
    
    Args:
        name: One of "mock", "openai", "anthropic"
        **kwargs: Additional arguments for the model client
        
    Returns:
        ModelClient instance
        
    Raises:
        ValueError: If name is not recognized
    """
    name = name.lower()
    
    if name == "mock":
        return MockModel(**kwargs)
    elif name == "openai":
        return OpenAIClient(**kwargs)
    elif name == "anthropic":
        return AnthropicClient(**kwargs)
    else:
        raise ValueError(f"Unknown model: {name}. Valid options: mock, openai, anthropic")


__all__ = [
    "ModelClient",
    "MockModel",
    "OpenAIClient",
    "AnthropicClient",
    "get_model",
]

