"""
Base model client interface.

All model implementations must inherit from ModelClient and implement
the name() and generate() methods.
"""

from abc import ABC, abstractmethod


class ModelClient(ABC):
    """
    Abstract base class for model clients.
    
    Subclasses must implement:
    - name(): Return the model name string
    - generate(): Generate a response for a prompt
    """
    
    @abstractmethod
    def name(self) -> str:
        """
        Return the name of the model.
        
        This should be a unique identifier for the model configuration,
        e.g., "openai/gpt-4" or "anthropic/claude-3-opus".
        
        Returns:
            Model name string
        """
        pass
    
    @abstractmethod
    def generate(
        self,
        prompt: str,
        *,
        temperature: float = 0.0,
        max_tokens: int = 1024
    ) -> str:
        """
        Generate a response for a prompt.
        
        Args:
            prompt: The input prompt string
            temperature: Sampling temperature (0.0 = deterministic)
            max_tokens: Maximum tokens to generate
            
        Returns:
            Generated response text
            
        Raises:
            Exception: If generation fails
        """
        pass

