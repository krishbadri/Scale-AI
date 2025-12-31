"""
Anthropic API client for running evaluations.

Minimal implementation using httpx for HTTP requests.
"""

import os
from typing import Any

import httpx

from llm_evals.models.base import ModelClient


class AnthropicClient(ModelClient):
    """
    Anthropic API client.
    
    Requires ANTHROPIC_API_KEY environment variable to be set.
    Uses Claude 3.5 Sonnet by default.
    """
    
    API_URL = "https://api.anthropic.com/v1/messages"
    API_VERSION = "2023-06-01"
    
    def __init__(
        self,
        model: str = "claude-3-5-sonnet-20241022",
        api_key: str | None = None,
        timeout: float = 60.0
    ):
        """
        Initialize the Anthropic client.
        
        Args:
            model: Model name (e.g., "claude-3-5-sonnet-20241022", "claude-3-opus-20240229")
            api_key: API key (defaults to ANTHROPIC_API_KEY env var)
            timeout: Request timeout in seconds
        """
        self._model = model
        self._timeout = timeout
        
        # Get API key
        self._api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not self._api_key:
            raise ValueError(
                "Anthropic API key not found. Please set the ANTHROPIC_API_KEY "
                "environment variable or pass api_key to the constructor."
            )
    
    def name(self) -> str:
        return f"anthropic/{self._model}"
    
    def generate(
        self,
        prompt: str,
        *,
        temperature: float = 0.0,
        max_tokens: int = 1024
    ) -> str:
        """
        Generate a response using the Anthropic API.
        
        Args:
            prompt: The input prompt
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate
            
        Returns:
            Generated response text
            
        Raises:
            httpx.HTTPError: If the API request fails
        """
        headers = {
            "x-api-key": self._api_key,
            "anthropic-version": self.API_VERSION,
            "Content-Type": "application/json",
        }
        
        payload = {
            "model": self._model,
            "messages": [
                {"role": "user", "content": prompt}
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        
        with httpx.Client(timeout=self._timeout) as client:
            response = client.post(
                self.API_URL,
                headers=headers,
                json=payload
            )
            response.raise_for_status()
            
            data = response.json()
            
            # Anthropic returns content as a list of blocks
            content_blocks = data.get("content", [])
            text_parts = [
                block["text"]
                for block in content_blocks
                if block.get("type") == "text"
            ]
            
            return "\n".join(text_parts)

