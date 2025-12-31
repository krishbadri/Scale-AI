"""
OpenAI API client for running evaluations.

Minimal implementation using httpx for HTTP requests.
"""

import os
from typing import Any

import httpx

from llm_evals.models.base import ModelClient


class OpenAIClient(ModelClient):
    """
    OpenAI API client.
    
    Requires OPENAI_API_KEY environment variable to be set.
    Uses GPT-4o-mini by default for cost efficiency.
    """
    
    API_URL = "https://api.openai.com/v1/chat/completions"
    
    def __init__(
        self,
        model: str = "gpt-4o-mini",
        api_key: str | None = None,
        timeout: float = 60.0
    ):
        """
        Initialize the OpenAI client.
        
        Args:
            model: Model name (e.g., "gpt-4o-mini", "gpt-4o", "gpt-4-turbo")
            api_key: API key (defaults to OPENAI_API_KEY env var)
            timeout: Request timeout in seconds
        """
        self._model = model
        self._timeout = timeout
        
        # Get API key
        self._api_key = api_key or os.environ.get("OPENAI_API_KEY")
        if not self._api_key:
            raise ValueError(
                "OpenAI API key not found. Please set the OPENAI_API_KEY "
                "environment variable or pass api_key to the constructor."
            )
    
    def name(self) -> str:
        return f"openai/{self._model}"
    
    def generate(
        self,
        prompt: str,
        *,
        temperature: float = 0.0,
        max_tokens: int = 1024
    ) -> str:
        """
        Generate a response using the OpenAI API.
        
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
            "Authorization": f"Bearer {self._api_key}",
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
            return data["choices"][0]["message"]["content"]

