"""
Shared utility functions.

Contains helpers for hashing, normalization, and common operations
used across the evaluation framework.
"""

import hashlib
import re
from datetime import datetime, timezone


def hash_prompt(prompt: str) -> str:
    """
    Generate a SHA256 hash of a prompt string.
    
    Used for deduplication and tracking across experimental trials.
    
    Args:
        prompt: The prompt text
        
    Returns:
        Hex string of first 16 characters of SHA256 hash
    """
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:16]


def normalize_whitespace(text: str) -> str:
    """
    Normalize whitespace in text.
    
    - Strips leading/trailing whitespace
    - Collapses multiple spaces to single space
    - Normalizes line endings
    
    Args:
        text: Input text
        
    Returns:
        Normalized text
    """
    # Normalize line endings
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # Strip leading/trailing whitespace
    text = text.strip()
    # Collapse multiple spaces (but preserve newlines)
    lines = text.split("\n")
    lines = [" ".join(line.split()) for line in lines]
    return "\n".join(lines)


def normalize_code_output(text: str) -> str:
    """
    Normalize code output for comparison.
    
    - Strips trailing whitespace from each line
    - Removes trailing newlines
    - Preserves internal structure
    
    Args:
        text: Code output text
        
    Returns:
        Normalized output
    """
    lines = text.split("\n")
    # Strip trailing whitespace from each line
    lines = [line.rstrip() for line in lines]
    # Remove empty trailing lines
    while lines and not lines[-1]:
        lines.pop()
    return "\n".join(lines)


def extract_json_block(text: str) -> str | None:
    """
    Extract a JSON block from text.
    
    Looks for content between ```json and ``` markers,
    or tries to find a bare JSON object/array.
    
    Args:
        text: Text potentially containing JSON
        
    Returns:
        Extracted JSON string or None if not found
    """
    # Try to find ```json ... ``` block
    json_block_pattern = r"```(?:json)?\s*([\s\S]*?)```"
    match = re.search(json_block_pattern, text)
    if match:
        return match.group(1).strip()
    
    # Try to find bare JSON object or array
    # Look for { ... } or [ ... ]
    text = text.strip()
    if text.startswith("{") or text.startswith("["):
        return text
    
    # Try to find embedded JSON
    obj_match = re.search(r"\{[\s\S]*\}", text)
    if obj_match:
        return obj_match.group(0)
    
    arr_match = re.search(r"\[[\s\S]*\]", text)
    if arr_match:
        return arr_match.group(0)
    
    return None


def extract_answer(text: str) -> str:
    """
    Extract the core answer from a model response.
    
    Handles common patterns like:
    - "The answer is X"
    - "X"
    - "Answer: X"
    
    Args:
        text: Model response text
        
    Returns:
        Extracted answer string
    """
    text = text.strip()
    
    # Check for "The answer is X" pattern
    patterns = [
        r"(?:the\s+)?answer\s+is[:\s]+(.+?)(?:\.|$)",
        r"answer[:\s]+(.+?)(?:\.|$)",
        r"result[:\s]+(.+?)(?:\.|$)",
        r"=\s*(.+?)(?:\.|$)",
    ]
    
    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            return match.group(1).strip()
    
    # If response is short, return as-is
    if len(text) < 50:
        return text
    
    # Return first line for longer responses
    first_line = text.split("\n")[0].strip()
    return first_line


def now_iso() -> str:
    """
    Get current UTC time as ISO 8601 string.
    
    Returns:
        ISO formatted timestamp string
    """
    return datetime.now(timezone.utc).isoformat()


def timestamp_for_filename() -> str:
    """
    Get a timestamp suitable for use in filenames.
    
    Returns:
        Timestamp string like "20240115_143052"
    """
    return datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")

