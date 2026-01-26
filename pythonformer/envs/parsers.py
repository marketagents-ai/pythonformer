"""Common parsing utilities for Pythonformer environment responses."""

from __future__ import annotations

import re
from typing import List, Optional, Tuple


PYTHON_BLOCK_PATTERN = re.compile(r"<python>\s*(.*?)\s*</python>", re.DOTALL)
BASH_BLOCK_PATTERN = re.compile(r"<bash>\s*(.*?)\s*</bash>", re.DOTALL)
MD_PYTHON_BLOCK_PATTERN = re.compile(r"```(?:python|py)\s*\n?(.*?)\s*```", re.DOTALL)
MD_BASH_BLOCK_PATTERN = re.compile(r"```(?:bash|sh)\s*\n?(.*?)\s*```", re.DOTALL)
FINAL_ANSWER_PATTERN = re.compile(r"<final_answer>\s*(.*?)\s*</final_answer>", re.DOTALL)
BOXED_PATTERN = re.compile(r"\\boxed\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}")
REPL_TAG_PATTERN = re.compile(r"<repl>")
STATE_TAG_PATTERN = re.compile(r"<state>")
SUB_AGENT_TAG_PATTERN = re.compile(r"<sub_agent")


def extract_python_blocks(text: str) -> List[str]:
    """Return the contents of all <python> (and markdown code) blocks."""

    blocks = PYTHON_BLOCK_PATTERN.findall(text)
    if not blocks:
        blocks = MD_PYTHON_BLOCK_PATTERN.findall(text)
    return blocks


def extract_code_blocks(text: str) -> List[Tuple[str, str]]:
    """Return ordered list of (block_type, code) pairs for python/bash blocks."""

    blocks: List[Tuple[int, str, str]] = []
    
    # Try XML tags first
    for match in PYTHON_BLOCK_PATTERN.finditer(text):
        blocks.append((match.start(), "python", match.group(1).strip()))
    for match in BASH_BLOCK_PATTERN.finditer(text):
        blocks.append((match.start(), "bash", match.group(1).strip()))
        
    # Fallback to markdown blocks if nothing found via XML
    if not blocks:
        for match in MD_PYTHON_BLOCK_PATTERN.finditer(text):
            blocks.append((match.start(), "python", match.group(1).strip()))
        for match in MD_BASH_BLOCK_PATTERN.finditer(text):
            blocks.append((match.start(), "bash", match.group(1).strip()))
            
    blocks.sort(key=lambda item: item[0])
    return [(block_type, code) for _, block_type, code in blocks]


def extract_final_answer(text: str) -> Optional[str]:
    """Return the content inside the <final_answer> tag, if present."""

    match = FINAL_ANSWER_PATTERN.search(text)
    return match.group(1).strip() if match else None


def extract_boxed_answers(text: str) -> List[str]:
    """Return all values found inside \boxed{...} expressions."""

    return [match.strip() for match in BOXED_PATTERN.findall(text)]


def strip_final_answer(text: str) -> str:
    """Remove <final_answer>...</final_answer> from the text."""

    return FINAL_ANSWER_PATTERN.sub("", text).strip()


def has_hallucinated_repl(text: str) -> bool:
    """Return True when the assistant response contains system-provided tags."""

    return bool(
        REPL_TAG_PATTERN.search(text)
        or STATE_TAG_PATTERN.search(text)
        or SUB_AGENT_TAG_PATTERN.search(text)
    )


def strip_hallucinated_repl(text: str) -> str:
    """Remove hallucinated <repl>, <state>, and <sub_agent> tags from text."""

    cleaned = re.sub(r"<repl>.*?</repl>", "", text, flags=re.DOTALL)
    cleaned = re.sub(r"<state>.*?</state>", "", cleaned, flags=re.DOTALL)
    cleaned = re.sub(r"<sub_agent[^>]*>.*?</sub_agent>", "", cleaned, flags=re.DOTALL)
    return cleaned.strip()


__all__ = [
    "extract_python_blocks",
    "extract_code_blocks",
    "extract_final_answer",
    "extract_boxed_answers",
    "strip_final_answer",
    "has_hallucinated_repl",
    "strip_hallucinated_repl",
]
