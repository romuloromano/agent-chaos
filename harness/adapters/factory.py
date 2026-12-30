from __future__ import annotations

import os

from harness.adapters.anthropic import AnthropicAdapter
from harness.adapters.base import LLMAdapter
from harness.adapters.gemini import GeminiAdapter
from harness.adapters.ollama import OllamaAdapter
from harness.adapters.openai_adapter import OpenAIAdapter


def build_adapter(
    provider: str,
    model: str | None = None,
    api_key: str | None = None,
    base_url: str | None = None,
) -> LLMAdapter:
    """Create a configured LLMAdapter by provider name."""
    key = provider.strip().lower()

    if key == "ollama":
        return OllamaAdapter(
            model=model or "qwen2.5:3b",
            base_url=base_url or "http://localhost:11434",
        )
    if key == "gemini":
        return GeminiAdapter(
            model=model or "gemini-2.0-flash",
            api_key=api_key or os.getenv("GEMINI_API_KEY"),
            base_url=base_url or "https://generativelanguage.googleapis.com/v1beta",
        )
    if key == "openai":
        return OpenAIAdapter(
            model=model or "gpt-4o-mini",
            api_key=api_key or os.getenv("OPENAI_API_KEY"),
            base_url=base_url or "https://api.openai.com/v1",
        )
    if key in ("anthropic", "claude"):
        return AnthropicAdapter(
            model=model or "claude-3-5-sonnet-latest",
            api_key=api_key or os.getenv("ANTHROPIC_API_KEY"),
            base_url=base_url or "https://api.anthropic.com/v1",
        )
    if key == "deepseek":
        return OpenAIAdapter(
            model=model or "deepseek-chat",
            api_key=api_key or os.getenv("DEEPSEEK_API_KEY"),
            base_url=base_url or "https://api.deepseek.com/v1",
        )
    if key == "openrouter":
        return OpenAIAdapter(
            model=model or "deepseek/deepseek-r1",
            api_key=api_key or os.getenv("OPENROUTER_API_KEY"),
            base_url=base_url or "https://openrouter.ai/api/v1",
        )
    if key == "groq":
        return OpenAIAdapter(
            model=model or "llama-3.3-70b-versatile",
            api_key=api_key or os.getenv("GROQ_API_KEY"),
            base_url=base_url or "https://api.groq.com/openai/v1",
        )

    raise ValueError(
        f"Unsupported provider '{provider}'. "
        "Choose from: ollama, gemini, openai, anthropic, deepseek, openrouter, groq."
    )