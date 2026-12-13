"""Tests never call an LLM, but settings require a Gemini key to load."""

import os

os.environ.setdefault("GEMINI_API_KEY", "test-key-not-used")
