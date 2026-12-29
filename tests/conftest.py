"""
Shared test setup. Every test runs OFFLINE: no API key, no network, no cost.
"""

import pytest

from app.config import Settings


@pytest.fixture
def settings() -> Settings:
    """Settings for tests: a dummy key, and never read your real .env file."""
    return Settings(
        _env_file=None,
        groq_api_key="gsk-test-not-a-real-key",
        hf_token="hf-test-not-a-real-token",
    )
