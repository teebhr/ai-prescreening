import os
from typing import Optional
from pydantic_settings import BaseSettings, SettingsConfigDict

# Patch langchain_google_genai retry kwargs bug for google-genai compatibility
try:
    import langchain_google_genai.chat_models as _gm
    _orig_chat_with_retry = _gm._chat_with_retry

    def _patched_chat_with_retry(generation_method, **kwargs):
        filtered_kwargs = {
            k: v for k, v in kwargs.items()
            if k not in ("max_retries", "wait_exponential_multiplier", "wait_exponential_min", "wait_exponential_max")
        }
        return _orig_chat_with_retry(generation_method, **filtered_kwargs)

    _gm._chat_with_retry = _patched_chat_with_retry
except Exception:
    pass


class Settings(BaseSettings):
    """
    Application configuration settings loaded from environment variables or .env file.
    """
    # API Keys
    google_api_key: Optional[str] = None
    mineru_api_key: Optional[str] = None

    # LLM Settings
    gemma_model_name: str = "gemma-4b"
    llm_temperature: float = 0.2

    # MinerU API Settings
    mineru_api_url: str = "https://mineru.net/api/v4/file-urls/batch"
    mineru_timeout: int = 200  # seconds

    # FastAPI App Settings
    app_title: str = "AI Resume Screening API"
    app_version: str = "1.0.0"
    app_description: str = (
        "API for evaluating candidate PDF resumes against job descriptions "
        "using Gemma 4b via Google AI Studio and MinerU PDF parsing."
    )

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )


# Instantiate global settings
settings = Settings()
