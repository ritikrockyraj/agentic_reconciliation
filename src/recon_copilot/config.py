"""Runtime configuration via environment variables / .env file."""

from __future__ import annotations

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # --- persistence -------------------------------------------------------
    database_url: str = "sqlite:///./data/dev.db"

    # --- LLM (OpenAI-compatible endpoint) ----------------------------------
    openai_api_key: str = ""
    openai_base_url: str | None = None
    model_name: str = "gpt-4o-mini"

    # --- decision thresholds ----------------------------------------------
    propose_threshold: float = 0.85   # conf >= this (and decision=match) -> pending_approval
    review_threshold: float = 0.55    # conf <  this (and decision=match) -> no proposal

    # --- agent limits --------------------------------------------------------
    max_candidates: int = 8           # top-K blocked pairs judged per record
    max_iterations: int = 12          # agent step cap per pair
    agent_verbose: bool = False

    # --- composite score weights ---------------------------------------------
    w_reference: float = 0.30
    w_amount: float = 0.25
    w_name: float = 0.20
    w_date: float = 0.15
    w_description: float = 0.10

    # --- evaluation ------------------------------------------------------------
    eval_seed: int = 13
    eval_pairs: int = 60

    @property
    def composite_weights(self) -> dict[str, float]:
        return {
            "reference": self.w_reference,
            "amount": self.w_amount,
            "name": self.w_name,
            "date": self.w_date,
            "description": self.w_description,
        }

    @property
    def llm_configured(self) -> bool:
        return bool(self.openai_api_key.strip())


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
