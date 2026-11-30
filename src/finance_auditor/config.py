"""Configuration loader for FinancePolicyAuditor."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parents[2]
POLICIES_DIR = PROJECT_ROOT / "data" / "policies"
SAMPLE_CLAIMS_PATH = PROJECT_ROOT / "data" / "sample_claims.json"


@dataclass(frozen=True)
class Settings:
    llm_provider: str
    azure_endpoint: str
    azure_api_key: str
    azure_deployment: str
    azure_api_version: str
    anthropic_api_key: str
    anthropic_model: str
    chroma_persist_dir: Path
    embedding_backend: str
    llm_timeout_s: float

    @property
    def is_llm_configured(self) -> bool:
        if self.llm_provider == "azure_openai":
            return bool(self.azure_endpoint and self.azure_api_key and self.azure_deployment)
        if self.llm_provider == "anthropic":
            return bool(self.anthropic_api_key and self.anthropic_model)
        return False


def get_settings() -> Settings:
    persist_raw = os.getenv("CHROMA_PERSIST_DIR", ".chroma_db").strip()
    persist_path = Path(persist_raw)
    if not persist_path.is_absolute():
        persist_path = PROJECT_ROOT / persist_path

    return Settings(
        llm_provider=os.getenv("LLM_PROVIDER", "azure_openai").strip().lower(),
        azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT", "").strip().rstrip("/"),
        azure_api_key=os.getenv("AZURE_OPENAI_API_KEY", "").strip(),
        azure_deployment=os.getenv("AZURE_OPENAI_DEPLOYMENT", "gpt-4o-mini").strip(),
        azure_api_version=os.getenv("AZURE_OPENAI_API_VERSION", "2024-10-21").strip(),
        anthropic_api_key=os.getenv("ANTHROPIC_API_KEY", "").strip(),
        anthropic_model=os.getenv("ANTHROPIC_MODEL", "claude-3-5-sonnet-latest").strip(),
        chroma_persist_dir=persist_path,
        embedding_backend=os.getenv("EMBEDDING_BACKEND", "local_hash").strip().lower(),
        llm_timeout_s=float(os.getenv("LLM_TIMEOUT_S", "30")),
    )
