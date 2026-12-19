"""Application configuration loaded from environment variables."""

from functools import lru_cache
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = BACKEND_DIR.parent


class Settings(BaseSettings):
    """Settings for the Ruru FastAPI backend."""

    app_name: str = "Ruru"
    assistant_name: str = "Ruru"
    assistant_role: str = "Personal Cognitive Digital Twin"
    default_user_name: str = "Srivan"
    app_version: str = "0.1.0"
    backend_host: str = "127.0.0.1"
    backend_port: int = Field(default=8000, ge=1, le=65535)
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"

    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen3.5:4b"
    ollama_fallback_model: str = "qwen2.5:7b"
    ollama_enable_thinking: bool = False
    ollama_request_timeout: float = Field(default=180.0, gt=0.0, le=600.0)

    agent_max_iterations: int = Field(default=8, ge=1, le=20)
    agent_max_execution_seconds: float = Field(default=240.0, gt=0.0, le=600.0)
    agent_tool_timeout_seconds: float = Field(default=25.0, gt=0.0, le=120.0)
    agent_max_tool_output_chars: int = Field(default=14000, ge=500, le=100_000)

    search_provider: str = "free"
    brave_search_api_key: str = ""
    brave_country: str = "IN"
    brave_search_lang: str = "en"
    brave_ui_lang: str = "en-IN"
    brave_search_timeout: float = Field(default=20.0, gt=0.0, le=120.0)

    default_timezone: str = "Asia/Kolkata"

    research_max_search_calls: int = Field(default=6, ge=1, le=20)
    research_max_webpage_reads: int = Field(default=6, ge=1, le=20)
    research_max_results_per_search: int = Field(default=20, ge=1, le=20)
    research_webpage_timeout: float = Field(default=8.0, gt=0.0, le=120.0)
    research_max_response_bytes: int = Field(default=6_000_000, ge=10_000, le=20_000_000)
    research_max_extracted_chars: int = Field(default=10_000, ge=500, le=100_000)
    research_max_redirects: int = Field(default=5, ge=0, le=10)
    research_min_full_text_broad: int = Field(default=2, ge=1, le=10)
    research_min_full_text_narrow: int = Field(default=1, ge=1, le=10)
    research_enable_fallback_reading: bool = True
    research_enable_grounding_review: bool = False

    browser_enabled: bool = True
    browser_navigation_timeout: int = Field(default=20_000, ge=2000, le=120_000)
    browser_max_pages_per_execution: int = Field(default=2, ge=1, le=10)
    browser_max_content_chars: int = Field(default=12_000, ge=500, le=100_000)
    browser_max_redirects: int = Field(default=5, ge=0, le=10)
    browser_render_wait_ms: int = Field(default=1500, ge=0, le=15_000)
    browser_max_subresources: int = Field(default=60, ge=5, le=200)

    data_dir: str = str(PROJECT_ROOT / "data")
    database_path: str = str(PROJECT_ROOT / "data" / "local_news_ai.db")
    sqlite_busy_timeout_ms: int = Field(default=5000, ge=500, le=60_000)
    sqlite_enable_wal: bool = True

    log_dir: str = str(PROJECT_ROOT / "data" / "logs")
    log_level: str = "INFO"

    companion_enabled: bool = True
    companion_host: str = "127.0.0.1"
    companion_port: int = Field(default=8765, ge=1024, le=65535)
    companion_auth_token: str = ""
    skills_workspace_root: str = str(PROJECT_ROOT)

    @field_validator("ollama_base_url")
    @classmethod
    def validate_ollama_url(cls, v: str) -> str:
        cleaned = v.strip().rstrip("/")
        if not cleaned.startswith(("http://", "https://")):
            raise ValueError("OLLAMA_BASE_URL must start with http:// or https://.")
        return cleaned

    @field_validator("ollama_model")
    @classmethod
    def validate_ollama_model(cls, v: str) -> str:
        cleaned = v.strip()
        if not cleaned:
            raise ValueError("OLLAMA_MODEL must not be empty.")
        return cleaned

    @field_validator("default_timezone")
    @classmethod
    def validate_default_timezone(cls, v: str) -> str:
        cleaned = v.strip()
        try:
            ZoneInfo(cleaned)
        except (ZoneInfoNotFoundError, ValueError) as exc:
            raise ValueError(f"DEFAULT_TIMEZONE '{cleaned}' is not a valid IANA timezone.") from exc
        return cleaned

    @field_validator("search_provider")
    @classmethod
    def validate_search_provider(cls, v: str) -> str:
        cleaned = v.strip().lower()
        if cleaned not in {"free", "brave"}:
            raise ValueError("SEARCH_PROVIDER must be 'free' or 'brave'.")
        return cleaned

    @field_validator("brave_country")
    @classmethod
    def validate_brave_country(cls, v: str) -> str:
        cleaned = v.strip().upper()
        if cleaned == "ALL" or (len(cleaned) == 2 and cleaned.isalpha()):
            return cleaned
        raise ValueError("BRAVE_COUNTRY must be a 2-letter ISO country code (e.g., IN, US) or ALL.")

    @field_validator("log_level")
    @classmethod
    def validate_log_level(cls, v: str) -> str:
        cleaned = v.strip().upper()
        if cleaned not in {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}:
            raise ValueError("LOG_LEVEL must be one of DEBUG, INFO, WARNING, ERROR, CRITICAL.")
        return cleaned

    @field_validator("cors_origins")
    @classmethod
    def validate_cors_origins(cls, v: str) -> str:
        origins = [o.strip() for o in v.split(",") if o.strip()]
        if not origins:
            raise ValueError("CORS_ORIGINS must contain at least one allowed local origin.")
        return ",".join(origins)

    @model_validator(mode="after")
    def validate_paths_and_limits(self) -> "Settings":
        if not self.database_path.strip():
            raise ValueError("DATABASE_PATH must not be empty.")
        raw_db = Path(self.database_path.strip())
        resolved_db = raw_db if raw_db.is_absolute() else (PROJECT_ROOT / raw_db).resolve()
        if resolved_db.exists() and resolved_db.is_dir():
            raise ValueError(f"DATABASE_PATH '{resolved_db}' points to a directory, not a file.")
        return self

    @property
    def resolved_log_dir(self) -> Path:
        """Resolve log directory path relative to project root if not absolute."""
        raw = Path(self.log_dir.strip())
        if raw.is_absolute():
            return raw
        return (PROJECT_ROOT / raw).resolve()

    model_config = SettingsConfigDict(
        env_file=(str(PROJECT_ROOT / ".env"), str(BACKEND_DIR / ".env")),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @property
    def cors_origin_list(self) -> list[str]:
        """Parse comma-separated CORS origins into a clean list."""
        return [
            origin.strip().rstrip("/")
            for origin in self.cors_origins.split(",")
            if origin.strip()
        ]

    @property
    def normalized_ollama_url(self) -> str:
        """Return Ollama base URL without a trailing slash."""
        return self.ollama_base_url.strip().rstrip("/")

    @property
    def resolved_database_path(self) -> Path:
        """Resolve database path relative to project root if not absolute."""
        raw = Path(self.database_path.strip())
        if raw.is_absolute():
            return raw
        return (PROJECT_ROOT / raw).resolve()


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()
