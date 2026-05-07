from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
    )

    openai_base_url: str
    openai_api_key: str = "not-needed"
    model_name: str = "qwen/qwen3.6-27b"
    discovery_model_name: str = "qwen/qwen3.6-27b"
    profile_model_name: str = "qwen/qwen3.6-27b"
    default_concurrency: int = 100
    discovery_concurrency: int | None = None
    profile_concurrency: int | None = None

    # Boundary debate settings
    num_boundary_analysts: int = 3
    max_debate_rounds: int = 4
