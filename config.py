from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
    )

    openai_base_url: str
    openai_api_key: str = "not-needed"
    model_name: str = "qwen/qwen3.6-27b"
    default_concurrency: int = 20
    request_timeout: float = 600.0
    chunk_size: int = 3000
    chunk_size: int = 3000
