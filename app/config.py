from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    api_key: str

    embedding_model: str = "paraphrase-multilingual-MiniLM-L12-v2"

    faiss_index_path: str = "./data/faiss.index"
    faiss_metadata_path: str = "./data/metadata.json"

    top_k: int = 3

    gemini_api_key: str | None = None
    gemini_model: str = "gemini-flash-lite-latest"

    translation_backend: str = "mock"

    cors_origins: str = "*"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
    )

    @property
    def cors_origins_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",")]


@lru_cache
def get_settings() -> Settings:
    return Settings()
