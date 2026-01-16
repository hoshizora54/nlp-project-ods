"""Конфигурация RAG-агента для Question Answering."""
import os
from dataclasses import dataclass
from typing import Optional


@dataclass
class RAGConfig:
    """Настройки RAG системы."""
    
    # OpenSearch
    OPENSEARCH_URL: str = os.getenv("OPENSEARCH_URL", "https://localhost:9200")
    OPENSEARCH_USER: str = os.getenv("OPENSEARCH_USER", "")
    OPENSEARCH_PASSWORD: str = os.getenv("OPENSEARCH_PASSWORD", "")
    INDEX_NAME: str = os.getenv("QA_INDEX", "sberquad_index")
    
    # Embeddings (Yandex / OpenAI / Local)
    EMBEDDING_PROVIDER: str = os.getenv("EMBEDDING_PROVIDER", "yandex")  # yandex, openai, local
    YANDEX_API_KEY: str = os.getenv("YANDEX_API_KEY", "")
    YANDEX_FOLDER_ID: str = os.getenv("YANDEX_FOLDER_ID", "")
    OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
    
    # LLM для агентов
    LLM_PROVIDER: str = os.getenv("LLM_PROVIDER", "mistral")  # mistral, openai, yandex
    MISTRAL_API_KEY: str = os.getenv("MISTRAL_API_KEY", "")
    LLM_MODEL: str = os.getenv("LLM_MODEL", "mistral-small-latest")
    
    # RAG параметры
    CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "512"))
    CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "50"))
    TOP_K_RETRIEVAL: int = int(os.getenv("TOP_K_RETRIEVAL", "10"))
    TOP_K_RERANK: int = int(os.getenv("TOP_K_RERANK", "3"))
    
    # HyDE параметры
    HYDE_ENABLED: bool = os.getenv("HYDE_ENABLED", "true").lower() == "true"
    HYDE_NUM_HYPOTHETICAL: int = int(os.getenv("HYDE_NUM_HYPOTHETICAL", "3"))
    
    # Self-Query параметры
    SELF_QUERY_ENABLED: bool = os.getenv("SELF_QUERY_ENABLED", "true").lower() == "true"
    
    # Reranker
    RERANKER_ENABLED: bool = os.getenv("RERANKER_ENABLED", "true").lower() == "true"
    RERANKER_MODEL: str = os.getenv("RERANKER_MODEL", "cross-encoder")
    
    # Fusion
    FUSION_METHOD: str = os.getenv("FUSION_METHOD", "rrf")  # rrf, linear, learned


config = RAGConfig()

