"""Sparse Retriever - BM25 поиск."""
from typing import List, Optional
import logging
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class SparseSearchResult:
    """Результат sparse поиска."""
    doc_id: str
    text: str
    score: float
    metadata: dict


class SparseRetriever:
    """
    Sparse Retriever на основе BM25.
    
    Классический лексический поиск с поддержкой ngram и fuzzy matching.
    """
    
    def __init__(
        self,
        opensearch_client,
        index_name: str,
        search_fields: Optional[List[str]] = None
    ):
        """
        Args:
            opensearch_client: Клиент OpenSearch
            index_name: Имя индекса
            search_fields: Поля для поиска
        """
        self.client = opensearch_client
        self.index_name = index_name
        self.search_fields = search_fields or ["context", "context.ngram"]
    
    def search(
        self,
        query: str,
        top_k: int = 10,
        filters: Optional[dict] = None,
        use_fuzzy: bool = True
    ) -> List[SparseSearchResult]:
        """
        Выполняет BM25 поиск.
        
        Args:
            query: Поисковый запрос
            top_k: Количество результатов
            filters: Опциональные фильтры
            use_fuzzy: Использовать fuzzy matching
            
        Returns:
            Список результатов
        """
        # Строим multi_match запрос
        match_query = {
            "multi_match": {
                "query": query,
                "fields": self.search_fields,
                "type": "best_fields",
            }
        }
        
        if use_fuzzy:
            match_query["multi_match"]["fuzziness"] = "AUTO"
        
        # Основной запрос
        bool_query = {
            "bool": {
                "must": [match_query]
            }
        }
        
        # Добавляем фильтры
        if filters:
            bool_query["bool"]["filter"] = [
                {"term": {k: v}} for k, v in filters.items()
            ]
        
        try:
            response = self.client.search(
                index=self.index_name,
                body={
                    "size": top_k,
                    "query": bool_query,
                    "_source": ["context", "doc_id", "metadata"]
                }
            )
            
            results = []
            for hit in response["hits"]["hits"]:
                results.append(SparseSearchResult(
                    doc_id=hit["_id"],
                    text=hit["_source"].get("context", ""),
                    score=hit["_score"],
                    metadata=hit["_source"].get("metadata", {})
                ))
            
            logger.info(f"Sparse search returned {len(results)} results")
            return results
            
        except Exception as e:
            logger.error(f"Sparse search failed: {e}")
            return []

