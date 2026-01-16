"""Dense Retriever - поиск по эмбеддингам."""
from typing import List, Optional
import logging
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class DenseSearchResult:
    """Результат dense поиска."""
    doc_id: str
    text: str
    score: float
    metadata: dict


class DenseRetriever:
    """
    Dense Retriever на основе векторных эмбеддингов.
    
    Использует OpenSearch kNN search для поиска похожих документов.
    """
    
    def __init__(
        self,
        opensearch_client,
        embedding_client,
        index_name: str,
        embedding_field: str = "embedding",
        text_field: str = "context"
    ):
        """
        Args:
            opensearch_client: Клиент OpenSearch
            embedding_client: Клиент для генерации эмбеддингов
            index_name: Имя индекса
            embedding_field: Поле с эмбеддингами
            text_field: Поле с текстом
        """
        self.client = opensearch_client
        self.embedding_client = embedding_client
        self.index_name = index_name
        self.embedding_field = embedding_field
        self.text_field = text_field
    
    async def get_embedding(self, text: str) -> List[float]:
        """Получает эмбеддинг для текста."""
        return await self.embedding_client.embed(text)
    
    async def search(
        self,
        query: str,
        top_k: int = 10,
        filters: Optional[dict] = None
    ) -> List[DenseSearchResult]:
        """
        Выполняет dense поиск.
        
        Args:
            query: Поисковый запрос
            top_k: Количество результатов
            filters: Опциональные фильтры
            
        Returns:
            Список результатов
        """
        # Получаем эмбеддинг запроса
        query_embedding = await self.get_embedding(query)
        
        # Строим kNN запрос
        knn_query = {
            "knn": {
                self.embedding_field: {
                    "vector": query_embedding,
                    "k": top_k
                }
            }
        }
        
        # Добавляем фильтры если есть
        if filters:
            knn_query["knn"][self.embedding_field]["filter"] = {
                "bool": {
                    "must": [
                        {"term": {k: v}} for k, v in filters.items()
                    ]
                }
            }
        
        try:
            response = self.client.search(
                index=self.index_name,
                body={
                    "size": top_k,
                    "query": knn_query,
                    "_source": [self.text_field, "doc_id", "metadata"]
                }
            )
            
            results = []
            for hit in response["hits"]["hits"]:
                results.append(DenseSearchResult(
                    doc_id=hit["_id"],
                    text=hit["_source"].get(self.text_field, ""),
                    score=hit["_score"],
                    metadata=hit["_source"].get("metadata", {})
                ))
            
            logger.info(f"Dense search returned {len(results)} results")
            return results
            
        except Exception as e:
            logger.error(f"Dense search failed: {e}")
            return []
    
    async def search_multiple(
        self,
        queries: List[str],
        top_k: int = 10
    ) -> List[List[DenseSearchResult]]:
        """
        Выполняет поиск по нескольким запросам (для HyDE).
        
        Args:
            queries: Список запросов
            top_k: Количество результатов на запрос
            
        Returns:
            Список списков результатов
        """
        all_results = []
        for query in queries:
            results = await self.search(query, top_k)
            all_results.append(results)
        return all_results

