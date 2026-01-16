"""Reranker Agent - переранжирование результатов поиска."""
from typing import List, Tuple, Optional
from dataclasses import dataclass
import logging

logger = logging.getLogger(__name__)


@dataclass
class RetrievedChunk:
    """Извлечённый чанк с метаданными."""
    text: str
    score: float
    doc_id: str
    metadata: dict
    source: str  # dense, sparse, hyde


class RerankerAgent:
    """
    Reranker Agent для переранжирования результатов.
    
    Методы переранжирования:
    1. Cross-Encoder (neural reranking)
    2. LLM-based reranking
    3. Reciprocal Rank Fusion (RRF)
    
    Paper: "Passage Re-ranking with BERT"
    """
    
    LLM_RERANK_PROMPT = """Оцени релевантность документа для ответа на вопрос.

Вопрос: {question}

Документ: {document}

Оцени по шкале от 0 до 10, где:
- 0: документ совершенно не связан с вопросом
- 5: документ частично релевантен
- 10: документ содержит прямой ответ на вопрос

Ответь только числом от 0 до 10:"""

    def __init__(
        self,
        llm_client=None,
        cross_encoder_model: Optional[str] = None,
        method: str = "rrf",
        enabled: bool = True
    ):
        """
        Args:
            llm_client: Клиент LLM для LLM-based reranking
            cross_encoder_model: Модель cross-encoder
            method: Метод переранжирования (rrf, cross_encoder, llm)
            enabled: Включен ли reranker
        """
        self.llm_client = llm_client
        self.cross_encoder_model = cross_encoder_model
        self.method = method
        self.enabled = enabled
        self._cross_encoder = None
    
    def reciprocal_rank_fusion(
        self,
        rankings: List[List[RetrievedChunk]],
        k: int = 60
    ) -> List[RetrievedChunk]:
        """
        Reciprocal Rank Fusion для объединения нескольких ранжирований.
        
        RRF(d) = Σ 1/(k + rank_i(d))
        
        Args:
            rankings: Список списков результатов от разных retriever'ов
            k: Параметр сглаживания (обычно 60)
            
        Returns:
            Объединённый отсортированный список
        """
        # Собираем все уникальные документы
        doc_scores = {}
        doc_objects = {}
        
        for ranking in rankings:
            for rank, chunk in enumerate(ranking):
                doc_key = chunk.doc_id
                rrf_score = 1.0 / (k + rank + 1)
                
                if doc_key not in doc_scores:
                    doc_scores[doc_key] = 0.0
                    doc_objects[doc_key] = chunk
                
                doc_scores[doc_key] += rrf_score
        
        # Сортируем по RRF score
        sorted_docs = sorted(
            doc_scores.items(),
            key=lambda x: x[1],
            reverse=True
        )
        
        # Обновляем scores и возвращаем
        results = []
        for doc_id, rrf_score in sorted_docs:
            chunk = doc_objects[doc_id]
            chunk.score = rrf_score
            results.append(chunk)
        
        logger.info(f"RRF merged {sum(len(r) for r in rankings)} chunks into {len(results)}")
        return results
    
    async def rerank_with_llm(
        self,
        question: str,
        chunks: List[RetrievedChunk],
        top_k: int = 5
    ) -> List[RetrievedChunk]:
        """
        Переранжирование с помощью LLM.
        
        Args:
            question: Вопрос пользователя
            chunks: Список чанков для переранжирования
            top_k: Количество результатов
            
        Returns:
            Переранжированный список
        """
        if not self.llm_client:
            logger.warning("LLM client not provided, returning original order")
            return chunks[:top_k]
        
        scored_chunks = []
        
        for chunk in chunks:
            try:
                prompt = self.LLM_RERANK_PROMPT.format(
                    question=question,
                    document=chunk.text[:500]
                )
                response = await self.llm_client.generate(prompt, max_tokens=5)
                
                # Извлекаем число
                score = self._extract_score(response)
                scored_chunks.append((chunk, score))
                
            except Exception as e:
                logger.warning(f"LLM reranking failed for chunk: {e}")
                scored_chunks.append((chunk, chunk.score))
        
        # Сортируем по LLM score
        scored_chunks.sort(key=lambda x: x[1], reverse=True)
        
        results = []
        for chunk, llm_score in scored_chunks[:top_k]:
            chunk.score = llm_score / 10.0  # Нормализуем
            results.append(chunk)
        
        return results
    
    def _extract_score(self, text: str) -> float:
        """Извлекает числовой score из текста."""
        import re
        match = re.search(r'(\d+(?:\.\d+)?)', text.strip())
        if match:
            score = float(match.group(1))
            return min(max(score, 0), 10)
        return 5.0
    
    async def rerank(
        self,
        question: str,
        chunks: List[RetrievedChunk],
        top_k: int = 5
    ) -> List[RetrievedChunk]:
        """
        Главный метод переранжирования.
        
        Args:
            question: Вопрос
            chunks: Чанки для переранжирования
            top_k: Количество результатов
            
        Returns:
            Переранжированные чанки
        """
        if not self.enabled:
            return chunks[:top_k]
        
        if self.method == "llm":
            return await self.rerank_with_llm(question, chunks, top_k)
        elif self.method == "cross_encoder":
            # TODO: Implement cross-encoder
            return chunks[:top_k]
        else:  # rrf - уже применён при fusion
            return chunks[:top_k]

