"""Hybrid Retriever - объединение dense и sparse поиска."""
from typing import List, Optional, Dict, Any
import logging
from dataclasses import dataclass

from .dense_retriever import DenseRetriever, DenseSearchResult
from .sparse_retriever import SparseRetriever, SparseSearchResult
from ..agents.reranker_agent import RerankerAgent, RetrievedChunk

logger = logging.getLogger(__name__)


class HybridRetriever:
    """
    Hybrid Retriever объединяющий dense и sparse поиск.
    
    Поддерживает:
    - Dense (embedding) search
    - Sparse (BM25) search
    - HyDE (Hypothetical Document Embeddings)
    - Reciprocal Rank Fusion
    """
    
    def __init__(
        self,
        dense_retriever: Optional[DenseRetriever] = None,
        sparse_retriever: Optional[SparseRetriever] = None,
        reranker: Optional[RerankerAgent] = None,
        hyde_agent=None,
        fusion_k: int = 60
    ):
        """
        Args:
            dense_retriever: Dense retriever
            sparse_retriever: Sparse retriever
            reranker: Reranker agent
            hyde_agent: HyDE agent для генерации гипотетических документов
            fusion_k: Параметр k для RRF
        """
        self.dense = dense_retriever
        self.sparse = sparse_retriever
        self.reranker = reranker
        self.hyde_agent = hyde_agent
        self.fusion_k = fusion_k
    
    async def retrieve(
        self,
        query: str,
        top_k: int = 10,
        use_hyde: bool = True,
        use_dense: bool = True,
        use_sparse: bool = True,
        filters: Optional[Dict] = None
    ) -> List[RetrievedChunk]:
        """
        Выполняет гибридный поиск.
        
        Args:
            query: Поисковый запрос
            top_k: Количество результатов
            use_hyde: Использовать HyDE
            use_dense: Использовать dense search
            use_sparse: Использовать sparse search
            filters: Фильтры
            
        Returns:
            Список объединённых результатов
        """
        all_rankings = []
        
        # 1. Sparse (BM25) search
        if use_sparse and self.sparse:
            sparse_results = self.sparse.search(query, top_k * 2, filters)
            sparse_chunks = [
                RetrievedChunk(
                    text=r.text,
                    score=r.score,
                    doc_id=r.doc_id,
                    metadata=r.metadata,
                    source="sparse"
                )
                for r in sparse_results
            ]
            if sparse_chunks:
                all_rankings.append(sparse_chunks)
                logger.info(f"Sparse: {len(sparse_chunks)} results")
        
        # 2. Dense search (original query)
        if use_dense and self.dense:
            dense_results = await self.dense.search(query, top_k * 2, filters)
            dense_chunks = [
                RetrievedChunk(
                    text=r.text,
                    score=r.score,
                    doc_id=r.doc_id,
                    metadata=r.metadata,
                    source="dense"
                )
                for r in dense_results
            ]
            if dense_chunks:
                all_rankings.append(dense_chunks)
                logger.info(f"Dense: {len(dense_chunks)} results")
        
        # 3. HyDE search (hypothetical documents)
        if use_hyde and self.hyde_agent and self.dense:
            hyde_queries = await self.hyde_agent.expand_query(query)
            
            for i, hyde_query in enumerate(hyde_queries[1:], 1):  # Skip original
                hyde_results = await self.dense.search(hyde_query, top_k)
                hyde_chunks = [
                    RetrievedChunk(
                        text=r.text,
                        score=r.score,
                        doc_id=r.doc_id,
                        metadata=r.metadata,
                        source=f"hyde_{i}"
                    )
                    for r in hyde_results
                ]
                if hyde_chunks:
                    all_rankings.append(hyde_chunks)
            
            logger.info(f"HyDE: {len(hyde_queries) - 1} hypothetical queries")
        
        # 4. Объединяем через RRF
        if not all_rankings:
            return []
        
        if len(all_rankings) == 1:
            fused = all_rankings[0]
        else:
            fused = self.reranker.reciprocal_rank_fusion(
                all_rankings, 
                k=self.fusion_k
            ) if self.reranker else all_rankings[0]
        
        # 5. Rerank если нужно
        if self.reranker and self.reranker.method != "rrf":
            fused = await self.reranker.rerank(query, fused, top_k)
        
        return fused[:top_k]

