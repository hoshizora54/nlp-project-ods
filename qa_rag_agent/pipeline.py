"""RAG Pipeline - главный класс для Question Answering."""
from typing import List, Optional, Dict, Any
from dataclasses import dataclass
import logging
import asyncio

from .agents import HyDEAgent, SelfQueryAgent, RerankerAgent, AnswerAgent
from .retrievers import HybridRetriever
from .config import config

logger = logging.getLogger(__name__)


@dataclass
class QAResult:
    """Результат QA системы."""
    question: str
    answer: str
    confidence: float
    source_contexts: List[str]
    span_start: Optional[int] = None
    span_end: Optional[int] = None
    reasoning: Optional[str] = None
    metadata: Dict[str, Any] = None


class RAGPipeline:
    """
    RAG Pipeline для Question Answering на SberQuAD.
    
    Компоненты:
    1. Self-Query Agent - анализ запроса
    2. HyDE Agent - генерация гипотетических документов
    3. Hybrid Retriever - dense + sparse + HyDE поиск
    4. Reranker - переранжирование
    5. Answer Agent - извлечение ответа
    """
    
    def __init__(
        self,
        llm_client,
        embedding_client,
        opensearch_client,
        index_name: str = None
    ):
        """
        Args:
            llm_client: Клиент LLM
            embedding_client: Клиент эмбеддингов
            opensearch_client: Клиент OpenSearch
            index_name: Имя индекса
        """
        self.llm_client = llm_client
        self.embedding_client = embedding_client
        self.opensearch_client = opensearch_client
        self.index_name = index_name or config.INDEX_NAME
        
        # Инициализация агентов
        self.self_query_agent = SelfQueryAgent(
            llm_client=llm_client,
            enabled=config.SELF_QUERY_ENABLED
        )
        
        self.hyde_agent = HyDEAgent(
            llm_client=llm_client,
            num_hypothetical=config.HYDE_NUM_HYPOTHETICAL,
            enabled=config.HYDE_ENABLED
        )
        
        self.reranker = RerankerAgent(
            llm_client=llm_client,
            method=config.FUSION_METHOD,
            enabled=config.RERANKER_ENABLED
        )
        
        self.answer_agent = AnswerAgent(
            llm_client=llm_client,
            use_cot=True,
            extractive_mode=True
        )
        
        # Инициализация retriever'ов (отложенная)
        self._retriever = None
    
    def _init_retrievers(self):
        """Инициализирует retriever'ы."""
        from .retrievers import DenseRetriever, SparseRetriever
        
        dense = DenseRetriever(
            opensearch_client=self.opensearch_client,
            embedding_client=self.embedding_client,
            index_name=self.index_name
        )
        
        sparse = SparseRetriever(
            opensearch_client=self.opensearch_client,
            index_name=self.index_name
        )
        
        self._retriever = HybridRetriever(
            dense_retriever=dense,
            sparse_retriever=sparse,
            reranker=self.reranker,
            hyde_agent=self.hyde_agent
        )
    
    @property
    def retriever(self) -> HybridRetriever:
        """Lazy initialization retriever."""
        if self._retriever is None:
            self._init_retrievers()
        return self._retriever
    
    async def answer(
        self,
        question: str,
        use_hyde: bool = None,
        use_self_query: bool = None,
        top_k: int = None
    ) -> QAResult:
        """
        Отвечает на вопрос.
        
        Args:
            question: Вопрос
            use_hyde: Использовать HyDE (override config)
            use_self_query: Использовать Self-Query (override config)
            top_k: Количество контекстов для ответа
            
        Returns:
            QAResult с ответом
        """
        use_hyde = use_hyde if use_hyde is not None else config.HYDE_ENABLED
        use_self_query = use_self_query if use_self_query is not None else config.SELF_QUERY_ENABLED
        top_k = top_k or config.TOP_K_RERANK
        
        metadata = {"use_hyde": use_hyde, "use_self_query": use_self_query}
        
        try:
            # 1. Self-Query анализ
            if use_self_query:
                parsed = await self.self_query_agent.parse_query(question)
                search_query = parsed.reformulated_query
                filters = parsed.filters
                metadata["self_query"] = {
                    "reformulated": search_query,
                    "metadata_hints": parsed.metadata_hints
                }
            else:
                search_query = question
                filters = None
            
            # 2. Retrieval
            chunks = await self.retriever.retrieve(
                query=search_query,
                top_k=top_k,
                use_hyde=use_hyde,
                filters=filters
            )
            
            if not chunks:
                return QAResult(
                    question=question,
                    answer="Не удалось найти релевантные документы",
                    confidence=0.0,
                    source_contexts=[],
                    metadata=metadata
                )
            
            # 3. Извлечение ответа
            contexts = [chunk.text for chunk in chunks]
            answer = await self.answer_agent.answer(question, contexts)
            
            return QAResult(
                question=question,
                answer=answer.text,
                confidence=answer.confidence,
                source_contexts=contexts,
                span_start=answer.span_start,
                span_end=answer.span_end,
                reasoning=answer.reasoning,
                metadata=metadata
            )
            
        except Exception as e:
            logger.error(f"Pipeline failed: {e}", exc_info=True)
            return QAResult(
                question=question,
                answer=f"Ошибка: {str(e)}",
                confidence=0.0,
                source_contexts=[],
                metadata=metadata
            )
    
    async def answer_batch(
        self,
        questions: List[str],
        **kwargs
    ) -> List[QAResult]:
        """
        Отвечает на несколько вопросов.
        
        Args:
            questions: Список вопросов
            **kwargs: Параметры для answer()
            
        Returns:
            Список QAResult
        """
        tasks = [self.answer(q, **kwargs) for q in questions]
        return await asyncio.gather(*tasks)


# Baseline методы для сравнения

class BaselineRetriever:
    """Baseline retriever - только BM25."""
    
    def __init__(self, opensearch_client, index_name: str):
        self.client = opensearch_client
        self.index_name = index_name
    
    def search(self, query: str, top_k: int = 5) -> List[str]:
        """Простой BM25 поиск."""
        response = self.client.search(
            index=self.index_name,
            body={
                "size": top_k,
                "query": {
                    "match": {
                        "context": query
                    }
                }
            }
        )
        return [hit["_source"]["context"] for hit in response["hits"]["hits"]]


class BaselinePipeline:
    """Baseline pipeline - BM25 + простой ответ."""
    
    def __init__(self, opensearch_client, llm_client, index_name: str):
        self.retriever = BaselineRetriever(opensearch_client, index_name)
        self.llm_client = llm_client
    
    async def answer(self, question: str, top_k: int = 3) -> QAResult:
        """Baseline ответ на вопрос."""
        contexts = self.retriever.search(question, top_k)
        
        if not contexts:
            return QAResult(
                question=question,
                answer="",
                confidence=0.0,
                source_contexts=[]
            )
        
        # Простой prompt без CoT
        prompt = f"""Ответь на вопрос используя контекст.

Контекст: {contexts[0]}

Вопрос: {question}

Ответ (кратко):"""
        
        answer = await self.llm_client.generate(prompt, max_tokens=100)
        
        return QAResult(
            question=question,
            answer=answer.strip(),
            confidence=0.5,
            source_contexts=contexts
        )

