"""HyDE Agent - генерация гипотетических документов для улучшения retrieval."""
from typing import List, Optional
import logging
from abc import ABC, abstractmethod

logger = logging.getLogger(__name__)


class BaseLLMClient(ABC):
    """Абстрактный клиент для LLM."""
    
    @abstractmethod
    async def generate(self, prompt: str, max_tokens: int = 256) -> str:
        """Генерация текста."""
        pass


class HyDEAgent:
    """
    Hypothetical Document Embeddings (HyDE) Agent.
    
    Идея: вместо поиска по исходному вопросу, генерируем
    гипотетический ответ и ищем по нему. Это улучшает recall,
    так как гипотетический документ ближе к реальным документам
    в embedding space.
    
    Paper: "Precise Zero-Shot Dense Retrieval without Relevance Labels"
    https://arxiv.org/abs/2212.10496
    """
    
    HYDE_PROMPT_TEMPLATE = """Ты эксперт по русскому языку и истории. 
Тебе дан вопрос. Напиши короткий параграф (2-3 предложения), который мог бы быть ответом на этот вопрос.
Не говори "Я не знаю". Просто напиши правдоподобный ответ, даже если не уверен.

Вопрос: {question}

Гипотетический ответ:"""

    def __init__(
        self, 
        llm_client: BaseLLMClient,
        num_hypothetical: int = 3,
        enabled: bool = True
    ):
        """
        Args:
            llm_client: Клиент для вызова LLM
            num_hypothetical: Количество гипотетических документов
            enabled: Включен ли HyDE
        """
        self.llm_client = llm_client
        self.num_hypothetical = num_hypothetical
        self.enabled = enabled
    
    async def generate_hypothetical_documents(
        self, 
        question: str,
        context_hint: Optional[str] = None
    ) -> List[str]:
        """
        Генерирует гипотетические документы для вопроса.
        
        Args:
            question: Исходный вопрос пользователя
            context_hint: Опциональная подсказка о контексте
            
        Returns:
            Список гипотетических документов
        """
        if not self.enabled:
            return []
        
        hypothetical_docs = []
        
        prompt = self.HYDE_PROMPT_TEMPLATE.format(question=question)
        if context_hint:
            prompt += f"\n\nКонтекст: {context_hint}"
        
        for i in range(self.num_hypothetical):
            try:
                # Добавляем вариативность через температуру
                doc = await self.llm_client.generate(
                    prompt, 
                    max_tokens=150
                )
                if doc and len(doc.strip()) > 20:
                    hypothetical_docs.append(doc.strip())
                    logger.debug(f"HyDE doc {i+1}: {doc[:100]}...")
            except Exception as e:
                logger.warning(f"Failed to generate hypothetical doc {i+1}: {e}")
        
        logger.info(f"Generated {len(hypothetical_docs)} hypothetical documents")
        return hypothetical_docs
    
    async def expand_query(
        self, 
        question: str,
        context_hint: Optional[str] = None
    ) -> List[str]:
        """
        Расширяет запрос, добавляя гипотетические документы.
        
        Returns:
            Список запросов: [original_question, hyp_doc_1, hyp_doc_2, ...]
        """
        queries = [question]
        
        if self.enabled:
            hypothetical_docs = await self.generate_hypothetical_documents(
                question, context_hint
            )
            queries.extend(hypothetical_docs)
        
        return queries

