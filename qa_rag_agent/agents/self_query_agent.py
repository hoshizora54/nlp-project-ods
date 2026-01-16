"""Self-Query Agent - извлечение метаданных и фильтров из запроса."""
from typing import Dict, List, Optional, Any
from dataclasses import dataclass
import logging
import json
import re

logger = logging.getLogger(__name__)


@dataclass
class ParsedQuery:
    """Результат разбора запроса."""
    original_query: str
    reformulated_query: str
    filters: Dict[str, Any]
    metadata_hints: Dict[str, str]
    confidence: float


class SelfQueryAgent:
    """
    Self-Query Agent для извлечения структурированной информации из запроса.
    
    Задачи:
    1. Извлечение метаданных (даты, категории, сущности)
    2. Переформулирование запроса для лучшего retrieval
    3. Генерация фильтров для structured search
    
    Paper: "Self-Querying Retrieval" (LangChain approach)
    """
    
    SELF_QUERY_PROMPT = """Ты помощник для анализа вопросов. Проанализируй вопрос и извлеки структурированную информацию.

Вопрос: {question}

Ответь в JSON формате:
{{
    "reformulated_query": "переформулированный запрос для поиска (более конкретный)",
    "entities": ["список упомянутых сущностей: люди, места, даты, термины"],
    "topic_category": "категория темы: история/наука/география/биология/другое",
    "time_period": "временной период, если упоминается, иначе null",
    "location": "географическое место, если упоминается, иначе null",
    "query_type": "тип вопроса: factoid/definition/list/comparison/causation"
}}

JSON:"""

    def __init__(
        self, 
        llm_client,
        enabled: bool = True,
        available_filters: Optional[List[str]] = None
    ):
        """
        Args:
            llm_client: Клиент для LLM
            enabled: Включен ли Self-Query
            available_filters: Список доступных полей для фильтрации
        """
        self.llm_client = llm_client
        self.enabled = enabled
        self.available_filters = available_filters or [
            "topic_category", "time_period", "location"
        ]
    
    async def parse_query(self, question: str) -> ParsedQuery:
        """
        Анализирует запрос и извлекает структурированную информацию.
        
        Args:
            question: Исходный вопрос
            
        Returns:
            ParsedQuery с извлечённой информацией
        """
        if not self.enabled:
            return ParsedQuery(
                original_query=question,
                reformulated_query=question,
                filters={},
                metadata_hints={},
                confidence=0.0
            )
        
        try:
            prompt = self.SELF_QUERY_PROMPT.format(question=question)
            response = await self.llm_client.generate(prompt, max_tokens=300)
            
            # Парсим JSON из ответа
            parsed = self._extract_json(response)
            
            # Строим фильтры
            filters = {}
            metadata_hints = {}
            
            if parsed.get("topic_category") and parsed["topic_category"] != "другое":
                metadata_hints["topic"] = parsed["topic_category"]
            
            if parsed.get("time_period"):
                metadata_hints["time_period"] = parsed["time_period"]
            
            if parsed.get("location"):
                metadata_hints["location"] = parsed["location"]
            
            if parsed.get("entities"):
                metadata_hints["entities"] = ", ".join(parsed["entities"])
            
            reformulated = parsed.get("reformulated_query", question)
            
            logger.info(f"Self-Query parsed: {parsed}")
            
            return ParsedQuery(
                original_query=question,
                reformulated_query=reformulated,
                filters=filters,
                metadata_hints=metadata_hints,
                confidence=0.8 if parsed else 0.0
            )
            
        except Exception as e:
            logger.warning(f"Self-Query parsing failed: {e}")
            return ParsedQuery(
                original_query=question,
                reformulated_query=question,
                filters={},
                metadata_hints={},
                confidence=0.0
            )
    
    def _extract_json(self, text: str) -> Dict:
        """Извлекает JSON из текста LLM."""
        # Пробуем найти JSON в тексте
        json_match = re.search(r'\{[\s\S]*\}', text)
        if json_match:
            try:
                return json.loads(json_match.group())
            except json.JSONDecodeError:
                pass
        return {}
    
    async def get_search_strategy(self, parsed: ParsedQuery) -> Dict[str, Any]:
        """
        Определяет стратегию поиска на основе разбора запроса.
        
        Returns:
            Словарь с параметрами поиска
        """
        strategy = {
            "use_dense": True,
            "use_sparse": True,
            "use_hyde": True,
            "boost_fields": {},
            "filters": parsed.filters,
        }
        
        # Для factoid вопросов делаем упор на точность
        query_type = parsed.metadata_hints.get("query_type", "")
        if query_type == "factoid":
            strategy["use_hyde"] = True
            strategy["top_k"] = 5
        elif query_type == "definition":
            strategy["boost_fields"]["context"] = 2.0
        elif query_type == "list":
            strategy["top_k"] = 10
        
        return strategy

