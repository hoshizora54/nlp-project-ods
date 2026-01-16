"""Answer Agent - генерация и извлечение ответов."""
from typing import List, Optional, Tuple
from dataclasses import dataclass
import logging
import re

logger = logging.getLogger(__name__)


@dataclass
class Answer:
    """Структура ответа."""
    text: str
    confidence: float
    source_chunk: str
    span_start: Optional[int] = None
    span_end: Optional[int] = None
    reasoning: Optional[str] = None


class AnswerAgent:
    """
    Answer Agent для извлечения и генерации ответов.
    
    Задачи:
    1. Extractive QA - извлечение span из контекста
    2. Abstractive QA - генерация ответа
    3. Chain-of-Thought reasoning
    
    Для SberQuAD нужен extractive подход с точным span.
    """
    
    EXTRACT_ANSWER_PROMPT = """Найди точный ответ на вопрос в тексте.

Вопрос: {question}

Текст: {context}

Инструкции:
1. Найди в тексте фрагмент, который отвечает на вопрос
2. Ответ должен быть ДОСЛОВНОЙ цитатой из текста
3. Ответ должен быть максимально коротким, но полным

Ответ (только цитата из текста):"""

    COT_PROMPT = """Ответь на вопрос, используя цепочку рассуждений.

Вопрос: {question}

Контекст: {context}

Шаги:
1. Что спрашивается в вопросе?
2. Какая информация в контексте относится к вопросу?
3. Какой точный ответ можно извлечь?

Рассуждение:"""

    def __init__(
        self,
        llm_client,
        use_cot: bool = True,
        extractive_mode: bool = True
    ):
        """
        Args:
            llm_client: Клиент LLM
            use_cot: Использовать Chain-of-Thought
            extractive_mode: Режим извлечения (vs генерации)
        """
        self.llm_client = llm_client
        self.use_cot = use_cot
        self.extractive_mode = extractive_mode
    
    async def extract_answer(
        self,
        question: str,
        context: str
    ) -> Answer:
        """
        Извлекает ответ из контекста.
        
        Args:
            question: Вопрос
            context: Контекст для поиска ответа
            
        Returns:
            Answer с извлечённым ответом
        """
        prompt = self.EXTRACT_ANSWER_PROMPT.format(
            question=question,
            context=context
        )
        
        try:
            response = await self.llm_client.generate(prompt, max_tokens=100)
            answer_text = response.strip().strip('"\'')
            
            # Находим span в контексте
            span_start, span_end = self._find_span(context, answer_text)
            
            # Вычисляем confidence
            confidence = 0.9 if span_start is not None else 0.5
            
            return Answer(
                text=answer_text,
                confidence=confidence,
                source_chunk=context,
                span_start=span_start,
                span_end=span_end
            )
            
        except Exception as e:
            logger.error(f"Answer extraction failed: {e}")
            return Answer(
                text="",
                confidence=0.0,
                source_chunk=context
            )
    
    async def generate_answer_with_cot(
        self,
        question: str,
        contexts: List[str]
    ) -> Answer:
        """
        Генерирует ответ с Chain-of-Thought рассуждением.
        
        Args:
            question: Вопрос
            contexts: Список релевантных контекстов
            
        Returns:
            Answer с рассуждением
        """
        combined_context = "\n\n".join(contexts[:3])
        
        prompt = self.COT_PROMPT.format(
            question=question,
            context=combined_context
        )
        
        try:
            reasoning = await self.llm_client.generate(prompt, max_tokens=300)
            
            # Извлекаем финальный ответ из рассуждения
            final_answer = await self._extract_final_answer(
                question, combined_context, reasoning
            )
            
            span_start, span_end = self._find_span(combined_context, final_answer)
            
            return Answer(
                text=final_answer,
                confidence=0.85,
                source_chunk=combined_context,
                span_start=span_start,
                span_end=span_end,
                reasoning=reasoning
            )
            
        except Exception as e:
            logger.error(f"CoT generation failed: {e}")
            return await self.extract_answer(question, combined_context)
    
    async def _extract_final_answer(
        self,
        question: str,
        context: str,
        reasoning: str
    ) -> str:
        """Извлекает финальный ответ из рассуждения."""
        prompt = f"""На основе рассуждения, дай короткий ответ на вопрос.

Вопрос: {question}
Рассуждение: {reasoning}

Короткий ответ (только факт, без объяснений):"""
        
        response = await self.llm_client.generate(prompt, max_tokens=50)
        return response.strip()
    
    def _find_span(
        self, 
        context: str, 
        answer: str
    ) -> Tuple[Optional[int], Optional[int]]:
        """Находит позицию ответа в контексте."""
        if not answer:
            return None, None
        
        # Точное совпадение
        idx = context.lower().find(answer.lower())
        if idx != -1:
            return idx, idx + len(answer)
        
        # Нечёткий поиск - ищем самое длинное совпадение
        words = answer.split()
        for length in range(len(words), 0, -1):
            for start in range(len(words) - length + 1):
                substring = " ".join(words[start:start + length])
                idx = context.lower().find(substring.lower())
                if idx != -1 and len(substring) > 10:
                    return idx, idx + len(substring)
        
        return None, None
    
    async def answer(
        self,
        question: str,
        contexts: List[str]
    ) -> Answer:
        """
        Главный метод генерации ответа.
        
        Args:
            question: Вопрос
            contexts: Список контекстов
            
        Returns:
            Answer
        """
        if not contexts:
            return Answer(
                text="Не удалось найти ответ",
                confidence=0.0,
                source_chunk=""
            )
        
        if self.use_cot and len(contexts) > 1:
            return await self.generate_answer_with_cot(question, contexts)
        else:
            return await self.extract_answer(question, contexts[0])

