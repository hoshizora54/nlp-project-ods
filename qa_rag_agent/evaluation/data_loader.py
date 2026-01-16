"""Загрузчик данных SberQuAD."""
import pandas as pd
from typing import List, Optional, Tuple
from dataclasses import dataclass
import logging

logger = logging.getLogger(__name__)


@dataclass
class SberQuADSample:
    """Один пример из SberQuAD."""
    id: str
    question: str
    context: str
    answers: List[str]
    answer_starts: List[int]
    title: str = ""


def load_sberquad(
    file_path: str,
    max_samples: Optional[int] = None,
    seed: int = 42
) -> List[SberQuADSample]:
    """
    Загружает данные SberQuAD из parquet файла.
    
    Args:
        file_path: Путь к parquet файлу
        max_samples: Максимальное количество примеров
        seed: Seed для случайной выборки
        
    Returns:
        Список SberQuADSample
    """
    df = pd.read_parquet(file_path)
    
    if max_samples and max_samples < len(df):
        df = df.sample(n=max_samples, random_state=seed)
    
    samples = []
    for _, row in df.iterrows():
        answers_data = row['answers']
        
        # Парсим answers
        if isinstance(answers_data, dict):
            answer_texts = list(answers_data.get('text', []))
            answer_starts = list(answers_data.get('answer_start', []))
        else:
            answer_texts = []
            answer_starts = []
        
        sample = SberQuADSample(
            id=str(row['id']),
            question=row['question'],
            context=row['context'],
            answers=answer_texts,
            answer_starts=answer_starts,
            title=row.get('title', '')
        )
        samples.append(sample)
    
    logger.info(f"Loaded {len(samples)} samples from {file_path}")
    return samples


def prepare_for_indexing(samples: List[SberQuADSample]) -> List[dict]:
    """
    Подготавливает данные для индексации в OpenSearch.
    
    Args:
        samples: Список примеров
        
    Returns:
        Список документов для индексации
    """
    # Группируем по уникальным контекстам
    seen_contexts = set()
    documents = []
    
    for sample in samples:
        ctx_hash = hash(sample.context)
        if ctx_hash not in seen_contexts:
            seen_contexts.add(ctx_hash)
            documents.append({
                "doc_id": f"ctx_{len(documents)}",
                "context": sample.context,
                "title": sample.title,
                "metadata": {
                    "source": "sberquad"
                }
            })
    
    logger.info(f"Prepared {len(documents)} unique contexts for indexing")
    return documents


def split_train_test(
    samples: List[SberQuADSample],
    test_size: float = 0.2,
    seed: int = 42
) -> Tuple[List[SberQuADSample], List[SberQuADSample]]:
    """
    Разделяет данные на train и test.
    
    Args:
        samples: Список примеров
        test_size: Доля тестовой выборки
        seed: Seed для воспроизводимости
        
    Returns:
        (train_samples, test_samples)
    """
    import random
    random.seed(seed)
    
    shuffled = samples.copy()
    random.shuffle(shuffled)
    
    split_idx = int(len(shuffled) * (1 - test_size))
    
    return shuffled[:split_idx], shuffled[split_idx:]

