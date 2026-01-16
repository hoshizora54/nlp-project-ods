"""Метрики для оценки QA системы (SQuAD-style)."""
import re
import string
from typing import List, Dict, Tuple
from collections import Counter


def normalize_answer(s: str) -> str:
    """
    Нормализация ответа для сравнения.
    
    - Приводит к нижнему регистру
    - Удаляет пунктуацию
    - Удаляет артикли (для английского)
    - Удаляет лишние пробелы
    """
    def remove_articles(text):
        # Для русского языка артиклей нет
        return text
    
    def white_space_fix(text):
        return ' '.join(text.split())
    
    def remove_punc(text):
        exclude = set(string.punctuation)
        return ''.join(ch for ch in text if ch not in exclude)
    
    def lower(text):
        return text.lower()
    
    return white_space_fix(remove_articles(remove_punc(lower(s))))


def compute_exact_match(prediction: str, ground_truth: str) -> float:
    """
    Exact Match (EM) метрика.
    
    Возвращает 1.0 если нормализованные ответы совпадают, иначе 0.0.
    """
    return float(normalize_answer(prediction) == normalize_answer(ground_truth))


def compute_f1(prediction: str, ground_truth: str) -> float:
    """
    F1 Score на уровне токенов.
    
    F1 = 2 * (precision * recall) / (precision + recall)
    """
    pred_tokens = normalize_answer(prediction).split()
    truth_tokens = normalize_answer(ground_truth).split()
    
    if len(pred_tokens) == 0 or len(truth_tokens) == 0:
        return float(pred_tokens == truth_tokens)
    
    common = Counter(pred_tokens) & Counter(truth_tokens)
    num_same = sum(common.values())
    
    if num_same == 0:
        return 0.0
    
    precision = num_same / len(pred_tokens)
    recall = num_same / len(truth_tokens)
    f1 = (2 * precision * recall) / (precision + recall)
    
    return f1


def compute_metrics_for_sample(
    prediction: str, 
    ground_truths: List[str]
) -> Dict[str, float]:
    """
    Вычисляет метрики для одного примера.
    
    Берёт максимум по всем ground truth ответам.
    """
    exact_match = max(compute_exact_match(prediction, gt) for gt in ground_truths)
    f1 = max(compute_f1(prediction, gt) for gt in ground_truths)
    
    return {
        "exact_match": exact_match,
        "f1": f1
    }


def evaluate_predictions(
    predictions: List[str],
    ground_truths: List[List[str]]
) -> Dict[str, float]:
    """
    Оценка предсказаний на всём датасете.
    
    Args:
        predictions: Список предсказанных ответов
        ground_truths: Список списков правильных ответов
        
    Returns:
        Словарь с метриками: EM, F1, и их средние значения
    """
    assert len(predictions) == len(ground_truths)
    
    total_em = 0.0
    total_f1 = 0.0
    
    for pred, gts in zip(predictions, ground_truths):
        metrics = compute_metrics_for_sample(pred, gts)
        total_em += metrics["exact_match"]
        total_f1 += metrics["f1"]
    
    n = len(predictions)
    
    return {
        "exact_match": total_em / n * 100,  # в процентах
        "f1": total_f1 / n * 100,
        "num_samples": n
    }


def compute_retrieval_metrics(
    retrieved_contexts: List[List[str]],
    gold_contexts: List[str],
    k_values: List[int] = [1, 3, 5, 10]
) -> Dict[str, float]:
    """
    Метрики качества retrieval.
    
    Args:
        retrieved_contexts: Список списков извлечённых контекстов
        gold_contexts: Список правильных контекстов
        k_values: Значения K для Recall@K
        
    Returns:
        Словарь с метриками
    """
    metrics = {}
    
    for k in k_values:
        hits = 0
        for retrieved, gold in zip(retrieved_contexts, gold_contexts):
            # Проверяем, есть ли gold context в топ-K
            top_k = retrieved[:k]
            # Нечёткое сравнение - gold должен быть подстрокой
            for ctx in top_k:
                if gold.lower() in ctx.lower() or ctx.lower() in gold.lower():
                    hits += 1
                    break
        
        metrics[f"recall@{k}"] = hits / len(gold_contexts) * 100
    
    # MRR
    mrr_sum = 0.0
    for retrieved, gold in zip(retrieved_contexts, gold_contexts):
        for rank, ctx in enumerate(retrieved, 1):
            if gold.lower() in ctx.lower() or ctx.lower() in gold.lower():
                mrr_sum += 1.0 / rank
                break
    
    metrics["mrr"] = mrr_sum / len(gold_contexts) * 100
    
    return metrics

