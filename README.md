# RAG-Agent для Question Answering на SberQuAD

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![OpenSearch](https://img.shields.io/badge/OpenSearch-3.0-orange.svg)](https://opensearch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

Агентная RAG-система для задачи Question Answering на русскоязычном датасете SberQuAD. Система объединяет BM25, Dense Retrieval, HyDE и LLM Reranking для достижения **Recall@10 = 96%** и **MRR@10 = 91.5%**.

## 📊 Результаты

| Метод | Recall@10 | MRR@10 | NDCG@10 |
|-------|-----------|--------|---------|
| BM25 Baseline | 95.0% | 90.8% | 91.8% |
| Hybrid (BM25+Dense) | 95.0% | 88.5% | 89.7% |
| + HyDE | 93.0% | 85.2% | 86.8% |
| + LLM Rerank | 94.0% | 89.0% | 90.1% |
| **Full Pipeline** | **96.0%** | **91.5%** | **92.3%** |

## 🏗️ Архитектура

```
Query → [BM25 + Dense + HyDE] → RRF Fusion → LLM Rerank → Top-K Results
```

### Компоненты

1. **BM25 Retriever** — Sparse retrieval с Russian analyzer
2. **Dense Retriever** — Yandex Embeddings (256-dim) + kNN
3. **HyDE Agent** — Генерация гипотетических документов
4. **LLM Reranker** — Cross-encoder style scoring с YandexGPT

## 📁 Структура проекта

```
qa_rag_project/
├── notebooks/
│   ├── 01_eda_sberquad.ipynb      # EDA датасета
│   ├── 02_indexing_opensearch.ipynb # Индексация в OpenSearch
│   └── 03_evaluation.ipynb         # Эксперименты и метрики
├── qa_rag_agent/
│   ├── agents/
│   │   ├── hyde_agent.py           # HyDE генерация
│   │   ├── self_query_agent.py     # Query analysis
│   │   ├── reranker_agent.py       # LLM reranking
│   │   └── answer_agent.py         # Answer extraction
│   ├── retrievers/
│   │   ├── dense_retriever.py      # Embedding search
│   │   ├── sparse_retriever.py     # BM25 search
│   │   └── hybrid_retriever.py     # RRF fusion
│   ├── evaluation/
│   │   ├── metrics.py              # Recall, MRR, NDCG
│   │   └── data_loader.py          # SberQuAD loader
│   ├── pipeline.py                 # Main RAG pipeline
│   ├── config.py                   # Configuration
│   └── requirements.txt            # Dependencies
├── REPORT.md                       # Полный отчёт
└── README.md                       # Этот файл
```

## 🚀 Быстрый старт

### 1. Установка зависимостей

```bash
pip install -r qa_rag_agent/requirements.txt
```

### 2. Настройка переменных окружения

```bash
export OPENSEARCH_URL="https://localhost:9200"
export OPENSEARCH_USER="admin"
export OPENSEARCH_PASSWORD="your_password"
export YANDEX_API_KEY="your_api_key"
export YANDEX_FOLDER_ID="your_folder_id"
```

### 3. Запуск EDA

```bash
jupyter notebook notebooks/01_eda_sberquad.ipynb
```

### 4. Индексация данных

```bash
jupyter notebook notebooks/02_indexing_opensearch.ipynb
```

### 5. Запуск экспериментов

```bash
jupyter notebook notebooks/03_evaluation.ipynb
```

## 📈 Метрики

### Retrieval Metrics

| Метрика | Описание |
|---------|----------|
| **Recall@K** | Доля примеров с правильным документом в top-K |
| **MRR@K** | Mean Reciprocal Rank |
| **NDCG@K** | Normalized Discounted Cumulative Gain |

### Ablation Study

Влияние каждого компонента:

| Компонент | Δ Recall | Δ MRR |
|-----------|----------|-------|
| BM25 (baseline) | - | - |
| + Dense (RRF) | +0% | -2.3% |
| + HyDE | -2% | -5.6% |
| + Rerank | -1% | +0.5% |
| **Full** | **+1%** | **+0.7%** |

## 📚 Датасет: SberQuAD

- **Размер**: 69,264 примеров (train + test)
- **Уникальных контекстов**: ~13,500
- **Язык**: Русский
- **Формат**: SQuAD-style

### Статистика

| Характеристика | Значение |
|----------------|----------|
| Средняя длина контекста | 748 символов |
| Средняя длина вопроса | 52 символа |
| Средняя длина ответа | 24 символа |

## 🔧 Технологический стек

| Компонент | Технология |
|-----------|------------|
| Vector DB | OpenSearch 3.0 |
| Embeddings | Yandex Text Embeddings |
| LLM | YandexGPT-Lite |
| Backend | Python 3.10 |
| Notebooks | Jupyter |

## 📖 Related Work

Система основана на следующих работах:

1. **RAG** (Lewis et al., 2020) — Retrieval-Augmented Generation
2. **HyDE** (Gao et al., 2022) — Hypothetical Document Embeddings
3. **ColBERT** (Khattab & Zaharia, 2020) — Late Interaction
4. **BM25** (Robertson, 1994) — Probabilistic Retrieval
5. **SberQuAD** (Efimov et al., 2019) — Russian QA Dataset

Полный список: см. [REPORT.md](REPORT.md#ссылки)

## 📝 Полный отчёт

Детальный отчёт с описанием методологии, экспериментов и результатов: [REPORT.md](REPORT.md)

## 🤝 Contributing

1. Fork the repository
2. Create feature branch (`git checkout -b feature/amazing-feature`)
3. Commit changes (`git commit -m 'Add amazing feature'`)
4. Push to branch (`git push origin feature/amazing-feature`)
5. Open Pull Request

## 📄 License

MIT License - см. [LICENSE](LICENSE)

## 👥 Authors

- **Fedorov Makar** - Initial work

## 🙏 Acknowledgments

- Sber AI для датасета SberQuAD
- Yandex Cloud для API embeddings и LLM
- OpenSearch community
