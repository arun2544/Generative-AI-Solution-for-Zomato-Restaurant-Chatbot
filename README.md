# 🍽️ Zomato Restaurant Chatbot – RAG System

An AI-powered restaurant chatbot for Kanpur, Uttar Pradesh. It uses Retrieval-Augmented Generation (RAG) to answer restaurant-related questions using a structured restaurant dataset.

The system combines semantic search, BM25 keyword search, hybrid retrieval, and Cross-Encoder reranking to find relevant information and generate answers using Groq LLMs.

## 🚀 Key Features

- **RAG-based Chatbot:** Answers natural-language restaurant queries.
- **Semantic Search:** Uses Sentence Transformers and FAISS.
- **Keyword Search:** Uses BM25 for keyword-based retrieval.
- **Hybrid Retrieval:** Combines search results using Reciprocal Rank Fusion (RRF).
- **Reranking:** Uses a Cross-Encoder to improve retrieval relevance.
- **Query Routing:** Handles supported queries through structured routes.
- **Factual Validation:** Checks generated claims against restaurant data.
- **Evaluation:** Includes golden datasets, retrieval benchmarks, and DeepEval metrics.

## 🏗️ System Architecture

```mermaid
flowchart TD
    A[User Query] --> B[Query Processing]
    B --> C[Intent and Route Handling]
    C --> D[Structured Query]
    C --> E[RAG Retrieval]
    E --> F[FAISS Semantic Search]
    E --> G[BM25 Keyword Search]
    F --> H[RRF Hybrid Retrieval]
    G --> H
    H --> I[Cross-Encoder Reranking]
    D --> J[Context Assembly]
    I --> J
    J --> K[Groq LLM]
    K --> L[Final Response]
```

## 🧠 Retrieval Pipeline

1. **Semantic Search:** Converts queries and restaurant information into embeddings using `all-MiniLM-L6-v2` and searches with FAISS.
2. **Keyword Search:** Uses BM25 to find relevant restaurant information based on keywords.
3. **Hybrid Search:** Combines both rankings using Reciprocal Rank Fusion.
4. **Reranking:** Uses `cross-encoder/ms-marco-MiniLM-L-6-v2` to reorder relevant documents.
5. **Response Generation:** Sends the retrieved context to the Groq LLM.

## 📊 Evaluation Results

### Golden Dataset

| Metric | Result |
|---|---:|
| Test Cases | 30 |
| Deterministic Tests Passed | 30/30 |
| Route Accuracy | 100% |
| Abstention Tests Passed | 8/8 |
| LLM Evaluation Cases | 1 |

### DeepEval Results

| Metric | Score | Result |
|---|---:|---|
| Answer Relevancy | 0.864 | PASS |
| Faithfulness | 1.000 | PASS |
| Correctness | 0.900 | PASS |

*DeepEval results are based on one LLM test case. They should not be interpreted as overall chatbot accuracy.*

### Retrieval Metrics

The retrieval benchmark compares:

- FAISS Exact
- FAISS HNSW
- BM25
- RRF Hybrid
- Cross-Encoder

Metrics: Precision@5, Recall@5, MRR@5, Hit@5, and NDCG@5.

## 🛠️ Technology Stack

| Category | Technology |
|---|---|
| Language | Python |
| Frontend | Streamlit |
| LLM Provider | Groq |
| LLM | `openai/gpt-oss-20b` |
| Embeddings | Sentence Transformers |
| Vector Search | FAISS |
| Keyword Search | BM25 |
| Hybrid Retrieval | RRF |
| Reranking | Cross-Encoder |
| Evaluation | DeepEval, Custom Evaluation Scripts |
| Data Processing | Pandas, NumPy |

## 📁 Project Structure

```text
zomato-rag-chatbot/
├── app.py
├── main.py
├── requirements.txt
├── backend/
├── data/
├── scraper/
├── src/
├── evals/
│   ├── datasets/
│   ├── deepeval/
│   ├── factual_claim_eval.py
│   ├── groq_judge.py
│   ├── retrieval_eval.py
│   └── run_golden_evaluation.py
├── reports/
│   ├── graphs/
│   ├── golden_evaluation.json
│   └── retrieval_evaluation.json
└── archive/
    └── evals_backups/
```

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/arun2544/Generative-AI-Solution-for-Zomato-Restaurant-Chatbot.git

cd Generative-AI-Solution-for-Zomato-Restaurant-Chatbot
```

### 2. Create Virtual Environment

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables

Create a `.env` file:

```env
GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=openai/gpt-oss-20b
```

Get your API key from [Groq Console](https://console.groq.com/).

### 5. Run the Application

```bash
python -m streamlit run app.py
```

## 🧪 Running Evaluations

Run the golden evaluation:

```bash
python -m evals.run_golden_evaluation
```

Run the retrieval benchmark:

```bash
python -m evals.retrieval_eval
```

Run DeepEval dataset preparation:

```bash
python -m evals.deepeval.prepare_dataset
```

Run DeepEval metrics:

```bash
python -m evals.deepeval.eval_all_metrics
```

## 📍 Dataset

The project uses a structured dataset of 10 restaurants in Kanpur, containing:

- Restaurant names and ratings
- Prices and cuisines
- Locations and restaurant links
- Image URLs

Dataset location: `data/restaurant_data.csv`

## 🔮 Future Improvements

- Expand the restaurant dataset.
- Improve retrieval accuracy.
- Add more golden evaluation cases.
- Enable contextual relevancy evaluation.
- Add conversation memory.
- Implement automated evaluation and monitoring.
- Deploy the application.

## 👨‍💻 Author

**Arun Kumar**

B.Tech, Aerospace Engineering – IIT Kanpur

Interested in AI, Machine Learning, Generative AI, and Agentic AI.

- GitHub: [@arun2544](https://github.com/arun2544)
- Project: [Zomato Restaurant Chatbot](https://github.com/arun2544/Generative-AI-Solution-for-Zomato-Restaurant-Chatbot)

⭐ If you find this project useful, consider giving it a star!
