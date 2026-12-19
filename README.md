# 🍽️ Zomato Restaurant Chatbot – Advanced RAG

An AI-powered restaurant discovery chatbot for Kanpur, Uttar Pradesh, built using Retrieval-Augmented Generation (RAG). It combines semantic search, keyword retrieval, hybrid ranking, and Cross-Encoder reranking to generate context-aware answers using Groq LLMs.

## 🚀 Features

- Semantic search using Sentence Transformers and FAISS.
- Keyword retrieval using BM25.
- Hybrid retrieval using Reciprocal Rank Fusion (RRF).
- Approximate graph-based vector search using FAISS HNSW.
- Cross-Encoder reranking for improved relevance.
- Structured query routing and factual claim validation.
- Golden dataset and DeepEval-based evaluation.

## 🏗️ System Architecture

```mermaid
flowchart TD
    A[User Query] --> B[Query Processing]
    B --> C[Intent and Route Handling]
    C --> D[Structured Query]
    C --> E[Retrieval Pipeline]

    E --> F[FAISS Semantic Search]
    E --> G[BM25 Keyword Search]

    F --> H[RRF Hybrid Ranking]
    G --> H

    H --> I[Cross-Encoder Reranking]
    D --> J[Context Assembly]
    I --> J

    J --> K[Groq LLM]
    K --> L[Final Answer]
```

## 🧠 Retrieval and Indexing

**1. Embedding Generation**
- Model: `all-MiniLM-L6-v2`
- Converts restaurant documents into numerical vectors.
- Converts user queries into vectors in the same embedding space.
- Uses normalized embeddings and inner-product similarity.

**2. FAISS Indexing**
- **FAISS Exact (Flat):** Compares the query against all indexed vectors to find exact nearest neighbors.
- **FAISS HNSW:** Uses a hierarchical graph structure to find approximate nearest neighbors efficiently.
- Both approaches are included in the retrieval benchmark.

**3. BM25 Indexing**
- Uses `rank-bm25` for keyword-based retrieval.
- Helps identify exact restaurant names, cuisines, and keywords.

**4. Hybrid Retrieval – RRF**
- Combines semantic and keyword search rankings.
- Uses Reciprocal Rank Fusion to produce a unified ranking.

**5. Cross-Encoder Reranking**
- Model: `cross-encoder/ms-marco-MiniLM-L-6-v2`
- Scores query-document pairs.
- Reorders retrieved candidates by relevance.

**6. Answer Generation**
- Retrieved restaurant context is passed to Groq.
- Model: `openai/gpt-oss-20b`
- Generates answers grounded in the available restaurant data.

## 📊 Evaluation Framework

The project includes two complementary evaluation workflows.

**Golden Dataset Evaluation**
- Tests expected chatbot behavior and deterministic responses.
- Validates query routing and unsupported-query handling.
- Checks factual claims against retrieved restaurant information.
- Includes LLM-based answer evaluation.

**Retrieval Benchmark**

Compares five approaches:

| Approach | Purpose |
|---|---|
| FAISS Exact | Exact vector search |
| FAISS HNSW | Graph-based approximate vector search |
| BM25 | Keyword retrieval |
| RRF Hybrid | Combines semantic and keyword rankings |
| Cross-Encoder | Reranks retrieved candidates |

**Retrieval Metrics**
- Precision@5
- Recall@5
- MRR@5
- Hit@5
- NDCG@5

**DeepEval Metrics**
- Answer Relevancy
- Faithfulness
- GEval Correctness

### Latest Evaluation Results

**Golden Evaluation**

| Metric | Result |
|---|---:|
| Golden Test Cases | 30 |
| Deterministic Tests Passed | 30/30 |
| Route Accuracy | 100% |
| Abstention Tests Passed | 8/8 |
| Factual Claims Checked | 2/2 |
| LLM Evaluation Cases | 1 |

**DeepEval**

| Metric | Score | Status |
|---|---:|---|
| Answer Relevancy | 0.864 | PASS |
| Faithfulness | 1.000 | PASS |
| Correctness | 0.900 | PASS |

*DeepEval results are based on one LLM test case, not the entire golden dataset.*

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Language | Python |
| Frontend | Streamlit |
| LLM | Groq, GPT-OSS-20B |
| Embeddings | Sentence Transformers |
| Vector Search | FAISS Flat, FAISS HNSW |
| Keyword Search | BM25 |
| Hybrid Retrieval | RRF |
| Reranking | Cross-Encoder |
| Evaluation | DeepEval, Custom Scripts |
| Data Processing | Pandas, NumPy |
| Version Control | Git, GitHub |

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

**1. Clone the repository**

```bash
git clone https://github.com/arun2544/Generative-AI-Solution-for-Zomato-Restaurant-Chatbot.git
cd Generative-AI-Solution-for-Zomato-Restaurant-Chatbot
```

**2. Create a virtual environment**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**3. Install dependencies**

```bash
pip install -r requirements.txt
```

**4. Configure `.env`**

```env
GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=openai/gpt-oss-20b
```

**5. Run the chatbot**

```bash
python -m streamlit run app.py
```

## 🧪 Running Evaluations

```bash
# Golden dataset evaluation
python -m evals.run_golden_evaluation

# Retrieval benchmark
python -m evals.retrieval_eval

# Prepare DeepEval dataset
python -m evals.deepeval.prepare_dataset

# Run DeepEval metrics
python -m evals.deepeval.eval_all_metrics
```

## 📍 Dataset

The project uses a structured dataset of 10 Kanpur restaurants, containing restaurant names, ratings, prices, cuisines, locations, links, and image URLs.

File: `data/restaurant_data.csv`

## 🔮 Future Improvements

- Expand the restaurant dataset.
- Increase golden evaluation coverage.
- Improve retrieval quality and latency.
- Enable contextual relevancy evaluation.
- Add conversation memory and automated regression testing.
- Deploy the application.

## 👨‍💻 Author

**Arun Kumar**  
B.Tech, Aerospace Engineering – IIT Kanpur

- GitHub: [@arun2544](https://github.com/arun2544)
- Project: [Zomato Restaurant Chatbot](https://github.com/arun2544/Generative-AI-Solution-for-Zomato-Restaurant-Chatbot)

⭐ If you find this project useful, consider giving it a star!
