# 🍽️ Zomato Restaurant Chatbot — Advanced RAG System

An AI-powered restaurant discovery chatbot for Kanpur, Uttar Pradesh, built using **Retrieval-Augmented Generation (RAG)**. The system combines semantic search, BM25 keyword retrieval, Reciprocal Rank Fusion (RRF), and Cross-Encoder reranking to retrieve relevant restaurant information and generate context-aware responses using Groq LLMs.

The project also includes a dedicated evaluation framework with golden datasets, retrieval benchmarks, factual claim validation, and LLM-based answer quality evaluation.

---

## 🚀 Key Features

- **RAG-based Question Answering:** Answers natural-language questions using restaurant data.
- **Semantic Search:** Uses Sentence Transformers embeddings with FAISS.
- **Keyword Search:** BM25 retrieves documents based on lexical relevance.
- **Hybrid Retrieval:** Combines semantic and keyword search using Reciprocal Rank Fusion (RRF).
- **Cross-Encoder Reranking:** Reorders retrieved results based on query-document relevance.
- **Structured Query Handling:** Handles supported restaurant queries through deterministic routes.
- **Hallucination Control:** Includes unsupported-query handling and factual claim validation.
- **LLM Integration:** Uses Groq API with `openai/gpt-oss-20b`.
- **Evaluation Framework:** Golden datasets, retrieval metrics, reranking benchmarks, and DeepEval-based answer quality evaluation.
- **Evaluation Dashboard:** Generates reports and visualizations for system performance.

---

## 🏗️ System Architecture

```text
                 USER QUERY
                      |
                      v
              Query Processing
                      |
                      v
             Intent / Route Handling
                      |
          +-----------+-----------+
          |                       |
          v                       v
   Structured Queries       RAG Retrieval
          |                       |
          |              +--------+--------+
          |              |                 |
          |              v                 v
          |        Semantic Search     BM25 Search
          |           (FAISS)          (Keyword)
          |              |                 |
          |              +--------+--------+
          |                       |
          |                       v
          |                Reciprocal Rank
          |                   Fusion
          |                       |
          |                       v
          |                Cross-Encoder
          |                  Reranking
          |                       |
          +-----------+-----------+
                      |
                      v
               Context Assembly
                      |
                      v
                 Groq LLM
                      |
                      v
              Generated Response
                      |
                      v
                  USER
```

---

## 🧠 Retrieval Pipeline

### 1. Semantic Retrieval

- Embedding model: `all-MiniLM-L6-v2`
- Converts restaurant information and user queries into vector representations.
- FAISS performs similarity search.
- Uses normalized embeddings and inner-product similarity.

### 2. Keyword Retrieval

- Implements BM25 using `rank-bm25`.
- Retrieves documents based on keyword relevance.
- Helps capture exact restaurant names, cuisines, and other important terms.

### 3. Hybrid Retrieval — Reciprocal Rank Fusion

Combines semantic and keyword retrieval rankings using RRF.

The fusion score is calculated as:

\[
RRF(d)=\sum_{r \in R}\frac{1}{k+rank_r(d)}
\]

Where:

- \(d\): Retrieved document.
- \(R\): Retrieval result lists.
- \(k\): Ranking constant.
- \(rank_r(d)\): Rank of document in a retrieval list.

This combines complementary retrieval signals instead of relying on a single search method.

### 4. Cross-Encoder Reranking

- Model: `cross-encoder/ms-marco-MiniLM-L-6-v2`
- Evaluates query-document pairs.
- Reorders retrieved candidates according to relevance.
- Improves the quality of context passed to the generation stage.

### 5. Response Generation

The selected context is passed to the Groq-hosted LLM to generate a natural-language response grounded in retrieved restaurant information.

---

## 📊 Evaluation Framework

A dedicated evaluation pipeline measures retrieval quality, routing correctness, factual accuracy, and generated answer quality.

### Evaluation Components

| Component | Purpose |
|---|---|
| Golden Dataset | Tests expected chatbot behavior |
| Route Validation | Checks query routing correctness |
| Retrieval Evaluation | Measures retrieval performance |
| Reranking Evaluation | Compares retrieval before and after reranking |
| Factual Claim Evaluation | Checks factual claims against available data |
| DeepEval | Evaluates generated answer quality |
| Evaluation Dashboard | Visualizes benchmark results |

### Golden Dataset Results

Latest recorded evaluation:

| Metric | Result |
|---|---:|
| Total Golden Cases | 30 |
| Deterministic Passed | 30/30 |
| Deterministic Accuracy | 100% |
| Route Accuracy | 100% |
| Abstention Accuracy | 100% |
| Factual Claim Accuracy | 100% |
| LLM Evaluation Cases | 1 |
| Average LLM Latency | 1643.39 ms |

### DeepEval Results

For the evaluated LLM response:

| Metric | Score | Result |
|---|---:|---|
| Faithfulness | 1.000 | PASS |
| Answer Relevancy | 1.000 | PASS |
| Hallucination | 1.000 | PASS |
| Contextual Relevancy | Not Run | Disabled |

**Note:** These are results from the current evaluation run, not a guarantee of production performance. The golden dataset contains 30 cases, and only one case was evaluated through the LLM route. Contextual relevancy was disabled due to structured JSON compatibility issues with the judge model.

---

## 🛠️ Technology Stack

| Category | Technology |
|---|---|
| Language | Python |
| Frontend | Streamlit |
| LLM Provider | Groq |
| LLM | `openai/gpt-oss-20b` |
| Embeddings | Sentence Transformers |
| Embedding Model | `all-MiniLM-L6-v2` |
| Vector Database | FAISS |
| Keyword Retrieval | BM25 |
| Hybrid Retrieval | Reciprocal Rank Fusion |
| Reranking | Cross-Encoder |
| Evaluation | DeepEval |
| Data Processing | Pandas, NumPy |
| Visualization | Matplotlib |
| Environment Management | Python Virtual Environment |
| Version Control | Git and GitHub |

---

## 📁 Project Structure

```text
zomato-rag-chatbot/
│
├── app.py
├── main.py
├── requirements.txt
├── pytest.ini
├── .gitignore
│
├── backend/
│   ├── __init__.py
│   └── main.py
│
├── data/
│   └── restaurant_data.csv
│
├── scraper/
│   └── test_zomato_scrapper.py
│
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── data_loader.py
│   ├── rag_pipeline.py
│   └── vector_db.py
│
├── evals/
│   ├── datasets/
│   │   ├── rag_golden_dataset.json
│   │   ├── rag_golden_dataset_expanded.json
│   │   └── retrieval_dataset.json
│   │
│   ├── legacy/
│   ├── factual_claim_eval.py
│   ├── generate_dashboard.py
│   ├── groq_judge.py
│   ├── reranking_eval.py
│   ├── retrieval_eval.py
│   ├── route_validation.py
│   └── run_golden_evaluation.py
│
├── reports/
│   ├── graphs/
│   ├── evaluation_dashboard.md
│   ├── golden_evaluation.json
│   ├── retrieval_evaluation.json
│   ├── reranking_evaluation.json
│   └── route_validation.json
│
└── scripts/
    └── generate_synthetic_data.py
```

---

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/arun2544/Generative-AI-Solution-for-Zomato-Restaurant-Chatbot.git

cd Generative-AI-Solution-for-Zomato-Restaurant-Chatbot
```

### 2. Create a Virtual Environment

**Windows:**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**Linux / macOS:**

```bash
python -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=openai/gpt-oss-20b
```

Obtain your API key from [Groq Console](https://console.groq.com/).

**Important:** Never commit your `.env` file or expose your API key.

### 5. Run the Application

```bash
python -m streamlit run app.py
```

Open the local Streamlit URL displayed in your terminal.

---

## 🧪 Running Evaluations

### Run Golden Dataset Evaluation

```bash
python -m evals.run_golden_evaluation
```

This executes the golden evaluation pipeline and generates a JSON report.

### Run Retrieval Evaluation

```bash
python -m evals.retrieval_eval
```

### Run Reranking Evaluation

```bash
python -m evals.reranking_eval
```

### Generate Evaluation Dashboard

```bash
python -m evals.generate_dashboard
```

Generated evaluation reports and visualizations are stored in the `reports/` directory.

---

## 📍 Dataset

The project currently uses a structured restaurant dataset containing 10 Kanpur restaurants.

The dataset includes:

- Restaurant names
- Ratings
- Price information
- Cuisine categories
- Restaurant locations
- Restaurant links
- Image URLs

The dataset is stored in:

```text
data/restaurant_data.csv
```

The chatbot's answers are limited to the information available in this dataset. Restaurant details may change over time.

---

## 🔍 Example Queries

Try asking:

- Recommend the best-rated restaurants in Kanpur.
- Find North Indian restaurants.
- Which restaurants are available in Mall Road?
- Compare restaurants based on ratings.
- Find restaurants within a particular price range.
- Show restaurants offering multiple cuisines.
- Tell me about Molecule Air Bar and Kitchen.

---

## 🔮 Future Improvements

- Expand the restaurant dataset across multiple cities.
- Add a larger and more diverse golden evaluation dataset.
- Enable contextual relevancy evaluation.
- Improve query rewriting and retrieval optimization.
- Add conversation memory for multi-turn queries.
- Introduce automated regression testing.
- Deploy the application using Docker and a cloud platform.
- Add monitoring and LLM observability.

---

## 👨‍💻 Author

**Arun Kumar**

B.Tech, Aerospace Engineering — IIT Kanpur

Interested in Artificial Intelligence, Machine Learning, Generative AI, and Agentic AI.

- GitHub: [@arun2544](https://github.com/arun2544)
- Project Repository: [Zomato Restaurant Chatbot](https://github.com/arun2544/Generative-AI-Solution-for-Zomato-Restaurant-Chatbot)

---

⭐ If you find this project interesting, consider giving the repository a star!
