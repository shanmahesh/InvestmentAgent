# 💰 Investment Research Agent

An AI-powered investment research assistant that provides comprehensive financial analysis using SEC filings, real-time stock data, and advanced natural language processing.

## 🚀 Features

### 📊 **Core Capabilities**
- **SEC Filings Analysis**: Extract insights from 10-K, 10-Q, and 8-K documents
- **Real-time Stock Quotes**: Get current market data for any stock ticker
- **Financial Research**: Company analysis, competitive positioning, investment thesis development
- **RAG-based Q&A**: Query financial documents using advanced retrieval-augmented generation
- **Multi-source Intelligence**: Combines structured financial data with unstructured document analysis

### 🤖 **AI Agent Architecture**
- **LangGraph-powered**: Multi-agent orchestration with specialized research agents
- **RAGAS Evaluation**: Industry-standard evaluation framework for RAG systems
- **Hybrid Search**: Dense + sparse retrieval with precision reranking
- **Investment-focused**: Custom metrics for financial accuracy and citation quality

### 📈 **Available Data Sources**
- **Companies**: Tesla (TSLA)
- **Document Types**: SEC 10-K annual report
- **Market Data**: Real-time stock quotes, financial metrics, volume data


## 🛠️ Installation

### Prerequisites
- Python 3.9 or higher
- Vector database (Qdrant)
- API keys for language models and financial data

### 1. Clone the Repository
```bash
git clone https://github.com/shanmahesh/InvestmentAgent.git
cd InvestmentAgent
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Set Up Vector Database

#### Option A: Local Qdrant (Recommended for Development)
```bash
# Using Docker
docker run -p 6333:6333 qdrant/qdrant
```

#### Option B: Qdrant Cloud
1. Sign up at [Qdrant Cloud](https://cloud.qdrant.io/)
2. Create a cluster and get your API key and URL

### 4. Configure Environment Variables

Copy the example environment file and configure your API keys:

```bash
cp .env.example .env
```

Edit `.env` with your configuration:

```bash
# LLM API Keys (choose one)
# Option 1: OpenAI (Recommended)
OPENAI_API_KEY=sk-your-openai-api-key-here

# Option 2: Anthropic Claude (Not needed)
# ANTHROPIC_API_KEY=sk-ant-your-anthropic-key-here

# Vector Database Configuration
# For local development
QDRANT_URL=http://localhost:6333

# For Qdrant Cloud
# QDRANT_URL=https://your-cluster-url.qdrant.io
# QDRANT_API_KEY=your-qdrant-api-key

# Optional: Financial Data API
# For enhanced stock quotes (get free key at financialmodelingprep.com)
FMP_API_KEY=your-fmp-api-key

# Optional: Web Search (for latest news)
TAVILY_API_KEY=your-tavily-api-key

# Agent Configuration
MAX_ITERATIONS=10
```

### 5. Initialize the Knowledge Base

Run the data processing notebook to embed financial documents:

```bash
# Start Jupyter
jupyter notebook

# Open and run: data/extract_and_embed.ipynb
# This will process SEC filings and create the vector database
```

## 🚀 Quick Start

### Running the Streamlit App

```bash
streamlit run app.py
```

The app will be available at `http://localhost:8501`

### Sample Queries

Try these example questions:

- **Financial Analysis**: "What was Tesla's total revenue for fiscal year 2024?"
- **Stock Data**: "Get me the current stock quote for AAPL"
- **Comprehensive Research**: "Analyze Tesla's business model and competitive advantages"
- **Multi-source Query**: "What was Tesla's revenue growth and what's the current stock price?"
- **Risk Analysis**: "What are the main risk factors for Tesla's business?"

## 📁 Project Structure

```
InvestmentAgent/
├── app.py                          # Streamlit web interface
├── requirements.txt                 # Python dependencies
├── .env.example                    # Environment variables template
├── 
├── src/investment_agent/
│   ├── agents/                     # AI agent implementations
│   │   ├── orchestrator.py         # Main coordination agent
│   │   ├── synthesizer.py          # Response synthesis agent
│   │   └── researcher.py           # Research specialist agent
│   ├── tools/                      # Agent tools and capabilities
│   │   ├── rag_tool.py             # Document retrieval tool
│   │   ├── stock_quote_api_tool.py # Stock market data tool
│   │   └── web_search_tool.py      # News and web search tool
│   ├── graph.py                    # LangGraph agent workflow
│   └── state.py                    # Shared state management
│
├── data/
│   ├── extract_and_embed.ipynb     # Data processing & RAG setup
│   ├── eval.json                   # Evaluation dataset
│   ├── edgar/                      # SEC filing documents
│   │   ├── TSLA/10-K/              # Tesla annual reports
│   │   └── AAPL/10-K/              # Apple annual reports
│   └── indexes/                    # TF-IDF vocabularies for search
│
└── specs/                          # Project specifications
    └── 001-rag-investment-chatbot/ # Requirements and design docs
```

## 🔧 Configuration

### Required Environment Variables

| Variable | Description | Required | Example |
|----------|-------------|----------|---------|
| `OPENAI_API_KEY` | OpenAI API key for GPT models | Yes* | `sk-proj-...` |
| `ANTHROPIC_API_KEY` | Anthropic API key for Claude | Yes* | `sk-ant-...` |
| `QDRANT_URL` | Qdrant vector database URL | Yes | `http://localhost:6333` |
| `QDRANT_API_KEY` | Qdrant API key (cloud only) | No | `your-api-key` |

*Choose either OpenAI or Anthropic

### Optional Environment Variables

| Variable | Description | Default | Example |
|----------|-------------|---------|---------|
| `FMP_API_KEY` | Financial Modeling Prep API key | None | `your-fmp-key` |
| `TAVILY_API_KEY` | Tavily web search API key | None | `tvly-...` |
| `MAX_ITERATIONS` | Max agent iterations | 10 | `15` |

## 📊 RAGAS Evaluation Framework

The system includes a comprehensive evaluation framework using RAGAS (Retrieval-Augmented Generation Assessment) standards:

### Core Metrics
- **Context Relevancy**: How relevant are retrieved contexts
- **Answer Relevancy**: How well answers address questions
- **Faithfulness**: Are answers grounded in source documents
- **Context Recall**: Do contexts cover ground truth information
- **Context Precision**: Quality of context ranking


### Running Evaluations

```python
# In the data/extract_and_embed.ipynb notebook
ragas_evaluator, results = run_full_ragas_evaluation(max_questions=10)
```

## 🔍 How It Works

### 1. **Document Processing**
- SEC filings are parsed with hierarchical structure preservation
- Financial tables are extracted and structured
- Content is embedded using dual embeddings (retrieval + reranking)
- Sparse TF-IDF vectors enable hybrid search

### 2. **Query Processing**
- User queries are processed by the orchestrator agent
- Relevant tools are selected based on query intent
- Multiple data sources are queried in parallel when needed

### 3. **RAG Pipeline**
- Hybrid search combines dense + sparse retrieval
- Context reranking ensures highest quality results
- Financial documents are queried with investment-specific prompts

### 4. **Response Generation**
- Synthesizer agent combines multi-source information
- Sources are properly cited and verified
- Investment-focused analysis and insights are provided

## 🐛 Troubleshooting

### Common Issues

1. **"Missing required environment variables"**
   - Ensure `.env` file exists and contains required API keys
   - Check that `OPENAI_API_KEY` or `ANTHROPIC_API_KEY` is set

2. **"Cannot connect to Qdrant"**
   - Verify Qdrant is running: `docker ps` (for local) or check cloud status
   - Confirm `QDRANT_URL` is correct in `.env`

3. **"No relevant documents found"**
   - Run the data processing notebook to populate the vector database
   - Verify financial documents exist in `data/edgar/`


### Performance Optimization

- **Local Qdrant**: Use Docker for faster query times
- **Embedding Models**: Text-embedding-3-small for speed vs. 3-large for accuracy


## Installation

1. Clone the repository:
```bash
git clone <repo-url>
cd InvestmentAgent
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Set up environment variables (create a `.env` file):
```env
# LLM API Keys (at least one required)
ANTHROPIC_API_KEY=your_anthropic_key
OPENAI_API_KEY=your_openai_key

# Qdrant Configuration
QDRANT_URL=http://localhost:6333
QDRANT_API_KEY=your_qdrant_key  # Optional for cloud
```

4. Set up Qdrant vector database:
```bash
# Option 1: Run locally with Docker
docker run -p 6333:6333 qdrant/qdrant

# Option 2: Use Qdrant Cloud
# Sign up at https://cloud.qdrant.io/ and use your cluster URL
```


**Launch the Streamlit chat interface:**

Or directly:
```bash
streamlit run app.py
```




## Populating the Vector Database

Before using the agent, you need to populate Qdrant with financial documents. Here's an example:

```python
from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance
from fastembed import TextEmbedding
from bs4 import BeautifulSoup

# Initialize
client = QdrantClient(url="http://localhost:6333")
embedding_model = TextEmbedding(model_name="BAAI/bge-small-en-v1.5")

# Create collection
client.create_collection(
    collection_name="financial_documents",
    vectors_config=VectorParams(
        size=384,  # bge-small-en-v1.5 dimension
        distance=Distance.COSINE
    )
)

# Example: Index a 10-K filing
with open("data/edgar/TSLA/10-K/tsla-10k.html", "r") as f:
    soup = BeautifulSoup(f.read(), "html.parser")
    text = soup.get_text()

# Chunk the document
chunks = []
chunk_size = 1000
for i in range(0, len(text), chunk_size):
    chunk = text[i:i+chunk_size]
    if chunk.strip():
        chunks.append(chunk)

# Generate embeddings and upload
for i, chunk in enumerate(chunks):
    embedding = list(embedding_model.embed([chunk]))[0].tolist()

    client.upsert(
        collection_name="financial_documents",
        points=[{
            "id": f"tsla_10k_{i}",
            "vector": embedding,
            "payload": {
                "content": chunk,
                "company": "TSLA",
                "filing_type": "10-K",
                "date": "2024-01-31",
                "chunk_id": i,
            }
        }]
    )
```


## Project Structure

```
InvestmentAgent/
├── src/
│   └── investment_agent/
│       ├── __init__.py
│       ├── main.py              # CLI entry point
│       ├── graph.py             # LangGraph workflow
│       ├── agents/
│       │   ├── orchestrator.py  # Planning agent
│       │   ├── executor.py      # Tool execution agent
│       │   └── synthesizer.py   # Answer generation
│       ├── tools/
│       │   ├── qdrant_tools.py  # Vector DB tools
│       │   └── financial_tools.py
│       └── state/
│           └── agent_state.py   # State management
├── data/
│   └── edgar/                   # Financial documents
├── requirements.txt
├── .env
└── README.md
```


