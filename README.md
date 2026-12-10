# UdaPlay – AI Research Agent for the Video Game Industry

UdaPlay answers natural-language questions about video games: titles, release dates, platforms, genres and publishers. It looks in a local knowledge base of games first. If the local results aren't good enough, it searches the web. Every answer is structured and cites its sources.

Built for the Udacity Agentic AI Nanodegree (Course 3: Building Agents).

## Features
- **Two-tier retrieval:** RAG over a local ChromaDB collection, with web search through Tavily as a fallback.
- **Self-evaluation:** an LLM judge checks the retrieved documents before the agent answers.
- **Session memory:** the agent remembers earlier questions in a conversation.
- **Cited answers:** each answer names its source (local DB or web URL) and gives a confidence level.

## Project structure
```
.
├── games/                          # Local dataset: one JSON file per game
├── lib/                            # Helper library (LLM, Agent, StateMachine, tools, memory, vector DB)
├── Udaplay_01_starter_project.ipynb  # Part 1 – build the vector database (RAG)
├── Udaplay_02_starter_project.ipynb  # Part 2 – the UdaPlay agent
├── requirements.txt                # Python dependencies
└── .env.example                    # Names of the required environment variables
```

## Architecture
<!-- TODO: finalize once the agent is built (S07 / S16) -->
```mermaid
flowchart LR
    Q[User question] --> R[retrieve_game<br/>ChromaDB]
    R --> E[evaluate_retrieval<br/>LLM judge]
    E -- useful --> A[Answer + citations]
    E -- not useful --> W[game_web_search<br/>Tavily]
    W --> A
```

## Getting started

### Prerequisites
- Python 3.11+ (developed on 3.13, the version used in the Udacity workspace)
- An OpenAI-compatible API key and base URL (the Udacity workspace uses a Vocareum key that starts with `voc-`)
- A [Tavily](https://app.tavily.com/home) API key (the free tier includes 1,000 requests)

### Setup
```bash
# 1. Create and activate a virtual environment
python3.13 -m venv .venv
source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. (Optional) Register a Jupyter kernel for the venv
python -m ipykernel install --user --name udaplay --display-name "Python 3.13 (udaplay)"

# 4. Configure API keys
cp .env.example .env   # then edit .env and fill in the values
```

`.env` must define:

| Variable | Purpose |
|---|---|
| `OPENAI_API_KEY` | Chat completions and embeddings |
| `OPENAI_BASE_URL` | OpenAI-compatible endpoint (e.g. `https://openai.vocareum.com/v1`) |
| `TAVILY_API_KEY` | Web search fallback |

`.env` is git-ignored. Never commit real keys. The first code cells in each notebook load `.env` and stop with an error if a variable is missing.

### Run
Run both notebooks from the repo root, in this order:
1. `Udaplay_01_starter_project.ipynb` builds the persistent vector database in `chromadb/` (collection `udaplay`).
2. `Udaplay_02_starter_project.ipynb` loads that collection, builds the agent and runs the example queries.

If Part 2 finds no results or reports that the `udaplay` collection doesn't exist, re-run Part 1.

## Sample output
<!-- TODO: paste a trimmed trace from the Part 2 notebook (S09) -->
_TODO_
