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
The agent (`lib.agents.Agent`) runs as a state machine. The LLM step decides which tool to call next, and the tool step runs it and feeds the result back to the LLM. The loop ends when the LLM answers without calling a tool:

```mermaid
flowchart LR
    S((start)) --> P[message_prep<br/>add system + user message]
    P --> L[llm_processor<br/>gpt-4o-mini]
    L -- tool calls --> T[tool_executor]
    T --> L
    L -- final answer --> X((end))
    M[(ShortTermMemory<br/>messages per session_id)] -.-> P
    X -.-> M
```

The system instructions set the order in which the LLM calls the tools:

```mermaid
flowchart LR
    Q[User question] --> R[retrieve_game<br/>ChromaDB, top 5]
    R --> E[evaluate_retrieval<br/>LLM judge]
    E -- "useful, confidence high/medium" --> A[Answer + sources + confidence]
    E -- "not useful or confidence low" --> W[game_web_search<br/>Tavily]
    W --> A
```

- **retrieve_game:** semantic search over the `udaplay` collection. It returns name, platform, year, genre, publisher, description and distance for each match.
- **evaluate_retrieval:** an LLM judge (`gpt-4o-mini`, temperature 0) checks whether the games found contain the specific fact asked for. It returns `useful`, a `description` and a `confidence`.
- **game_web_search:** Tavily advanced search. It returns a summarized answer plus the title, URL and a snippet for each source.
- **Session memory:** `invoke(query, session_id)` carries earlier messages forward, so follow-ups like "Who published it?" work.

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
