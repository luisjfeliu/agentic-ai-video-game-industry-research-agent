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
└── Udaplay_02_starter_project.ipynb  # Part 2 – the UdaPlay agent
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
<!-- TODO: fill in once the environment setup is done (S01) -->

### Prerequisites
- Python 3.11+
- An OpenAI-compatible API key and a [Tavily](https://app.tavily.com/home) API key

### Setup
_TODO_

### Run
1. Run `Udaplay_01_starter_project.ipynb` to build the `chromadb/` vector database.
2. Run `Udaplay_02_starter_project.ipynb` to start the agent and run the example queries.

## Sample output
<!-- TODO: paste a trimmed trace from the Part 2 notebook (S09) -->
_TODO_
