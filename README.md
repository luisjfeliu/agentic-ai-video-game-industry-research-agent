# UdaPlay – AI Research Agent for the Video Game Industry

UdaPlay answers natural-language questions about video games: titles, release dates, platforms, genres and publishers. It looks in a local knowledge base of games first. If the local results aren't good enough, it searches the web. Every answer is structured and cites its sources.

Built for the Udacity Agentic AI Nanodegree (Course 3: Building Agents).

## Features
- **Two-tier retrieval:** RAG over a local ChromaDB collection, with web search through Tavily as a fallback.
- **Self-evaluation:** an LLM judge checks the retrieved documents before the agent answers. It must quote the words its verdict rests on, and code checks that the quotes are really in the documents.
- **Session memory:** the agent remembers earlier questions in a conversation.
- **Long-term memory:** an optional agent variant (`udaplay_mem`) saves facts it finds on the web to a persistent collection and reuses them later, across sessions and kernel restarts, instead of searching again.
- **Cited answers:** each answer names its source (local DB or web URL) and gives a confidence level.
- **Custom tools:** an optional agent variant (`udaplay_plus`) can rate the sentiment of a game's reviews and list the games trending in recent gaming news.
- **Deterministic workflow:** an optional version of the agent (`UdaPlayWorkflow`) runs the tools as fixed nodes of a state machine, so retrieve → evaluate → (web search) → answer is guaranteed by code.
- **Visualization:** charts of the knowledge base (games per platform and decade) and of how each question was answered (retrieval distances, answer route, tokens).
- **Structured output:** each answer is also returned as validated JSON (`GameAnswer`: games, sources, confidence, whether the web or long-term memory was used) for use in other programs.

## Project structure
```
.
├── games/                          # Local dataset: one JSON file per game
├── lib/                            # Helper library (LLM, Agent, StateMachine, tools, memory, vector DB)
├── vector_store.py                 # Reusable vector store manager, shared by Part 1 and Part 2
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

The optional `UdaPlayWorkflow` runs the same tools as fixed nodes of a `lib.state_machine.StateMachine`. Code picks the next node, and the LLM only rewrites follow-ups and writes the answer:

```mermaid
flowchart LR
    S((start)) --> C[contextualize<br/>rewrite follow-up]
    C -- "follow-up, no earlier question" --> Q[clarify] --> X((end))
    C --> R[retrieve<br/>retrieve_game]
    R --> E[evaluate<br/>evaluate_retrieval]
    E -- "useful, confidence high/medium" --> G[generate_answer]
    E -- "otherwise" --> W[web_search<br/>game_web_search] --> G
    G --> X
```

- **retrieve_game:** semantic search over the `udaplay` collection. It returns name, platform, year, genre, publisher, description and distance for each match.
- **evaluate_retrieval:** an LLM judge (`gpt-4o-mini`, temperature 0) checks whether the games found contain the specific fact asked for. It first writes what is asked (`asked_for`), quotes the `evidence` word for word and says whether the evidence states the answer (`support`: stated, by comparison, or not stated). Code then derives `useful` and `confidence` from `support` and overrules a verdict whose quotes are not in the documents.
- **game_web_search:** Tavily advanced search (no Tavily-generated summary). It returns the title, URL and a snippet for each page, plus `date_warnings`: code flags phrases that call something upcoming on a date that has already passed, because the model is unreliable at comparing dates. Every agent also gets today's date and must put an "out of date" caveat in the Answer line (and in the JSON `answer`).
- **Structured output:** after each run, `to_structured()` makes one more `gpt-4o-mini` call that turns the final answer and tool results into a `GameAnswer` pydantic model. `used_web_fallback` and `used_long_term_memory` are read from the trace, and sources or game details that aren't in the tool results are dropped.
- **Custom tools (optional agent `udaplay_plus`):** `review_sentiment(game)` rates each review it finds as positive, mixed or negative and quotes it, labels it a critic or player review (store pages, wiki articles and aggregators are left out), and gives critics and players separate verdicts (the most common rating in each group), each with a confidence that code computes from the number of reviews. `trending_games(platform)` lists games from gaming news of the last month. Both use Tavily plus an LLM, and code checks the LLM's output against the pages: URLs must come from the search, quotes must appear word for word, and each game must be named on its page. Questions about reception or trends use these tools; every other question takes the usual path.
- **Vector store manager:** `vector_store.py` subclasses `lib.vector_db.VectorStoreManager` to keep collections on disk and embed through `OPENAI_BASE_URL`. Part 1 builds the `udaplay` collection through it, Part 2 reopens it, and the long-term memory stores its facts through it. `lib/` itself is unchanged.
- **Session memory:** `invoke(query, session_id)` carries earlier messages forward, so follow-ups like "Who published it?" work.
- **Long-term memory (optional agent `udaplay_mem`):** two more tools, `search_memory` and `store_memory`, backed by the persistent `udaplay_memory` collection. The order becomes local DB → evaluate → memory → evaluate → web, and each new web fact is stored with its source URL and date.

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
Trimmed traces from the demo session in Part 2. Answers can vary a little between runs.

**Answered from the local database** (no web search):
```
QUESTION: When was Pokémon Gold and Silver released?
State machine: message_prep -> llm_processor -> tool_executor -> llm_processor -> tool_executor -> llm_processor -> end

Agent steps:
  [1] retrieve_game(query='Pokémon Gold and Silver release date')
        5 games found:
          Pokémon Gold and Silver (Game Boy Color, 1999) - distance 0.1342
          Pokémon Ruby and Sapphire (Game Boy Advance, 2002) - distance 0.1637
          ...
  [2] evaluate_retrieval(question='When was Pokémon Gold and Silver released?', retrieved_docs=<5 docs>)
        useful=True  confidence=high  support=stated
        asked for: release year of Pokémon Gold and Silver
        evidence: "YearOfRelease: 1999"
        reason: The document clearly states the release year of Pokémon Gold and Silver as 1999, which
        directly answers the question.

Web fallback: not needed (answered from the local DB)
FINAL ANSWER:
**Answer:** Pokémon Gold and Silver were released in 1999.
**Details:**
- They were released for the Game Boy Color.
- These games are part of the second generation of Pokémon games.
**Sources:**
- Local DB: Pokémon Gold and Silver (Game Boy Color, 1999)
**Confidence:** high - The information directly answers the question with a specific release date.
Tokens: 4385  |  Time: 11.4s
```

**Web fallback** (the game isn't in the local database):
```
QUESTION: Was Mortal Kombat X released for PlayStation 5?
State machine: message_prep -> llm_processor -> tool_executor -> llm_processor -> tool_executor -> llm_processor -> tool_executor -> llm_processor -> end

Agent steps:
  [1] retrieve_game(query='Mortal Kombat X release for PlayStation 5')
        5 games found:
          Marvel's Spider-Man 2 (PlayStation 5, 2023) - distance 0.1917
          Marvel's Spider-Man (PlayStation 4, 2018) - distance 0.2068
          ...
  [2] evaluate_retrieval(question='Was Mortal Kombat X released for PlayStation 5?', retrieved_docs=<5 docs>)
        useful=False  confidence=low  support=not_stated
        asked for: Mortal Kombat X release for PlayStation 5
        reason: The retrieved documents do not mention Mortal Kombat X or its availability on
        PlayStation 5. ...
  [3] game_web_search(question='Was Mortal Kombat X released for PlayStation 5?')
        5 web sources:
          https://en.wikipedia.org/wiki/List_of_Mortal_Kombat_media
          https://www.youtube.com/watch?v=tqsw711ZuAk
          https://www.playstation.com/en-us/games/mortal-kombat-x_msm_moved
          https://ign.com/games/mortal-kombat-x
          https://playxdigital.com/mortal-kombat-x-ps5

Web fallback: USED
FINAL ANSWER:
**Answer:** Mortal Kombat X was not originally released for PlayStation 5, but it is playable on the platform.
**Details:**
- Mortal Kombat X was originally released on April 14, 2015, for PlayStation 4, Xbox One, and Windows.
- While it can be played on PS5, some features available on PS4 may be absent.
**Sources:**
- Web: Mortal Kombat X - PlayStation - https://www.playstation.com/en-us/games/mortal-kombat-x_msm_moved
- Web: List of Mortal Kombat media - https://en.wikipedia.org/wiki/List_of_Mortal_Kombat_media
**Confidence:** medium - The game is playable on PS5, but it was not specifically released for that platform.

Citation check:
  OK  https://www.playstation.com/en-us/games/mortal-kombat-x_msm_moved
  OK  https://en.wikipedia.org/wiki/List_of_Mortal_Kombat_media
Tokens: 20366  |  Time: 14.4s
```

The same answer as JSON, printed after each report:
```json
{
  "question": "Was Mortal Kombat X released for PlayStation 5?",
  "answer": "Mortal Kombat X is playable on PlayStation 5, but it was not originally released for that platform.",
  "games": [
    {
      "name": "Mortal Kombat X",
      "platform": "PlayStation 4, Xbox One, Microsoft Windows",
      "year": 2015,
      "publisher": "Warner Bros. Interactive Entertainment"
    }
  ],
  "sources": [
    {"type": "web", "ref": "https://www.playstation.com/en-us/games/mortal-kombat-x_msm_moved"}
  ],
  "confidence": "medium",
  "used_web_fallback": true,
  "used_long_term_memory": false
}
```

The demo session also asks three questions about games that *are* in the local database but whose descriptions don't hold the exact fact: the final boss of The Legend of Zelda, the Robot Masters of Mega Man 2, and how Ultima IV relates to Ultima III. The judge rejects the local results for Mega Man 2 and Ultima, so those are answered from the web.

**Known limitation (LLM judge):** for Zelda, the judge quotes "…rescue Princess Zelda from Ganon" and treats it as naming the final boss, so the agent answers "Ganon" from the local database without a web search. The deterministic workflow uses the same judge and makes the same call. That is an inference, not something the record states. Prompt rules, explicit `asked_for`/`support` steps, stronger judge models (`gpt-4.1`, `gpt-4o`) and a separate quote-only verifier all made the same call, so it is kept as a known limitation. The report shows the quote the verdict rests on, so the inference is visible. The judge is similarly generous with "the first 3D Mario game", which the database supports only by comparison.

**Known limitations (answer wording):** two more cases where the final answer goes beyond its evidence. Both are kept visible rather than tuned away:
- *Stale "current" claims:* web pages can describe plans as current after the page itself has aged. Code flags past dates presented as upcoming (`date_warnings`), so the Rockstar answer says GTA VI's November 19, 2026 date has passed. An undated present-tense claim can't be flagged that way, so the same answer still calls the Max Payne remakes "currently in production", as the page did when it was written.
- *Review verdicts:* `review_sentiment` counts reviews and sets its confidence in code (one critic review found for Super Mario 64, confidence low). The answer model can still write a broader verdict ("critics generally had a positive view") and a higher confidence (medium). The trace shows the tool's counts and confidence next to the answer.

In the same session, the follow-up "Who published it and on which platform?" asked after the Mario question is searched as `who published Super Mario 64 and on which platform` and answered "Nintendo, Nintendo 64". Asked in a new session, it gets "Which game are you referring to?"
