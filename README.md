# OpenClaw — local agent starter

A small Streamlit + Ollama implementation scaffold for the internship assignment. This is a **starting point**, not a verified final submission: the real Ollama models and live search still need end-to-end testing on your machine.

## What it contains

- Streamlit chat, editable user profile, persona, instructions, optional first-run profile setup, and a visible task board.
- One local Ollama chat model chooses native tool calls; Python validates and executes a bounded loop. Tools: add/list/complete tasks and web search.
- Tasks and settings persist in SQLite. The active conversation and debug trace live in Streamlit session state.
- ChromaDB persists local vector memories. Before each response, relevant memories are retrieved using an Ollama embedding model. After each successful turn, the LLM separately decides whether to save an explicit durable user fact. This heuristic can make mistakes.
- Proactive suggestion at startup and after confirmed task completion, if unfinished tasks remain. Users can select a task for help or complete one on the board.
- Under the Hood shows the actual chat and memory-decision request payloads, tool calls/results, retrieval results, and vector store entries. You can delete individual memories. If long-term retrieval fails, the app warns in the affected chat response and informs the model; it does not mistake an empty successful result for an error.

## Prerequisites

- Python **3.10–3.12** recommended; Ollama installed and running locally.
- Internet to download packages/models and use search. Inference and embeddings use local Ollama; search queries go to the external DDGS search backend.
- Default chat model `qwen2.5:7b` (Ollama reports ~4.7 GB download) and embedding model `nomic-embed-text` (~274 MB). You may choose another compatible local model. Runtime memory use depends on hardware and settings.
- This has not been benchmarked with the selected model; evaluate tool calling, Ukrainian language handling, and memory retrieval on your machine. Nomic may not give good multilingual results; test Ukrainian, and consider a multilingual embedding model. A different embedding model creates a separate collection; existing memories are not migrated automatically.

## Setup (Windows PowerShell)

```powershell
cd path\to\openclaw-starter
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
ollama pull qwen2.5:7b
ollama pull nomic-embed-text
python -m streamlit run app.py
```

If Ollama is not running, start the Ollama application, or run `ollama serve` in a separate terminal if needed. If script activation is blocked, you can run `.\.venv\Scripts\python.exe -m pip install -r requirements.txt` and `.\.venv\Scripts\python.exe -m streamlit run app.py` without activating.

## Setup (Linux/macOS)

```bash
cd openclaw-starter
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
ollama pull qwen2.5:7b
ollama pull nomic-embed-text
python -m streamlit run app.py
```

Open the local URL printed by Streamlit. Ollama should be running on `http://127.0.0.1:11434` on the **same computer as Streamlit**, unless configured otherwise.

## Configuration

Environment variables (set before starting Streamlit):

- `OPENCLAW_CHAT_MODEL` — default `qwen2.5:7b`.
- `OPENCLAW_EMBED_MODEL` — default `nomic-embed-text`.
- `OLLAMA_HOST` — default `http://127.0.0.1:11434`.
- `OPENCLAW_DATA_DIR` — default project `.data/`.

Example PowerShell: `$env:OPENCLAW_CHAT_MODEL="qwen2.5:1.5b"` then run the app. The smaller model may be less reliable: test it.

## Profile and optional first-run setup

On a fresh data store, the app offers an optional setup for your name, interests and preferred response style. You can skip it; the choice is saved in SQLite. Existing settings are not overwritten or forced through setup. To open it again, use **Налаштувати профіль** in the sidebar. Persona fields remain editable in the sidebar.

The user profile and style are sent in agent chat requests to the configured Ollama instance. Vector memories are stored separately in ChromaDB; retrieved entries may be included when relevant. Both are editable or removable through their respective interfaces (saved memories can be deleted). Do not put passwords or secrets in the profile. The app is designed for local Ollama; web-search queries go to an external provider.

## Try it

1. In the sidebar save user name, agent persona and instructions.
2. Ask `Додай задачу: перевірити погоду для поїздки`.
3. Ask `Покажи мої задачі`, then `Познач задачу про погоду виконаною`.
4. State `Запам'ятай: я вивчаю Python` and inspect the memory section. An LLM decides whether to save it; this may fail or misclassify.
5. Ask a related question, inspect retrieval events, then restart Streamlit and verify the tasks and vector memories remain.
6. Ask for up-to-date news. Search depends on a third-party service: if blocked or offline, the app should report an error rather than invent a result.
7. Open **Under the Hood**: inspect exact Ollama request messages, tool events, and saved memories.

## Tests

```bash
python -m pytest -q
```

The tests use mocked LLM/embedding responses and temporary SQLite/Chroma stores. They verify persistence, tool validation, a tool loop and errors; they do **not** prove real local model quality or live web search. Test those separately.

## Layout

```
app.py                 # Streamlit UI
openclaw/agent.py      # Ollama requests, bounded decision loop, memory decision
openclaw/tools.py      # Tool schemas, validation, dispatch, search
openclaw/memory.py     # Chroma + local Ollama embeddings
openclaw/storage.py    # SQLite tasks and settings
openclaw/config.py     # configuration and limits
tests/                 # offline tests with fakes
```

## Known limitations / next steps

- Single-user local prototype; no authentication or multi-user isolation. Do not expose it publicly as a production app. Chat history/trace are session-only; tasks, settings and memories persist in `.data/`.
- Model-based memory extraction uses only the latest user message, so it can miss context, save incorrect facts or miss important ones. Exact duplicates are filtered, but semantic duplicates and conflicting/outdated memories are not reconciled. Cosine-distance threshold is a starting heuristic, not calibrated.
- Search returns provider titles/URLs/snippets, not verified page content. Check DDGS backend availability and terms. Search results are untrusted input; prompt-injection protections here are only instructions, not a security guarantee.
- System prompts include editable persona and profile. Do not enter secrets. Debug traces and local database can contain private information; files are not encrypted. Search queries are sent to a third-party provider.
- A tool may succeed even if a later model response fails or times out; check the task board before retrying, to avoid duplicates. There is no automatic rollback or idempotency.
- Task board and list tools are limited to 100 items. The board supports completing tasks; there is no scheduling, task editing, automatic research or multi-user support.
- Dependencies are bounded rather than locked; generate and test a lockfile for your chosen Python/OS before submission. Review model and library licenses.
- Remember to keep `.data/`, `.env`, model files and real user information out of Git.
