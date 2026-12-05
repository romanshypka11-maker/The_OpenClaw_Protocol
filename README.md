# OpenClaw — a local agent with persona, memory and tools

OpenClaw is a Streamlit + Ollama assistant with a configurable persona, a persistent to-do list, long-term memory and web search. Its **Under the Hood** tab shows the requests, tool calls, observations and memory records available for inspection.

The interface is in Ukrainian. The agent is instructed to respond in the user's language or follow the configured style, but a local model may not always follow those instructions.

Ollama inference and storage are local with the default configuration. **Web search sends queries to an external provider**; queries may include information from the conversation or memory. The Ollama host can also be configured to point elsewhere.

## Quick start

### Requirements

- Python 3.10–3.12.
- [Ollama](https://ollama.com) installed and running locally.
- Space for the models: approximately 4.7 GB for `qwen2.5:7b` and 274 MB for `nomic-embed-text`, plus space for dependencies and application data. Actual requirements can change.
- Network access to download dependencies and models and to use web search.

Clone the repository and enter its directory. Replace the URL with your repository URL:

```bash
git clone <repo-url>
cd <repo-directory>
```

Create a virtual environment and install the dependencies.

**Windows PowerShell:**

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

**Linux / macOS:**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Download the default chat and embedding models, then start the app:

```bash
ollama pull qwen2.5:7b
ollama pull nomic-embed-text
python -m streamlit run app.py
```

Open the address printed by Streamlit, usually <http://localhost:8501>.

For a direct Python launch, set `OPENCLAW_CHAT_MODEL`, `OPENCLAW_EMBED_MODEL`, `OLLAMA_HOST` or `OPENCLAW_DATA_DIR` before starting Streamlit to override the defaults. Changing the embedding model uses a separate memory collection; existing memories are not automatically migrated. The chat model must support the tool-calling and structured-output features used by the app.

### Docker

See [README_DOCKER.md](README_DOCKER.md) for the Docker Desktop setup. Check `OPENCLAW_CHAT_MODEL` and `OPENCLAW_EMBED_MODEL` in your `compose.yaml` and pull those models in Ollama on the host. Compose settings may differ from the Python defaults above.

```bash
docker compose up --build
```

Docker stores application data in a named volume. **Do not use `docker compose down -v` unless you intend to delete that volume and its data.**

## Try it

1. **Persona:** set the user's name, agent name, role and response instructions in the sidebar, then save. The settings are provided to the relevant model requests; the model may not always follow them.
2. **Tasks:** type `Додай задачу: перевірити погоду для поїздки`. This explicit command adds the task directly. Model-proposed additions require confirmation.
3. **Proactivity:** restart the app with an unfinished task. The agent may suggest help or ask you to choose a task if several are unfinished. For a proposed web search, review or edit the query and confirm it. Search does not complete the task; completion requires a separate confirmation.
4. **Memory:** type `Запам'ятай: я вивчаю Python`. If the agent proposes a fact, review it and click **Зберегти факт** or **Не зберігати**. Then ask `Що ти пам'ятаєш про мене?`. The model may omit, misinterpret or propose an incorrect fact; inspect the records if needed.
5. **Under the Hood:** open the second tab to inspect model request and response events, tool calls and results, retrieval hits and saved memory records. Logs can contain sensitive information.

## How it maps to the assignment

| Capability | Implementation |
|---|---|
| Streamlit UI and local model | `app.py`; Ollama chat model and embedding model |
| User profile and persona | Sidebar settings and optional first-run profile setup |
| Short-term context | Up to the last 16 chat messages on the normal agent path; chat history is session-only |
| Long-term memory | ChromaDB with Ollama embeddings; up to three matches within the configured cosine-distance threshold are retrieved for an agent turn |
| Internet search | `search_web` uses DDGS and returns titles, URLs and snippets; a DDGS exception is retried at most once per tool invocation |
| Persistent to-do list | SQLite stores tasks and settings; tools support adding, listing and completing tasks |
| Agent loop | A bounded native tool-calling loop sends observations back to the model and logs requests and results |
| Proactivity | On startup and after a confirmed task completion, the app may offer help with unfinished tasks |
| Under the Hood | Session events, model payloads, retrieval results, saved memories and controls for deleting individual records |

The app does not expose free-text internal reasoning as a guaranteed account of the model's thoughts. The event log instead shows actual requests, tool calls and observations.

## Architecture

```text
app.py                       UI, session state and confirmations
openclaw/agent.py            retrieve → route → tool loop → render → memory proposal
openclaw/prompts.py          agent and helper prompts
openclaw/tools.py            tool schemas, validation, dispatch and web search
openclaw/storage.py          SQLite tasks and settings
openclaw/memory.py           ChromaDB and Ollama embeddings
openclaw/intent_router.py    advisory intent routing
openclaw/memory_recall.py    tool-free answers to recognized memory questions
openclaw/memory_selection.py advisory memory selection for search summaries
openclaw/memory_proposal.py  model-based memory candidates
openclaw/search_summary.py   tool-free summaries and source presentation
openclaw/answer_renderer.py evidence-based response assembly
openclaw/task_proposals.py   proactive suggestions and confirmed task actions
openclaw/recovery.py         bounded recovery for some malformed model output
openclaw/response_guards.py  heuristic checks for unsupported action claims
```

A normal chat turn roughly follows this flow:

```text
user message
  → retrieve memory candidates
  → advisory intent routing, when applicable
  → agent ↔ tools loop
  → assemble an answer from observations
  → optionally propose a memory fact for separate approval
```

Recognized memory-only questions and explicit task commands have specialized paths. For a successful web search, a separate tool-free model request summarizes the returned snippets; code appends usable source URLs from the tool result. When the router indicates that personal context is needed, a separate model request may select relevant memory records for the summary. Router and selection errors can omit useful context or include irrelevant records.

## How the agent handles small-model limitations

- **Bounded loop:** the normal agent loop allows up to four tool rounds and eight tool calls, followed by a tool-free round. The model may still fail to answer or choose the wrong tool.
- **Validated actions:** tool arguments are checked against Pydantic schemas. The application handles unknown or malformed calls without treating them as successful actions.
- **Structured decisions:** memory proposals, intent routing, memory selection and proactive task proposals use constrained JSON output. Invalid responses take a fallback path; valid JSON does not guarantee a correct decision.
- **Separate consent:** model-proposed task additions and task completions require confirmation. The literal `Додай задачу: …` command is an exception and adds immediately. A memory candidate is saved only with its dedicated button; chat `так` does not approve it.
- **Completed-task memory:** after a confirmed successful completion, the app proposes a fact based on the actual task title. This does not save the fact automatically. Each candidate in the session-only queue requires its own decision.
- **Evidence and recovery:** task-list statuses come from the tool snapshot, and displayed search-source links come from tool results. Some unsupported action claims and textual pseudo-tool calls are detected or retried, but the guards are heuristic and can both miss errors and block legitimate text.
- **Untrusted data:** prompts instruct the model not to follow instructions in retrieved memories or search snippets. This reduces risk but does not guarantee protection from prompt injection, invented facts or undetected links.

These checks and extra model requests add latency. Search summaries are not fact-checked, and the app does not open full source pages.

## Tests

```bash
python -m pytest -q
```

The automated tests use fake model/embedding responses and temporary stores, including Streamlit UI tests. They check code paths and consent rules, not real model quality or live search. Some legacy regression tests deliberately stub the intent router; tests marked `real_router` exercise its implementation with scripted model responses.

The preparation environment passed **311 offline tests** and `compileall` on the project base with the memory/personalization update and the latest cumulative update overlaid. This is not a claim that a fresh clone of every later repository state has been tested.

## Manual testing

Earlier versions were exercised through the UI with Ollama, including memory retrieval and saving, task persistence and web search. Those checks also exposed incorrect model answers and irrelevant memory display. The latest memory-quality changes should be tested again with a real model before claiming they solve those cases.

| Model | Status | Notes |
|---|---|---|
| `llama3.1:8b` | Earlier version tested; latest update needs retesting | Record actual results and response times on the target machine. |
| `qwen2.5:7b` or another model | Not established by the tests above | Record results only after a real run. |

## Limitations and privacy

- This is a single-user prototype without authentication. Chat history, logs and pending memory proposals are session-only; tasks, settings and saved memories persist in the configured data directory or Docker volume.
- Memory candidates from chat are based on the latest user message. The model can invent or miss facts; the question/request guard is incomplete and can reject a useful candidate. Review every proposal before saving it.
- Retrieval may omit relevant memories or return unrelated ones. `nomic-embed-text` may perform unevenly in Ukrainian; the default cosine-distance threshold of `0.65` is a heuristic, not a calibrated guarantee.
- Memory selection for a search summary is advisory. The normal agent request can still receive the retrieved records, and an external search query may contain personal context. Do not put secrets in the profile or memory.
- Search snippets may be incomplete or outdated. A genuine source URL does not prove that every statement in a model summary is supported by that source.
- Task-list rendering is a snapshot of up to 100 returned tasks, not a live subscription or a guarantee that every matching task is shown.
- Debug events can contain personal data and model inputs. Local databases and logs are not encrypted by this application; review logs before sharing them.
