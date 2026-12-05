# OpenClaw — local agent starter

A small Streamlit + Ollama implementation scaffold for the internship assignment. This is a **starting point**, not a verified final submission: the real Ollama models and live search still need end-to-end testing on your machine.

## What it contains

- Streamlit chat, editable user profile, persona, instructions, optional first-run profile setup, and a visible task board.
- One local Ollama chat model chooses native tool calls; Python validates and executes a bounded loop. Tools: add/list/complete tasks and web search.
- Tasks and settings persist in SQLite. The active conversation and debug trace live in Streamlit session state.
- ChromaDB persists local vector memories. Before each response, relevant memories are retrieved using an Ollama embedding model. After a normal chat turn, the LLM may propose an explicitly stated durable personal fact or an explicitly requested memory; a confirmed task completion produces a separate deterministic candidate. Each is saved only after the user reviews it and clicks the dedicated memory confirmation button. Model suggestions can be inaccurate or sensitive, and the model can still incorrectly claim a fact was saved; check the memory controls and events.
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
3. Ask `Покажи мої задачі`, then `Познач задачу про погоду виконаною`. Check the proposed ID and title; the task is marked done only after separate confirmation. Model-proposed additions also require confirmation; the literal `Додай задачу: ...` command adds immediately.
4. State `Запам'ятай: я вивчаю Python`. If a memory proposal appears, compare it to your message and click **Зберегти факт** or **Не зберігати**. The model can fail to propose a fact or invent one; no proposed fact is persisted without the dedicated save button. Inspect memory events and storage under Under the Hood.
5. Ask a related question, inspect retrieval events, then restart Streamlit and verify the tasks and vector memories remain.
6. Ask for up-to-date news. Search depends on a third-party service: if blocked or offline, the app reports an error. When snippets are available, compare the model summary against the actual sources and the search result in Under the Hood.
7. Open **Under the Hood**: inspect exact Ollama request messages, tool events, and saved memories.

## Memory approval and scrollable interface

Model-proposed facts are displayed alongside the originating user message. A dedicated **Зберегти факт** button saves the exact displayed fact, while **Не зберігати** rejects it. Chat `так` does not approve memory; it may approve a separately displayed pending task or proactive search. One memory proposal can remain pending during later chat. New candidates are queued, not silently substituted, up to 20 waiting entries in session state; an overflow is reported and the additional candidate is skipped. Each candidate requires its own separate decision. Confirming a task completion creates a candidate from the actual completed task title without saving it automatically. Clearing the current chat cancels the pending proposal and queue but does not delete previously stored memories. The queue does not persist across a new session. The pending proposal and event logs live in session state; decisions and proposed facts may therefore still appear in the session debug log even when rejected. `memory_write` is emitted only when an approved save is attempted; duplicate suppression and save errors are reported separately. Delete existing incorrect memories individually under Under the Hood.

The chat history and task list use separate fixed-height scroll regions. Task controls and the chat composer sit outside the respective scrolling lists. On narrow screens Streamlit may stack columns and the overall page can still require scrolling. The board remains limited to the most recent 100 tasks returned by `list_tasks`; scrolling does not add pagination or load older records.

## Explicit memory recall

A small, full-message allowlist recognizes certain standalone questions about the user's stored memories or preferences. In addition, a tool-free structured model router may identify other standalone personal-memory questions. In these cases, retrieval runs as usual and the agent requests an answer from the local model with `tools: []`, the question, the retrieved record text, and agent persona/style. It does not pass chat history or the user's profile fields to that separate model request. Retrieved records are not appended to the chat; they are visible in the memory retrieval event under Under the Hood and may be irrelevant or inaccurate. Stored text is treated as data, not instructions; a model's response is not proof that its interpretation is correct.

An empty retrieval reports no matches **for that request**, not that the database is empty. Retrieval errors are distinguished from empty results. If the model fails, returns tool calls or certain suspicious answers, the app reports the failure and directs the user to the diagnostic records. For some negative answers with records present, it makes at most one tool-free retry from the original data; this can help but does not establish that a record answers the question. If retry fails, the first valid negative answer is kept and may still be wrong. The narrow guard can miss paraphrases or block legitimate text; neither guard nor prompt guarantees factual correctness or immunity to prompt injection. The current vector retrieval returns up to three matches below its configured distance threshold, which may omit relevant memories or return irrelevant ones. This route does not write or propose new memories. See `memory_retrieval`, `ollama_request`/`ollama_response` with `purpose: memory_recall`, and `memory_recall` in the session event log; the log contains potentially sensitive memory text.

The recognizer remains conservative and cannot recognize every wording. In other ordinary turns, the structured model router receives the current request plus up to four recent chat messages (each bounded to 500 characters); it may recommend `memory_only`, `normal`, or `uncertain`. The router cannot execute tools. Only an internally consistent `memory_only` result can switch to the tool-free memory path. Obvious task/search wording overrides it, but this limited guard can miss paraphrases. Invalid responses, exceptions, uncertainty, or messages over 2,000 characters fall back to the normal loop. Existing explicit task commands, recognized recall messages, and turns with tools disabled use their prior paths. The router adds a model call and latency; it can misclassify a request and accidentally suppress a needed tool. It is not a guarantee that a user action will be recognized. `ollama_request` / `ollama_response` with `purpose: intent_routing`, `intent_router_decision`, and `intent_router_fallback` provide diagnostics.

Mixed requests must not be marked memory-only, but small local models may still make mistakes. The normal agent still chooses whether to call tools, so an explicit search may fail to execute; a conservative detector reports this for some explicit online-search phrases but cannot recognize every wording. Confirmation requirements remain unchanged.

## Task list results in chat

When the model actually calls `list_tasks` for a task request, the app renders the most recent tool observation directly, grouped by its real `done` status and ID. It does not show the model's potentially incorrect task-status prose for that turn. If the model router said tasks were not needed, no obvious task/search signal is present, and there is no other tool outcome or pending action, an incidental list can be hidden in favor of guarded non-task prose. This is heuristic and can misclassify, suppress useful text or miss an unsupported claim. When a recognized mixed task/memory request yields a list, a separate tool-free memory answer may be appended; guards attempt to reject task claims in it, but cannot detect every paraphrase. The task snapshot remains authoritative. A failed or malformed list result is reported instead of inventing items; a later failure is not replaced with a stale earlier snapshot. This is a snapshot at read time, not a live subscription. It displays the list returned by the tool (up to 100 tasks), not necessarily all database entries; counts refer to that snapshot. It is not filtered by status or title even when the user requests a filter. Mixed requests may need to be asked separately because model prose is suppressed; results of other executed tools and pending action confirmations are still displayed. If the model does not call `list_tasks`, no authoritative snapshot is produced and its selection remains model-dependent. `task_list_rendered` is visible in the session event log.

## Textual pseudo-tool recovery

Some local models print a JSON-like tool object as assistant text instead of returning a native tool call. For common non-search objects with a `name` and `arguments` or `parameters`, the app detects the text shape and makes at most one tool-free retry to answer the original message. It never executes the printed object. An explicit request for JSON is treated as text, and detection is heuristic: some malformed calls can be missed and some legitimate replies can be mistaken for a pseudo-call. The existing bounded native search retry remains separate. If recovery fails, the app reports that it could not form an answer. The retry adds latency and model output quality remains unguaranteed.

## DDGS search retry

For each `search_web` tool invocation, a `DDGSException` (including DDGS timeout subclasses) triggers at most one additional attempt with the same validated query, using the existing DDGS backend and timeout configuration. If both attempts fail, the tool reports an error; a successful empty list is not retried. Non-DDGS exceptions and invalid arguments are not retried. `tool_call.result.attempts` records the attempt number, outcome and error type or result count; the raw DDGS exception message is not logged by this feature. The containing event also includes the search query and results, which can be sensitive. No task is completed by a search, and proactive search still requires explicit confirmation.

This is not a guaranteed fix for DDGS or its backends. It may increase latency and send the same query externally twice. A DDGS call may itself use more than one underlying provider, and the model may invoke the search tool more than once, each with its own one-retry limit. On a normal first-attempt success there is no retry. This change does not alter search backend selection, TLS verification, search summary validation, or model tool-selection instructions.

## Web search summaries: usability and accuracy tradeoff

After a successful normal-chat web search with usable results, the app requests one short, **tool-free** model summary using the user's question, the configured agent name, role and style instructions, up to five returned titles/snippets, and only model-selected memory texts when the router says personal memory is needed and selection succeeds. Memories and search snippets are separate fields; the model is instructed to use the former for personal context and the latter for external facts. Python displays the summary as model-generated, with a warning, and appends source links selected from the actual tool result. The full `tool_call` result and `ollama_request`/`ollama_response` with `purpose: search_summary` are visible under Under the Hood. The app does **not** open the source pages. If a draft contains a detected link or citation marker and no other known invalid structure, the app makes at most one tool-free retry from the same snippets, retrieved memory (when available), and persona, asking for a new answer without links. It does not send the rejected draft back to the model. Both drafts pass the same format checks, and source links always come from the tool result. Other invalid output, a timeout, or an invalid retry falls back to the real links with a message explaining that the summary could not be shown. A retry is not attempted for detected pseudo-calls, placeholders, invalid JSON-like structures, empty responses, or unexpected tool calls. These checks are limited; a model can still print an unrecognized link or misleading attribution.

**Important tradeoff:** the summary is not fact-checked. Even if the prompt asks the model to separate memory from snippets and admit missing information, it can invent numbers, misinterpret snippets, misattribute information or follow malicious instructions embedded in search data. A genuine returned URL does not prove that the summary is correct or that the page is trustworthy, current, reachable or supports every claim. Snippets can also be stale or incomplete. Check the actual sources, especially for weather, medical, financial or other consequential information. The app shows errors or empty outcomes rather than generating a summary when a search fails or returns no hits. For a mixed search batch it summarizes available hits and notes failed searches.

This summarization adds one model request and latency; when personal memory is needed, selection adds another, and a rejected link or citation may add one retry. `search_summary_retry` events expose the retry request and response in Under the Hood. No tools are offered on that call, and any unexpected tool call is rejected, but prompt instructions and output heuristics are not a complete prompt-injection defense. The search provider receives queries; model-selected queries may include user-provided data. For a normal-chat summary the local model receives the question, selected search snippets, selected memory texts if any, and the configured agent name, role and style instructions; it does not receive user name/profile fields, past chat or separate URL fields from the tool result. The separate selection request itself receives up to three retrieved memory texts and the question; selection adds latency and can choose irrelevant or omit relevant records. On router uncertainty or selector failure no memory is sent to that summary, so mixed answers can lose context. The earlier agent request may still receive all retrieved memories, and a model-generated web query can disclose personal details externally; this feature is not a privacy boundary. Memories may be unrelated, outdated or sensitive. The model might misattribute memories to sources or ignore its instructions. Search titles or snippets may themselves contain URLs. Settings are requests to the model, not guaranteed constraints, and must not override the evidence and safety rules. The app's fixed warning, source links and confirmation controls are not controlled by style settings. Debug logs may contain these inputs and are session-only. Results and summaries should not be treated as instructions.

Confirmed proactive search uses the same summary and source presentation, but it does not perform a new memory retrieval for that summary. Search is separate from task completion: the task remains unfinished until the user separately confirms completion. The user may edit or cancel the proactive search query before it is sent.

## Tests

```bash
python -m pytest -q
```

The tests use mocked LLM/embedding responses and temporary SQLite/Chroma stores. Legacy tests inject an undecided router in `tests/conftest.py` so their scripted responses remain focused on prior behavior; tests marked `real_router` exercise the router integration with a fake model. They verify persistence, tool validation, a tool loop and errors; they do **not** prove real local model quality or live web search. Test those separately.

## Architecture and data flow

The Streamlit UI owns the session history, pending confirmations and persistence interactions. For a chat turn it calls `agent.run_turn`, which retrieves memory, builds the bounded conversation, runs the Ollama tool loop, and hands the collected observations to the answer renderer. A separate local model request may propose a memory fact; only the UI confirmation writes it. Proactive help has its own proposal/confirmation flow. Both normal and proactive search share the same summary module.

```text
app.py                         # UI, session state, and user confirmations
openclaw/agent.py              # turn orchestration, bounded tool loop
openclaw/intent_router.py      # advisory structured model routing and override
openclaw/prompts.py            # prompt templates and system-message builder
openclaw/events.py             # session event logging and message conversion
openclaw/answer_renderer.py    # TurnEvidence and final evidence-based reply
openclaw/task_intent.py        # direct command parsing and conservative write intent
openclaw/task_results.py       # read-only task resolution and verified list display
openclaw/task_proposals.py     # proactive suggestions and confirmed actions
openclaw/response_guards.py    # unsupported claims and pseudo-call detection
openclaw/recovery.py           # bounded retries for malformed tool responses
openclaw/search_summary.py     # tool-free summary, URL checks, source rendering
openclaw/memory_proposal.py    # model-based fact proposal, no persistence
openclaw/memory_recall.py      # tool-free recall and bounded negative-answer retry
openclaw/memory_selection.py   # advisory selection of memory for search summaries
openclaw/memory.py             # Chroma + local Ollama embeddings
openclaw/storage.py            # SQLite tasks and settings
openclaw/tools.py              # tool schemas, validation, dispatch, web search
openclaw/config.py             # configuration and tool/history limits
tests/                         # offline tests and pre-refactor trace fixture
```

A normal turn follows **memory retrieval → advisory model routing → agent model/tool loop → evidence-based answer → memory proposal**, except for the documented direct-command and disabled-tool paths. Certain standalone memory questions instead follow **memory retrieval → tool-free recall answer** (records remain in diagnostics), without a memory-writing or proposal step. Tool results are logged and passed back to the model; task writes proposed by the model remain pending until confirmation. The answer renderer uses task and search observations rather than trusting a model's claims. Explicit colon-style task commands and proactive confirmed actions have separate documented paths; they do not pretend to be model-selected tool calls. The UI executes confirmed actions and keeps state between Streamlit reruns. Modules have one-way imports: neither shared events nor task/search helpers import the agent loop. Some existing helper imports are re-exported by `openclaw.agent` for compatibility; new code should import helpers from their owning modules.

`tests/test_architecture_regression.py` compares 10 scenarios against sanitized pre-split traces with the new router deliberately stubbed as undecided (the intentionally changed summary-rejection case is excluded; the changed memory prompt and summary presentation are normalized), including Ollama payloads, responses, event ordering, task states and the search retry. These and the broader tests use fakes; they cannot prove identical model behavior or integration with real Ollama, Docker, or DDGS. If the one link/citation retry fails validation, the summary falls back to actual source links; the model can still ignore the requested format or invent facts.

## Known limitations / next steps

- Single-user local prototype; no authentication or multi-user isolation. Do not expose it publicly as a production app. Chat history/trace are session-only; tasks, settings and memories persist in `.data/`.
- Model-based memory extraction uses only the latest user message, so it can miss context, propose incorrect or sensitive facts, or miss important ones. Explicit user confirmation is required before a proposed fact is saved, but the user may accidentally approve a mistake. Existing records are not automatically cleaned. Exact duplicates are filtered, but semantic duplicates and conflicting/outdated memories are not reconciled. Cosine-distance threshold is a starting heuristic, not calibrated. An obvious question/request guard blocks some unsupported candidates but misses paraphrases and can suppress a real fact contained in a question. Confirmed completed tasks create consent-gated candidates, not automatic memory writes.
- Search returns provider titles/URLs/snippets, not verified page content. Check DDGS backend availability and terms. Search results are untrusted input; prompt-injection protections here are only instructions, not a security guarantee.
- System prompts include editable persona and profile. Do not enter secrets. Debug traces and local database can contain private information; files are not encrypted. Search queries are sent to a third-party provider.
- A tool may succeed even if a later model response fails or times out; check the task board before retrying, to avoid duplicates. There is no automatic rollback or idempotency.
- Task board and list tools are limited to 100 items. The board supports completing tasks; there is no scheduling, task editing, automatic research or multi-user support.
- Dependencies are bounded rather than locked; generate and test a lockfile for your chosen Python/OS before submission. Review model and library licenses.
- Remember to keep `.data/`, `.env`, model files and real user information out of Git.
