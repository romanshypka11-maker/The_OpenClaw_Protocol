# Running OpenClaw with Docker Desktop on Windows

This guide runs the Streamlit application in Docker Desktop and Ollama on Windows. Ollama on the host handles the models and, if available, the GPU; the Streamlit container does not need separate GPU configuration.

## Requirements

- Docker Desktop with the Docker Engine running in Linux containers mode.
- [Ollama](https://ollama.com), installed and running on Windows.
- The chat and embedding models specified in your `compose.yaml`, downloaded through Ollama.
- Network access to download dependencies and models on first setup and to use web search. Search queries are sent to an external provider.

Open PowerShell in the project root, where `compose.yaml`, `Dockerfile` and `app.py` are located. Check that the programs are available and see which models are installed:

```powershell
docker version
docker compose version
ollama list
```

## Check the models

In `compose.yaml`, find `OPENCLAW_CHAT_MODEL` and `OPENCLAW_EMBED_MODEL` under `environment`. These are the model names the container is configured to use. You can also inspect the resolved configuration:

```powershell
docker compose config
```

The output may contain environment variable values. Check it for secrets before sharing it.

If a configured model is missing from `ollama list`, download it. For example, **if** Compose specifies `llama3.1:8b` and `nomic-embed-text`:

```powershell
ollama pull llama3.1:8b
ollama pull nomic-embed-text
```

If Compose specifies `qwen2.5:7b` instead, download that chat model:

```powershell
ollama pull qwen2.5:7b
```

For another model, use its exact name from the configuration. Changing the embedding model creates a separate memory collection; existing records are not migrated automatically.

## Build and run

If the port specified in `compose.yaml`—usually `8501`—is already in use by another Streamlit instance, stop that instance first.

```powershell
docker compose up -d --build
```

Open <http://localhost:8501> if Compose maps port `8501`. The first build may take several minutes. After changing the code, repeat the command with `--build` to rebuild the image.

Check the container status and logs:

```powershell
docker compose ps
docker compose logs --tail 100 app
```

To stop the containers without deleting their data:

```powershell
docker compose stop
```

## Data storage

Tasks, settings and long-term memories are stored in the Docker volume configured in `compose.yaml`. The actual volume name usually includes the Compose project prefix. A local `.data` folder on Windows is **not automatically migrated** to this volume. A different project directory or Compose project name may use a different volume.

**Do not run `docker compose down -v` if you want to keep the data:** it deletes the project's volumes.

## If the application cannot reach Ollama

First, check whether Ollama responds on Windows:

```powershell
Invoke-RestMethod http://localhost:11434/api/tags
```

Then, while the container is running, open a second PowerShell window in the project directory and check access from inside the container:

```powershell
docker compose exec app python -c "import urllib.request; print(urllib.request.urlopen('http://host.docker.internal:11434/api/tags', timeout=5).read().decode())"
```

These examples match the typical setting `OLLAMA_HOST: http://host.docker.internal:11434`. If your Compose configuration uses a different host or port, check those instead. The example service is named `app`; use your service name if you changed it.

If the first command fails, check that Ollama is running. If the first works but the second fails, check Docker Desktop's network access to Ollama and inspect the logs. Do not expose Ollama on all network interfaces or change security rules without understanding the implications: the Ollama API normally has no authentication.

If Ollama is reachable but the application cannot answer, check `ollama list`, the model names in Compose and the error messages in the UI and logs. Web search depends on a separate external provider and may fail even when Ollama is reachable.

## Testing status

An earlier version of the application was exercised through Docker and Ollama in the real UI, including task, memory and search flows. The latest memory-logic changes still need to be retested with a real model; automated tests with fake responses do not replace that check.
