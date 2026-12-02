import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get('OPENCLAW_DATA_DIR', ROOT / '.data')).expanduser().resolve()
OLLAMA_HOST = os.environ.get('OLLAMA_HOST', 'http://127.0.0.1:11434')
CHAT_MODEL = os.environ.get('OPENCLAW_CHAT_MODEL', 'qwen2.5:7b')
EMBED_MODEL = os.environ.get('OPENCLAW_EMBED_MODEL', 'nomic-embed-text')
MAX_TOOL_ROUNDS = 4
MAX_TOOL_CALLS = 8
MAX_HISTORY_MESSAGES = 16
