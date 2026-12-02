# Docker для OpenClaw Starter (Windows + Docker Desktop)

Це додаткові файли до наявного проєкту, а не повний проєкт. Покладіть Dockerfile, compose.yaml та .dockerignore поруч із app.py і requirements.txt. Dockerfile використовує папку openclaw/ з вихідним кодом. Не перезаписуйте власний код іншою версією проєкту.

Вимоги: Docker Desktop із Linux containers, запущений Ollama на Windows і моделі qwen2.5:7b та nomic-embed-text. Використовується Docker Desktop host.docker.internal. Моделі та GPU обробляються Ollama на Windows, тому контейнеру Streamlit не потрібна конфігурація GPU. Вебпошук потребує мережі. Побудова контейнера й інтернет-залежності можуть підпадати під політики безпеки організації.

Зупиніть Streamlit на Windows, якщо порт 8501 зайнятий. Запустіть у PowerShell з папки проєкту:

    ollama list
    docker version
    docker compose version
    docker compose up --build

Відкрийте http://localhost:8501. Перший запуск збирає образ і встановлює залежності, він може зайняти кілька хвилин. Щоб зупинити: Ctrl+C або docker compose down. Дані SQLite та ChromaDB зберігаються в Docker volume openclaw_data (назва фактично включає префікс проєкту). `docker compose down -v` ВИДАЛЯЄ volume та дані. Дані з локальної папки .data автоматично не мігруються.

Якщо немає з'єднання з Ollama, перевірте на Windows:

    Invoke-RestMethod http://localhost:11434/api/tags

Потім у другому PowerShell (у папці проєкту, коли контейнер запущено):

    docker compose exec app python -c "import urllib.request; print(urllib.request.urlopen('http://host.docker.internal:11434/api/tags', timeout=5).read().decode())"

Якщо перший запит не працює, перевірте запуск Ollama та наявність моделей. Якщо перший працює, а другий ні, збережіть текст помилки для діагностики мережі Docker Desktop, прив'язки Ollama та firewall. Не відкривайте Ollama на всі мережеві інтерфейси і не змінюйте політики безпеки навмання: Ollama API зазвичай не захищений автентифікацією.

Dockerfile і конфігурація є стартовим варіантом; у цьому середовищі не було Docker Engine, тому збірка та взаємодія з Ollama не протестовані.
