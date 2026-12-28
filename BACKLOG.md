# Backlog

What we tried, replaced or deleted, in a line each. Check here before building
something again. When you delete code, add a line.

## Removed

| When | What | Why |
|---|---|---|
| 2026-12 | `gpt-3.5-turbo` | Retired by OpenAI; replaced by `CHAT_MODEL` in `queryLangchain.py` |
| 2026-12 | Second GPT call per answer | The first result was thrown away |
| 2026-12 | `DirectoryLoader` for `/load` | Lost filenames and stored one chunk per batch; replaced by PyPDF2 |
| 2026-02 | Postgres `crud_test.py` | Needed an existing user; replaced by `workflow_test.py` |
| 2024-07 | Chat history in SQL (`crudSQL.py`) | Chat history is stored in ChromaDB |
| 2024-07 | OpenAI Assistants for channel summaries (`gptAssistant.py`) | Replaced by our own search plus one GPT call |

## Tried, never merged

| When | What | Where |
|---|---|---|
| 2026-04 | Query reshaping: expand short questions like "week3 slides" before searching | `story7-query-reshaping-yuxin` |
| 2026-04 | Bot-to-API handshake with sessions and heartbeats | `fastapi-health-and-auth-handshake` |
| 2025-10 | Centroid routing: match a question to each collection's average embedding | Commit `22fbf43` |

## Unused, to be deleted

Still in the code, but nothing calls it. Move each line to Removed once it is gone.

| What | Where |
|---|---|
| LangChain `RetrievalQA` pipeline and a second GPT helper | `queryLangchain.py` |
| Role tables, canned replies and an extra answer function | `semanticRouter.py` |
| Duplicate `delete_collection` | `crudChroma.py` |
| `process_pdf` | `getMessageDiscord.py` |
| PowerPoint to PDF conversion | `getPdfs.py` |
| `ping` | `crudPostgres.py` |
| `require_db_path`, `DISTANCE_THRESHOLD` | `config.py` |
| File search helper | `getFileDir.py` |
| Manual test scripts | `testcollection.py`, `src/db_test.py` |
| Slack bot (not decided yet) | `getMessageSlack.py` |
