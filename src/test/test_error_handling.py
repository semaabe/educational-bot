"""Failures are reported as failures, and one slow or odd input does not stop the bot.

Chroma and the semantic router are real; OpenAI is faked and Chroma lives in a
temporary folder.
"""

import asyncio
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from backend import app as app_module
from community_apps import discordHelper, getMessageDiscord
from databases.chroma import modelsChroma
from router import utterances

QUERY = {"query": "How do I find the derivative of a function?", "guild_id": 1, "channel_id": 2}
DATABASE_DOWN = Mock(side_effect=RuntimeError("database down"))


async def fake_embedding(text):
    return [1.0, 2.0]


def message(message_id, content="When is the midterm?"):
    return {
        "channel_id": 2, "channel_name": "general", "message_id": message_id, "author": "student",
        "author_id": 5, "content": content, "timestamp": "2026-12-28T10:00:00", "profanity_score": 0.0,
    }


def collection_names(crud):
    return [collection.name for collection in crud.client.list_collections()]


# --- embeddings ---------------------------------------------------------------

@pytest.mark.asyncio
async def test_embedding_does_not_block_the_event_loop(monkeypatch):
    def slow_embedding(text):
        time.sleep(0.5)
        return [1.0]

    monkeypatch.setattr(modelsChroma, "OpenAIEmbeddings", lambda **options: Mock(embed_query=slow_embedding))
    embedding = asyncio.create_task(modelsChroma.generate_embedding("text"))
    ticks = 0
    while not embedding.done():
        await asyncio.sleep(0.01)
        ticks += 1
    assert await embedding == [1.0]
    assert ticks > 5


# --- /load --------------------------------------------------------------------

@pytest.fixture
def website_pdfs(monkeypatch, tmp_path, pdf_text):
    folder = tmp_path / "pdfs"
    folder.mkdir()
    (folder / "syllabus.pdf").write_bytes(b"%PDF")
    monkeypatch.setenv("PDF_OUTPUT_DIR", str(folder))
    monkeypatch.setattr(utterances, "_get_utterances_path", lambda: str(tmp_path / "utterances.json"))
    monkeypatch.setattr(app_module, "UTTERANCES", utterances.ThreadSafeMap())
    monkeypatch.setattr(utterances, "UTTERANCES", app_module.UTTERANCES)


@pytest.mark.parametrize("examples, routes", [
    ('course_materials = ["How do I find the derivative of a function?"]', ["course_materials"]),
    ("not a list", []),
], ids=["routed", "examples-failed"])
def test_loaded_website_pdfs_answer_questions(client, router, llm, website_pdfs, examples, routes):
    llm.invoke.return_value.content = examples
    assert client.post("/load_course_materials").status_code == 200
    assert [route.name for route in router.routes] == routes

    llm.invoke.return_value.content = "Use the power rule."
    assert client.post("/resource_query", json=QUERY).json() == {
        "answer": "Use the power rule.", "sources": ["syllabus"]}


def test_loading_keeps_an_existing_description(client, crud, llm, website_pdfs):
    crud.client.create_collection("course_materials", metadata={"description": "Physics labs"})
    client.post("/load_course_materials")
    assert crud.client.get_collection("course_materials").metadata["description"] == "Physics labs"


# --- database errors ----------------------------------------------------------

@pytest.mark.parametrize("method, path, body", [
    ("get", "/collections", None),
    ("post", "/resource_query", QUERY),
    ("post", "/channel_query", QUERY),
])
def test_database_errors_are_not_reported_as_missing_data(client, crud, llm, monkeypatch, method, path, body):
    monkeypatch.setattr(crud, "client", Mock(
        list_collections=DATABASE_DOWN, get_collection=DATABASE_DOWN, get_or_create_collection=DATABASE_DOWN))
    options = {"json": body} if body else {}
    assert getattr(client, method)(path, **options).status_code == 500
    llm.invoke.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["get_collection_info", "delete_collection"])
async def test_only_a_missing_collection_is_reported_as_not_found(crud, monkeypatch, operation):
    assert "not found" in (await getattr(crud, operation)("missing"))["error"]
    monkeypatch.setattr(crud, "client", Mock(get_collection=DATABASE_DOWN))
    with pytest.raises(RuntimeError):
        await getattr(crud, operation)("Calculus")


def test_asking_about_a_channel_does_not_create_collections(client, crud, llm):
    assert client.post("/channel_query", json=QUERY).status_code == 200
    assert collection_names(crud) == []


# --- /setup and chat history --------------------------------------------------

@pytest.mark.asyncio
@pytest.mark.parametrize("contents", [
    [], ["When is the midterm?"], ["the and of", "is it to be"], ["Lab 3 is due Friday. Submit it online.", "Where is the lab?"],
], ids=["no-messages", "one-message", "only-stop-words", "several-messages"])
async def test_setup_saves_quiet_channels(client, crud, monkeypatch, contents):
    monkeypatch.setattr(modelsChroma, "generate_embedding", fake_embedding)
    info = await discordHelper.store_channel_info(
        SimpleNamespace(id=2, name="general"), 1, [message(i, text) for i, text in enumerate(contents)])
    assert client.post("/update_info", json=info).status_code == 200
    assert crud.client.get_collection("channel_info_1").get()["ids"] == ["2"]


def test_failed_messages_are_reported_and_the_rest_saved(client, crud, monkeypatch):
    async def fails_once(text):
        if text == "bad":
            raise RuntimeError("OpenAI is down")
        return [1.0, 2.0]

    monkeypatch.setattr(modelsChroma, "generate_embedding", fails_once)
    messages = [message(1, "bad"), message(2, "good"), message(3, "bad")]
    response = client.post("/update_chat_history", json={"all_messages": {"2": messages}})
    assert response.status_code == 500
    assert response.json()["detail"] == "2 of 3 messages could not be saved"
    assert crud.client.get_collection("chat_history_2").get()["documents"] == ["good"]


@pytest.mark.parametrize("path, body", [
    ("/update_chat_history", {"all_messages": {"2": [message(1)]}}),
    ("/update_info", {"user_id": 5, "user_name": "student", "guild_id": 1, "channel_ids": [2]}),
])
def test_failed_saves_are_reported(client, crud, monkeypatch, path, body):
    monkeypatch.setattr(modelsChroma, "generate_embedding", fake_embedding)
    monkeypatch.setattr(crud, "save_to_db", AsyncMock(side_effect=RuntimeError("disk full")))
    assert client.post(path, json=body).status_code == 500


@pytest.mark.asyncio
@pytest.mark.parametrize("status_code, warned", [(200, False), (500, True)])
async def test_setup_says_when_something_was_not_saved(monkeypatch, status_code, warned):
    channel = SimpleNamespace(id=2, name="general", members=[])
    send = AsyncMock(return_value=Mock(status_code=status_code, text="error"))
    monkeypatch.setattr(discordHelper, "send_to_app", send)
    monkeypatch.setattr(getMessageDiscord, "send_to_app", send)
    monkeypatch.setattr(getMessageDiscord, "get_channels_and_messages",
                        AsyncMock(return_value=([channel], {2: [message(1)]})))
    interaction = SimpleNamespace(
        guild=SimpleNamespace(id=1, name="Course", channels=[], member_count=1),
        response=SimpleNamespace(send_message=AsyncMock()), followup=SimpleNamespace(send=AsyncMock()))
    bot = SimpleNamespace(user=None)

    await getMessageDiscord.DiscordBot.update_server_info(SimpleNamespace(bot=bot), interaction)

    replies = " ".join(call.args[0] for call in interaction.followup.send.await_args_list)
    assert "Guild information updated." in replies
    assert ("could not be saved" in replies) is warned


# --- grading ------------------------------------------------------------------

def test_grading_a_non_pdf_is_a_bad_request(client):
    response = client.post("/grading_expert", files={"file": ("essay.txt", b"text", "text/plain")})
    assert response.status_code == 400
