"""Course materials in, answers with sources out, through the real backend.app.

Chroma and the semantic router are real; OpenAI (embeddings and chat) is faked
and Chroma lives in a temporary folder. Nothing touches the developer's data.
"""

from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from community_apps import getMessageDiscord
from router import utterances
from utlis.prompts import NO_MATERIAL_ANSWER

CALCULUS = ["How do I find the derivative of a function?", "Can you explain the chain rule?"]
NARUTO = ["Who are the members of Team 7 in Naruto?", "What are the tailed beasts in Naruto?"]
QUERY = {"query": "How do I find the derivative of a function?", "guild_id": 1, "channel_id": 2}


def upload(client, filename="week1.pdf"):
    response = client.post(
        "/upload_pdfs",
        data={"collection_name": "Calculus", "user": "1"},
        files=[("files", (filename, b"%PDF", "application/pdf"))],
    )
    return response.json()["results"][0]


# --- answering ----------------------------------------------------------------

def test_answer_names_the_files_it_came_from(client, router, llm, pdf_text):
    router._setup_routes({"Calculus": CALCULUS})
    upload(client)

    response = client.post("/resource_query", json=QUERY)

    assert response.status_code == 200
    assert response.json() == {"answer": "Use the power rule.", "sources": ["week1.pdf"]}
    llm.invoke.assert_called_once()


@pytest.mark.parametrize("routes", [{}, {"Calculus": CALCULUS}], ids=["no-course", "empty-course"])
def test_gpt_is_not_asked_without_material(client, router, llm, routes):
    router._setup_routes(routes)
    response = client.post("/resource_query", json=QUERY)
    assert response.status_code == 200
    assert response.json() == {"answer": NO_MATERIAL_ANSWER, "sources": []}
    llm.invoke.assert_not_called()


def test_question_matching_no_route_searches_every_course(client, router, llm, crud, pdf_text):
    crud.client.create_collection("Calculus", metadata={"description": "Calc 1"})
    upload(client)
    response = client.post("/resource_query", json=QUERY)
    assert response.json() == {"answer": "Use the power rule.", "sources": ["week1.pdf"]}


def test_unmatched_question_does_not_search_chat_history(client, router, llm, crud):
    crud.client.create_collection("chat_history_2").add(
        ids=["1"], documents=["private message"], embeddings=[[1.0, 1.0, 2.0]])
    assert client.post("/resource_query", json=QUERY).json()["answer"] == NO_MATERIAL_ANSWER
    llm.invoke.assert_not_called()


def test_no_sources_when_the_files_do_not_answer(client, router, llm, pdf_text):
    router._setup_routes({"Calculus": CALCULUS})
    upload(client)
    llm.invoke.return_value.content = NO_MATERIAL_ANSWER
    assert client.post("/resource_query", json=QUERY).json() == {"answer": NO_MATERIAL_ANSWER, "sources": []}


def test_gpt_gets_the_files_the_question_and_the_refusal_wording(client, router, llm, pdf_text):
    router._setup_routes({"Calculus": CALCULUS})
    upload(client)
    client.post("/resource_query", json=QUERY)
    prompt = llm.invoke.call_args.args[0][0][1]
    for expected in ("[File: week1.pdf]", "The power rule.", QUERY["query"], NO_MATERIAL_ANSWER):
        assert expected in prompt
    assert "{" not in prompt


def test_failed_search_is_an_error_not_missing_material(client, router, crud, monkeypatch):
    router._setup_routes({"Calculus": CALCULUS})
    monkeypatch.setattr(crud, "client", Mock(get_collection=Mock(side_effect=RuntimeError("down"))))
    assert client.post("/resource_query", json=QUERY).status_code == 500


# --- uploading ----------------------------------------------------------------

def test_uploading_a_file_again_replaces_it(client, crud, pdf_text):
    upload(client)
    upload(client, "week2.pdf")
    pdf_text("Corrected notes.")
    assert upload(client)["chunks"] == 1

    stored = crud.client.get_collection("Calculus").get()
    week1 = [d for d, m in zip(stored["documents"], stored["metadatas"]) if m["filename"] == "week1.pdf"]
    assert week1 == ["Corrected notes."]
    assert any(m["filename"] == "week2.pdf" for m in stored["metadatas"])


def test_failed_reupload_keeps_the_previous_version(client, crud, pdf_text, monkeypatch):
    upload(client)
    before = sorted(crud.client.get_collection("Calculus").get()["ids"])
    save = crud.save_to_db

    async def save_one_then_fail(items):
        await save(items[:1])
        raise RuntimeError("disk full")

    monkeypatch.setattr(crud, "save_to_db", save_one_then_fail)
    assert upload(client)["status"] == "failed"
    assert sorted(crud.client.get_collection("Calculus").get()["ids"]) == before


# --- /load --------------------------------------------------------------------

def test_load_stores_every_chunk_once(client, crud, pdf_text, tmp_path, monkeypatch):
    folder = tmp_path / "pdfs"
    folder.mkdir()
    (folder / "lab_manual.pdf").write_bytes(b"%PDF")
    (folder / "syllabus.pdf").write_bytes(b"%PDF")
    (tmp_path / "hyperlinks.csv").write_text("https://nyu.test/lab_manual.pdf,Lab manual\n")
    monkeypatch.setenv("PDF_OUTPUT_DIR", str(folder))

    first = client.post("/load_course_materials", json={})
    second = client.post("/load_course_materials", json={})

    assert first.status_code == second.status_code == 200
    files = first.json()["files"]
    assert files["lab_manual.pdf"] > 1
    stored = crud.client.get_collection("course_materials").get()
    assert len(stored["ids"]) == sum(files.values())
    assert {m["source"] for m in stored["metadatas"]} == {
        "[lab manual](https://nyu.test/lab_manual.pdf)", "syllabus",
    }


def test_load_reports_a_missing_folder(client, tmp_path, monkeypatch):
    monkeypatch.setenv("PDF_OUTPUT_DIR", str(tmp_path / "nowhere"))
    assert client.post("/load_course_materials", json={}).status_code == 404


def test_load_reports_a_failure(client, pdf_text, crud, tmp_path, monkeypatch):
    (tmp_path / "a.pdf").write_bytes(b"%PDF")
    monkeypatch.setenv("PDF_OUTPUT_DIR", str(tmp_path))
    monkeypatch.setattr(crud, "save_to_db", AsyncMock(side_effect=RuntimeError("disk full")))
    assert client.post("/load_course_materials", json={}).status_code == 500


# --- routing ------------------------------------------------------------------

def test_replaced_and_added_routes_take_effect(router):
    router._setup_routes({"Calculus": CALCULUS})
    router._setup_routes({"naruto": NARUTO, "no_examples": []})
    assert router.route_layer(NARUTO[0]).name == "naruto"
    assert router.route_layer(CALCULUS[0]).name != "Calculus"

    router.add_route("Calculus", CALCULUS)
    assert router.route_layer(CALCULUS[0]).name == "Calculus"
    assert router.route_layer(NARUTO[0]).name == "naruto"


def test_deleted_course_stops_matching(client, router, llm, pdf_text):
    router._setup_routes({"Calculus": CALCULUS})
    upload(client)
    assert client.delete("/collections/Calculus").status_code == 200
    assert client.post("/resource_query", json=QUERY).json()["answer"] == NO_MATERIAL_ANSWER


@pytest.mark.parametrize("reply, routed", [
    ('```python\nnot a list', False),
    ('renamed_by_gpt = ["What is a limit?", "Explain integrals"]', True),
])
def test_new_collection_reports_whether_it_is_routed(client, router, llm, reply, routed, monkeypatch, tmp_path):
    monkeypatch.setattr(utterances, "_get_utterances_path", lambda: str(tmp_path / "utterances.json"))
    llm.invoke.return_value.content = reply
    name = f"calc-{routed}"
    response = client.post("/collections", json={"name": name, "description": "Calc 1"})
    assert response.status_code == 200
    assert response.json()["routed"] is routed
    assert [r.name for r in router.routes] == ([name] if routed else [])


# --- Discord replies ----------------------------------------------------------

def discord_command(name):
    commands = {}

    def command(**options):
        return lambda function: commands.setdefault(options["name"], function)

    def event(function):
        return function

    bot = SimpleNamespace(tree=SimpleNamespace(command=command), command=command, event=event, user=None)
    return getMessageDiscord.DiscordBot(bot), commands[name]


def interaction():
    return SimpleNamespace(
        user=SimpleNamespace(mention="@student"), guild=SimpleNamespace(id=1),
        channel=SimpleNamespace(id=2, name="general"), id=3, created_at=None,
        response=SimpleNamespace(send_message=AsyncMock()), followup=SimpleNamespace(send=AsyncMock()),
    )


@pytest.mark.asyncio
async def test_discord_reply_lists_the_sources(monkeypatch):
    reply = Mock(status_code=200)
    reply.json.return_value = {"answer": "Use the power rule.", "sources": ["week1.pdf"]}
    monkeypatch.setattr(getMessageDiscord, "send_to_app", AsyncMock(return_value=reply))
    monkeypatch.setattr(getMessageDiscord, "profanity_checker", AsyncMock(return_value=[0.0]))
    monkeypatch.setattr(getMessageDiscord, "get_parameters", AsyncMock(return_value={}))
    _, resource = discord_command("resource")
    student = interaction()

    await resource(student, "How do I find a derivative?")

    student.followup.send.assert_awaited_once_with("Use the power rule.\n\nSources:\nweek1.pdf")


@pytest.mark.asyncio
async def test_get_collections_lists_the_backend_reply(monkeypatch):
    reply = Mock(status_code=200)
    reply.json.return_value = [{"name": "Calculus", "description": "Calc 1", "document_count": 4}]
    monkeypatch.setattr(getMessageDiscord, "get_from_app", AsyncMock(return_value=reply))
    _, get_collections = discord_command("get_collections")
    student = interaction()

    await get_collections(student)

    assert "**Calculus**" in student.followup.send.await_args.args[0]
