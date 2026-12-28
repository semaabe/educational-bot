"""Shared fixtures: the real API, Chroma (in a temporary folder) and router, with OpenAI faked."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from backend import app as app_module
from backend import auth
from databases.chroma import crudChroma
from router.semanticRouter import SemanticRouter
from services import queryLangchain


async def fake_embedding(text, option="openai"):
    return [float(len(text) % 7 + 1), 1.0, 2.0]


@pytest.fixture
def llm(monkeypatch):
    client = Mock()
    client.invoke.return_value = SimpleNamespace(content="Use the power rule.")
    monkeypatch.setattr(queryLangchain, "create_llm", lambda: client)
    return client


@pytest.fixture
def crud(monkeypatch, tmp_path):
    monkeypatch.setattr(crudChroma, "DB_PATH", str(tmp_path / "chromadb"))
    monkeypatch.setattr(crudChroma, "HYPERLINKS_FILE", str(tmp_path / "hyperlinks.csv"))
    monkeypatch.setattr(crudChroma, "generate_embedding", fake_embedding)
    monkeypatch.setattr(app_module, "generate_embedding", fake_embedding)
    crud = crudChroma.CRUD()
    monkeypatch.setattr(app_module, "crud", crud)
    return crud


@pytest.fixture(scope="module")
def encoder():
    return app_module.semantic_router.encoder


@pytest.fixture
def router(monkeypatch, crud, encoder):
    monkeypatch.setattr("router.semanticRouter.LocalEncoder", lambda: encoder)
    router = SemanticRouter(crud)
    monkeypatch.setattr(app_module, "semantic_router", router)
    return router


@pytest.fixture
def client(crud, router, llm):
    test_client = TestClient(app_module.app)
    test_client.headers.update(auth.auth_headers())
    return test_client


@pytest.fixture
def pdf_text(monkeypatch):
    """Text 'extracted' from every PDF; tests change it with pdf_text(...)."""
    current = {"text": "The power rule. " * 200}

    async def read(file):
        return current["text"]

    monkeypatch.setattr(app_module, "read_pdf_text", read)
    monkeypatch.setattr(crudChroma, "extract_pdf_text", lambda path: current["text"])
    return lambda text: current.update(text=text)
