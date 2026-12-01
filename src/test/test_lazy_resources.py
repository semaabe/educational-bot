"""First-use behavior of resources deferred by Task 9; no live services."""

from concurrent.futures import ThreadPoolExecutor
import json
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest

from databases.chroma import crudChroma, modelsChroma
from router import semanticRouter, utterances
from services import nlpTools, queryLangchain
from utlis import config


def test_spacy_loads_once_on_concurrent_first_use(monkeypatch):
    doc = SimpleNamespace(
        ents=[SimpleNamespace(text="NYU", label_="ORG"),
              SimpleNamespace(text="Monday", label_="DATE")],
        noun_chunks=[SimpleNamespace(text="course materials")],
    )
    model = Mock(return_value=doc)
    loader = Mock(return_value=model)
    monkeypatch.setitem(sys.modules, "spacy", SimpleNamespace(load=loader))
    processor = nlpTools.TextProcessor()
    loader.assert_not_called()
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(processor.extract_metadata, ["NYU"] * 8))
    assert all(json.loads(result) == [{"text": "NYU", "label": "ORG"}] for result in results)
    assert processor.extract_key_phrases("course materials") == ["course materials"]
    loader.assert_called_once_with("en_core_web_sm")


def test_missing_spacy_model_can_be_retried(monkeypatch):
    model = Mock()
    loader = Mock(side_effect=[OSError("model missing"), model])
    monkeypatch.setitem(sys.modules, "spacy", SimpleNamespace(load=loader))
    processor = nlpTools.TextProcessor()
    with pytest.raises(RuntimeError, match="python -m spacy download"):
        processor.extract_metadata("NYU")
    assert processor.nlp is model
    assert loader.call_count == 2


def test_missing_nltk_data_fails_at_use_without_downloading(monkeypatch):
    import nltk

    monkeypatch.setattr(nltk.data, "path", [])
    downloader = Mock(side_effect=AssertionError("unexpected download"))
    monkeypatch.setattr(nltk, "download", downloader)
    processor = nlpTools.TextProcessor()
    with pytest.raises(RuntimeError, match="nltk.downloader stopwords punkt_tab wordnet"):
        processor.preprocess_text("The students are studying.")
    downloader.assert_not_called()


def test_preprocessing_preserves_token_cleanup(monkeypatch):
    import nltk.tokenize

    monkeypatch.setattr(nltk.tokenize, "word_tokenize", lambda text: ["The", "STUDENTS", "!"])
    processor = nlpTools.TextProcessor()
    processor.stop_words = {"the"}
    processor.lemmatizer = SimpleNamespace(lemmatize=lambda token: "student")
    assert processor.preprocess_text("The STUDENTS!") == ["student"]


def test_database_opens_once_on_concurrent_first_use(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "DB_PATH", str(tmp_path))
    client = object()
    factory = Mock(return_value=client)
    monkeypatch.setitem(sys.modules, "chromadb", SimpleNamespace(PersistentClient=factory))
    crud = crudChroma.CRUD()
    factory.assert_not_called()
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda _: crud.client, range(8)))
    assert all(result is client for result in results)
    factory.assert_called_once_with(path=str(tmp_path))


def test_missing_database_path_fails_only_on_use(monkeypatch):
    monkeypatch.setattr(config, "DB_PATH", None)
    crud = crudChroma.CRUD()
    with pytest.raises(RuntimeError, match="DB_PATH is required"):
        _ = crud.client


@pytest.fixture
def router_factories(monkeypatch):
    package = ModuleType("semantic_router")
    encoders = ModuleType("semantic_router.encoders")
    routers = ModuleType("semantic_router.routers")
    encoders.LocalEncoder = Mock(return_value=object())
    routers.SemanticRouter = Mock(return_value=Mock(spec=["sync"]))
    monkeypatch.setitem(sys.modules, "semantic_router", package)
    monkeypatch.setitem(sys.modules, "semantic_router.encoders", encoders)
    monkeypatch.setitem(sys.modules, "semantic_router.routers", routers)
    return encoders.LocalEncoder, routers.SemanticRouter


def test_local_router_initializes_once_without_openai_key(monkeypatch, router_factories):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    encoder, layer = router_factories
    router = semanticRouter.create_router(object())
    encoder.assert_not_called()
    layer.assert_not_called()
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda _: router._init_route_layer(), range(8)))
    encoder.assert_called_once_with()
    layer.assert_called_once_with(encoder=encoder.return_value, routes=[], auto_sync="local")
    layer.return_value.sync.assert_called_once_with("local")


def test_router_retries_failed_initialization(router_factories):
    encoder, factory = router_factories
    factory.return_value.sync.side_effect = [ValueError("sync failed"), None]
    router = semanticRouter.create_router(object())
    with pytest.raises(RuntimeError, match="Failed to sync route layer"):
        router._init_route_layer()
    assert router.route_layer is None
    router._init_route_layer()
    assert router.route_layer is factory.return_value
    encoder.assert_called_once_with()


@pytest.mark.parametrize("factory", [queryLangchain.create_llm, queryLangchain.create_openai_client])
def test_missing_openai_key_fails_at_client_creation(monkeypatch, factory):
    monkeypatch.setattr(config, "OPENAI_API_KEY", None)
    with pytest.raises(RuntimeError, match="OPENAI_API_KEY is required"):
        factory()


@pytest.mark.asyncio
async def test_embedding_validates_key_when_used(monkeypatch):
    monkeypatch.setattr(config, "OPENAI_API_KEY", None)
    factory = Mock()
    monkeypatch.setattr(modelsChroma, "OpenAIEmbeddings", factory)
    with pytest.raises(RuntimeError, match="OPENAI_API_KEY is required"):
        await modelsChroma.generate_embedding("hello")
    factory.assert_not_called()
    monkeypatch.setattr(config, "OPENAI_API_KEY", "test-only-key")
    factory.return_value.embed_query.return_value = [0.1, 0.2]
    assert await modelsChroma.generate_embedding("hello") == [0.1, 0.2]
    factory.assert_called_once_with(model="text-embedding-ada-002", api_key="test-only-key")


@pytest.mark.asyncio
async def test_local_embedding_does_not_require_openai_key(monkeypatch):
    monkeypatch.setattr(config, "OPENAI_API_KEY", None)
    factory = Mock()
    factory.return_value.embed_query.return_value = [0.3]
    monkeypatch.setattr(modelsChroma, "SentenceTransformerEmbeddings", factory)
    assert await modelsChroma.generate_embedding("hello", option="local") == [0.3]


@pytest.mark.asyncio
async def test_retrieval_passes_the_resolved_key(monkeypatch):
    monkeypatch.setattr(config, "OPENAI_API_KEY", "test-only-key")
    monkeypatch.setattr(queryLangchain, "create_llm", Mock())
    factory = Mock()
    monkeypatch.setattr(queryLangchain, "OpenAIEmbeddings", factory)
    monkeypatch.setattr(queryLangchain, "Chroma", Mock())
    chain = Mock()
    chain.from_chain_type.return_value.invoke.return_value = {"result": "answer", "source_documents": []}
    monkeypatch.setattr(queryLangchain, "RetrievalQA", chain)
    result = await queryLangchain.fetchLangchainResponse("question", "course")
    assert result["result"] == "answer"
    factory.assert_called_once_with(model="text-embedding-ada-002", api_key="test-only-key")


@pytest.mark.asyncio
async def test_utterance_persistence_creates_directory_when_writing(monkeypatch, tmp_path):
    from unittest.mock import AsyncMock
    from router.RouteMap import ThreadSafeMap

    target = tmp_path / "new-data" / "utterances.json"
    monkeypatch.setattr(utterances, "_get_utterances_path", lambda: str(target))
    monkeypatch.setattr(utterances, "UTTERANCES", ThreadSafeMap())
    monkeypatch.setattr(utterances, "fetchGptResponse", AsyncMock(return_value="course = ['When is class?']"))
    await utterances.create_utterances("course")
    assert json.loads(target.read_text()) == {"course": ["When is class?"]}


@pytest.mark.asyncio
async def test_health_reports_unconfigured_database_as_unavailable(monkeypatch):
    from backend import app

    monkeypatch.setattr(config, "DB_PATH", None)
    monkeypatch.setattr(app, "crud", crudChroma.CRUD())
    monkeypatch.setattr(app, "_ping_postgres", lambda: None)
    monkeypatch.setattr(app, "get_build_hash", lambda: "test-build")
    result = await app.health()
    assert result["status"] == "degraded"
    assert result["checks"] == {"chromadb": "unavailable", "postgres": "ok"}
