"""Tests for CRUD.save_pdfs_from_discord (the !upload path).

generate_embedding is mocked, so these tests need no OpenAI key, and the CRUD
object is built without its Chroma client, which this method never touches.
"""

from unittest.mock import AsyncMock

import pytest

from databases.chroma import crudChroma
from databases.chroma.crudChroma import CRUD, PDF_CHUNK_SIZE


@pytest.fixture
def fake_embedding(monkeypatch):
    mock = AsyncMock(side_effect=lambda text: [float(len(text)), 0.0, 1.0])
    monkeypatch.setattr(crudChroma, "generate_embedding", mock)
    return mock


@pytest.fixture
def crud():
    return CRUD.__new__(CRUD)


def multi_page_text(pages=3):
    # Each page is ~900 characters, so the whole text is well over one chunk.
    return "\n\n".join(
        " ".join(f"page{page}-word{word}" for word in range(80))
        for page in range(1, pages + 1)
    )


@pytest.mark.asyncio
async def test_multi_page_text_is_split_into_chunks_with_metadata(crud, fake_embedding):
    text = multi_page_text()

    result = await crud.save_pdfs_from_discord("alice#1234", 42, "notes.pdf", text)

    assert len(result) > 1
    assert fake_embedding.await_count == len(result)

    ids = set()
    for index, item in enumerate(result):
        chunk = item["document"]
        metadata = item["metadata"]

        assert item["collection_name"] == 42
        assert chunk.strip()
        assert len(chunk) <= PDF_CHUNK_SIZE
        assert chunk in text
        assert item["embedding"] == [float(len(chunk)), 0.0, 1.0]
        fake_embedding.assert_any_await(chunk)

        assert metadata["source"] == "notes.pdf"
        assert metadata["filename"] == "notes.pdf"
        assert metadata["chunk_index"] == index
        assert metadata["total_chunks"] == len(result)
        assert metadata["uploader"] == "alice#1234"
        ids.add(metadata["id"])

    assert len(ids) == len(result)
    # Text from the first and last pages both made it into the chunks.
    assert "page1-word0" in result[0]["document"]
    assert "page3-word79" in result[-1]["document"]


@pytest.mark.asyncio
@pytest.mark.parametrize("text", ["", None, "   \n\n  \t"])
async def test_empty_text_returns_no_chunks(crud, fake_embedding, text):
    result = await crud.save_pdfs_from_discord("alice#1234", 42, "scan.pdf", text)

    assert result == []
    fake_embedding.assert_not_awaited()
