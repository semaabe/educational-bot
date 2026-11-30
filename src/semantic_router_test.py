"""Role-based routing through POST /query on the real backend.app.

Requests carry a syntactically valid ``Authorization: Bearer test-token`` header,
so they get past the scheme check and reach JWT decoding. ``jwt.decode`` is
mocked where the middleware's ``authenticate`` calls it (``backend.auth.jwt``),
and each test sets the claims it returns.

The semantic route layer is replaced by a stub that maps each test query to a
fixed route name, so the role filter in ``SemanticRouter.process_query`` is
exercised without the sentence encoder. LLM and embedding calls fail the test
if anything reaches them. Startup events are not run.
"""

from unittest.mock import AsyncMock, Mock

import jwt
import pytest
from fastapi.testclient import TestClient
from semantic_router.schema import RouteChoice

from backend import app as app_module
from backend.modelsPydantic import QueryRequest

TOKEN = "test-token"
VALID_HEADER = {"Authorization": f"Bearer {TOKEN}"}

STUDENT_QUERY = "I am feeling overwhelmed and need to talk to someone"
PROFESSOR_QUERY = "show me the progress report for my students"
PROBLEM_QUERY = "help me design a problem for next week's quiz"
SHARED_QUERY = "where are the lecture slides for week 3?"
COLLECTION_QUERY = "what is a derivative?"

# What the stubbed route layer returns for each query.
ROUTE_FOR_QUERY = {
    STUDENT_QUERY: "mental_support_rt",      # student only
    PROFESSOR_QUERY: "progress_report",      # professor only
    PROBLEM_QUERY: "problem_solve_rt",       # professor only
    SHARED_QUERY: "material_info_rt",        # student and professor
    COLLECTION_QUERY: "Calculus1",           # collection route, not role-restricted
}


def body(query=SHARED_QUERY):
    return {"query": query, "guild_id": 123, "channel_id": 456}


def claims(role):
    payload = {"sub": "user-1", "aud": "fams-educational-bot-api", "iss": "fams-educational-bot"}
    if role is not None:
        payload["role"] = role
    return payload


@pytest.fixture(autouse=True)
def no_llm_or_embedding_calls(monkeypatch):
    """/query only routes; any LLM or embedding call means isolation broke."""
    for target in (
        "router.semanticRouter.fetchGptResponse",
        "router.semanticRouter.generate_embedding",
        "backend.app.fetchGptResponse",
        "backend.app.generate_embedding",
    ):
        monkeypatch.setattr(target, AsyncMock(side_effect=AssertionError(f"{target} was called")))


@pytest.fixture
def decode(monkeypatch):
    """jwt.decode as called by backend.auth.decode_token, which the middleware uses."""
    mock = Mock(name="jwt.decode")
    monkeypatch.setattr("backend.auth.jwt.decode", mock)
    return mock


@pytest.fixture
def route_layer(monkeypatch):
    """Stands in for the Aurelio route layer, so no encoder or index is needed."""
    layer = Mock(side_effect=lambda query: RouteChoice(name=ROUTE_FOR_QUERY[query]))
    # A non-None route_layer makes _init_route_layer skip building the real one.
    monkeypatch.setattr(app_module.semantic_router, "route_layer", layer)
    return layer


@pytest.fixture
def client(route_layer):
    # Not used as a context manager, so startup events do not run.
    return TestClient(app_module.app)


def query_as(client, decode, role, query):
    decode.return_value = claims(role)
    return client.post("/query", json=body(query), headers=VALID_HEADER)


# --- the header reaches the mocked decoder ----------------------------------

def test_valid_bearer_header_reaches_mocked_decode(client, decode):
    response = query_as(client, decode, "student", SHARED_QUERY)
    assert response.status_code == 200
    assert decode.called
    assert decode.call_args.args[0] == TOKEN


# --- role routing -----------------------------------------------------------

@pytest.mark.parametrize(
    "role, query, route",
    [
        ("student", STUDENT_QUERY, "mental_support_rt"),
        ("student", SHARED_QUERY, "material_info_rt"),
        ("professor", PROFESSOR_QUERY, "progress_report"),
        ("professor", PROBLEM_QUERY, "problem_solve_rt"),
        ("professor", SHARED_QUERY, "material_info_rt"),
    ],
)
def test_role_reaches_its_own_routes(client, decode, route_layer, role, query, route):
    response = query_as(client, decode, role, query)
    assert response.status_code == 200
    assert response.json()["name"] == route
    route_layer.assert_called_once_with(query)


@pytest.mark.parametrize(
    "role, query",
    [
        ("student", PROFESSOR_QUERY),
        ("student", PROBLEM_QUERY),
        ("professor", STUDENT_QUERY),
    ],
)
def test_role_cannot_reach_other_roles_routes(client, decode, role, query):
    response = query_as(client, decode, role, query)
    assert response.status_code == 200
    # Answered as "no route matched", the same as an unknown query.
    assert response.json()["name"] is None


@pytest.mark.parametrize("role", ["student", "professor"])
def test_unrestricted_collection_routes_are_open_to_both_roles(client, decode, role):
    response = query_as(client, decode, role, COLLECTION_QUERY)
    assert response.status_code == 200
    assert response.json()["name"] == "Calculus1"


# --- authentication failures never reach the router -------------------------

def test_missing_token_returns_401(client, decode, route_layer):
    response = client.post("/query", json=body())
    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"
    decode.assert_not_called()
    route_layer.assert_not_called()


@pytest.mark.parametrize(
    "header",
    [
        f"Token {TOKEN}",          # wrong scheme
        "Basic dXNlcjpwYXNz",      # wrong scheme
        TOKEN,                     # no scheme
        "Bearer",                  # scheme without a token
        f"Bearer {TOKEN} extra",   # too many parts
    ],
)
def test_malformed_scheme_returns_401(client, decode, route_layer, header):
    # backend/auth.py documents 401 for any scheme other than Bearer.
    response = client.post("/query", json=body(), headers={"Authorization": header})
    assert response.status_code == 401
    decode.assert_not_called()
    route_layer.assert_not_called()


@pytest.mark.parametrize(
    "error",
    [jwt.InvalidTokenError, jwt.DecodeError, jwt.InvalidSignatureError, jwt.ExpiredSignatureError],
)
def test_invalid_token_returns_401(client, decode, route_layer, error):
    decode.side_effect = error("rejected")
    response = client.post("/query", json=body(), headers=VALID_HEADER)
    assert response.status_code == 401
    decode.assert_called_once()
    route_layer.assert_not_called()


def test_token_without_role_returns_403(client, decode, route_layer):
    response = query_as(client, decode, None, SHARED_QUERY)
    assert response.status_code == 403
    assert response.json()["detail"] == "Token does not contain a role claim"
    route_layer.assert_not_called()


@pytest.mark.parametrize("role", ["superuser", "guest", ""])
def test_unsupported_role_returns_403(client, decode, route_layer, role):
    response = query_as(client, decode, role, SHARED_QUERY)
    assert response.status_code == 403
    route_layer.assert_not_called()


# --- router fails closed for roles it has no mapping for ---------------------
# backend.auth already rejects unknown roles, and /resource_query calls the
# router without a role, so the router itself must not hand those out.

@pytest.mark.asyncio
@pytest.mark.parametrize("role", [None, "superuser", "ta", "admin"])
@pytest.mark.parametrize("query", [STUDENT_QUERY, PROFESSOR_QUERY, SHARED_QUERY])
async def test_router_denies_restricted_routes_to_unmapped_roles(route_layer, role, query):
    result = await app_module.semantic_router.process_query(QueryRequest(**body(query)), role=role)
    assert result.name is None


@pytest.mark.asyncio
@pytest.mark.parametrize("role", [None, "superuser", "ta", "admin"])
async def test_router_keeps_collection_routes_open_to_unmapped_roles(route_layer, role):
    result = await app_module.semantic_router.process_query(
        QueryRequest(**body(COLLECTION_QUERY)), role=role
    )
    assert result.name == "Calculus1"
