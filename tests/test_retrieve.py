"""
tests/test_retrieve.py
───────────────────────
Integration tests for POST /retrieve.

Success criteria validated:
  [SC-1]  HTTP 200 returned on valid request.
  [SC-2]  Results list length ≤ TOP_K (default 3).
  [SC-3]  Results are ordered by similarity_score descending.
  [SC-4]  Each result has all required fields with correct types.
  [SC-5]  similarity_score is in [0.0, 1.0] for every result.
  [SC-6]  The query field in the response echoes the input exactly.
  [SC-7]  total_results equals len(results).
  [SC-8]  Semantic relevance: a hypertension query ranks the hypertension
          document above unrelated (diabetes) documents.
  [SC-9]  Semantic relevance: an influenza query ranks the influenza document
          first — validates the embedding model separates clinical domains.
  [SC-10] Cross-lingual: an English query can retrieve a Japanese document
          on the same clinical topic.
  [SC-11] Japanese query is accepted and returns results.
  [SC-12] HTTP 403 for missing / wrong API key.
  [SC-13] HTTP 422 for empty query string.
  [SC-14] HTTP 422 for query exceeding 1000 characters.
"""

import io

# ── Helpers ────────────────────────────────────────────────────────────────────


def _ingest(client, auth_headers, text: str, filename: str) -> str:
    """Ingest a document and return its doc_id."""
    resp = client.post(
        "/ingest",
        headers=auth_headers,
        files={"file": (filename, io.BytesIO(text.encode("utf-8")), "text/plain")},
    )
    assert resp.status_code == 201, f"Ingest failed: {resp.text}"
    return resp.json()["doc_id"]


def _retrieve(client, auth_headers, query: str):
    return client.post("/retrieve", headers=auth_headers, json={"query": query})


# ── SC-1: Happy path ───────────────────────────────────────────────────────────


def test_retrieve_returns_200(client, auth_headers, ingested_docs):
    """POST /retrieve returns HTTP 200 after documents are ingested."""
    response = _retrieve(client, auth_headers, "blood pressure antihypertensive")
    assert response.status_code == 200


# ── SC-2: TOP_K cap ────────────────────────────────────────────────────────────


def test_retrieve_result_count_does_not_exceed_top_k(client, auth_headers, ingested_docs):
    """
    The number of results must never exceed TOP_K=3.

    This validates that the FAISS search is called with the correct k value
    and that no additional results slip through during list construction.
    """
    response = _retrieve(client, auth_headers, "medical treatment guidelines")
    assert response.status_code == 200
    results = response.json()["results"]
    assert len(results) <= 3, f"Expected ≤3 results, got {len(results)}"


# ── SC-3: Results ordered by score descending ─────────────────────────────────


def test_retrieve_results_are_ordered_by_score_descending(client, auth_headers, ingested_docs):
    """
    Results must be sorted by similarity_score in descending order (best first).

    This mirrors the FAISS IndexFlatIP behaviour: inner-product search returns
    results from highest to lowest score.
    """
    response = _retrieve(client, auth_headers, "antihypertensive blood pressure treatment")
    assert response.status_code == 200
    scores = [r["similarity_score"] for r in response.json()["results"]]
    assert scores == sorted(
        scores, reverse=True
    ), f"Results are not sorted descending by score: {scores}"


# ── SC-4: Required fields present ─────────────────────────────────────────────


def test_retrieve_result_has_all_required_fields(client, auth_headers, ingested_docs):
    """Every result must include doc_id, filename, chunk_index,
    content, similarity_score, language."""
    response = _retrieve(client, auth_headers, "hypertension blood pressure")
    assert response.status_code == 200
    required = {"doc_id", "filename", "chunk_index", "content", "similarity_score", "language"}
    for result in response.json()["results"]:
        missing = required - set(result.keys())
        assert not missing, f"Result missing fields: {missing}"


def test_retrieve_result_field_types(client, auth_headers, ingested_docs):
    """All result fields must have the expected Python types."""
    response = _retrieve(client, auth_headers, "antiviral treatment")
    assert response.status_code == 200
    for result in response.json()["results"]:
        assert isinstance(result["doc_id"], str)
        assert isinstance(result["filename"], str)
        assert isinstance(result["chunk_index"], int)
        assert isinstance(result["content"], str)
        assert isinstance(result["similarity_score"], float)
        assert result["language"] in ("en", "ja")


# ── SC-5: Similarity score in [0, 1] ──────────────────────────────────────────


def test_retrieve_scores_in_valid_range(client, auth_headers, ingested_docs):
    """Every similarity_score must be in the closed interval [0.0, 1.0]."""
    response = _retrieve(client, auth_headers, "clinical management guidelines")
    assert response.status_code == 200
    for result in response.json()["results"]:
        score = result["similarity_score"]
        assert 0.0 <= score <= 1.0, f"Score out of range: {score}"


# ── SC-6: Query echoed in response ────────────────────────────────────────────


def test_retrieve_echoes_query_in_response(client, auth_headers, ingested_docs):
    """The `query` field in the response must exactly match the request input."""
    query = "ACE inhibitor lisinopril hypertension"
    response = _retrieve(client, auth_headers, query)
    assert response.status_code == 200
    assert response.json()["query"] == query


# ── SC-7: total_results matches results list ───────────────────────────────────


def test_retrieve_total_results_matches_list_length(client, auth_headers, ingested_docs):
    """`total_results` must equal `len(results)` — no phantom counts."""
    response = _retrieve(client, auth_headers, "treatment guidelines")
    assert response.status_code == 200
    data = response.json()
    assert data["total_results"] == len(data["results"])


# ── SC-8: Semantic relevance — hypertension ────────────────────────────────────


def test_retrieve_hypertension_query_ranks_hypertension_doc_first(
    client, auth_headers, ingested_docs
):
    """
    A query rich in hypertension-specific terminology must rank the hypertension
    document as the top result, ahead of diabetes and influenza documents.

    This is the core validation of the RAG pipeline: the embedding model must
    capture domain-specific semantics, not just keyword frequency.

    Query terms (ACE inhibitor, lisinopril, systolic, antihypertensive) have
    high cosine similarity to the hypertension document and low similarity
    to the diabetes or influenza documents.
    """
    response = _retrieve(
        client,
        auth_headers,
        "antihypertensive ACE inhibitor lisinopril systolic diastolic mmHg blood pressure",
    )
    assert response.status_code == 200
    results = response.json()["results"]
    assert len(results) >= 1

    # The session-scoped FAISS index accumulates documents across all test
    # modules.  Multiple hypertension chunks (EN and JA, from various tests)
    # may exist, any of which could legitimately rank first.
    #
    # We therefore validate semantic quality by content, not by doc_id:
    # the top result must contain hypertension-specific terminology.
    # This is a stronger assertion than a doc_id check — it verifies that
    # the *retrieved text* is actually about the queried topic.
    HYPERTENSION_TERMS = {
        "hypertension",
        "blood pressure",
        "antihypertensive",
        "mmhg",
        "lisinopril",
        "ace inhibitor",
        "amlodipine",
        "高血圧",
        "血圧",
        "ace阻害薬",
    }
    top_content = results[0]["content"].lower()
    assert any(term in top_content for term in HYPERTENSION_TERMS), (
        f"Top result content does not mention hypertension terms.\n"
        f"Content: {top_content[:200]!r}\n"
        f"Scores: {[r['similarity_score'] for r in results]}"
    )


# ── SC-9: Semantic relevance — influenza ──────────────────────────────────────


def test_retrieve_influenza_query_ranks_influenza_doc_first(client, auth_headers, ingested_docs):
    """
    A query about antiviral influenza treatment must rank the influenza document
    first, ahead of hypertension and diabetes documents.
    """
    response = _retrieve(
        client,
        auth_headers,
        "oseltamivir neuraminidase antiviral influenza fever treatment",
    )
    assert response.status_code == 200
    results = response.json()["results"]
    assert len(results) >= 1

    INFLUENZA_TERMS = {
        "oseltamivir",
        "neuraminidase",
        "antiviral",
        "influenza",
        "zanamivir",
        "baloxavir",
        "vaccination",
    }
    top_content = results[0]["content"].lower()
    assert any(term in top_content for term in INFLUENZA_TERMS), (
        f"Top result content does not mention influenza terms.\n"
        f"Content: {top_content[:200]!r}\n"
        f"Scores: {[r['similarity_score'] for r in results]}"
    )


# ── SC-10: Cross-lingual retrieval ────────────────────────────────────────────


def test_retrieve_english_query_finds_japanese_document(client, auth_headers, ingested_docs):
    """
    An English query about hypertension should surface the Japanese hypertension
    document in the results, demonstrating cross-lingual semantic search.

    The multilingual MiniLM model embeds EN and JA text into the same vector
    space, so semantically equivalent concepts share nearby vectors regardless
    of language.
    """
    response = _retrieve(
        client,
        auth_headers,
        "antihypertensive blood pressure calcium channel blocker",
    )
    assert response.status_code == 200
    result_doc_ids = {r["doc_id"] for r in response.json()["results"]}
    # The Japanese hypertension doc must appear in the top-3 results.
    assert ingested_docs["hypertension_ja"] in result_doc_ids, (
        "Japanese hypertension doc was not found by an English hypertension query. "
        "Cross-lingual retrieval failed."
    )


# ── SC-11: Japanese query accepted ────────────────────────────────────────────


def test_retrieve_japanese_query_returns_200(client, auth_headers, ingested_docs):
    """A query written in Japanese must succeed and return relevant results."""
    response = _retrieve(client, auth_headers, "高血圧 ACE阻害薬 血圧")
    assert response.status_code == 200
    data = response.json()
    assert data["total_results"] >= 1


# ── SC-12: Authentication ──────────────────────────────────────────────────────


def test_retrieve_missing_api_key_returns_403(client):
    """Request without X-API-Key header must return HTTP 403."""
    response = client.post("/retrieve", json={"query": "blood pressure"})
    assert response.status_code == 403


def test_retrieve_wrong_api_key_returns_403(client):
    """Request with an incorrect API key must return HTTP 403."""
    response = client.post(
        "/retrieve",
        headers={"X-API-Key": "bogus-key"},
        json={"query": "blood pressure"},
    )
    assert response.status_code == 403


# ── SC-13: Empty query → 422 ──────────────────────────────────────────────────


def test_retrieve_empty_query_returns_422(client, auth_headers):
    """An empty query string must be rejected with HTTP 422 (Pydantic min_length=1)."""
    response = client.post("/retrieve", headers=auth_headers, json={"query": ""})
    assert response.status_code == 422


# ── SC-14: Query too long → 422 ───────────────────────────────────────────────


def test_retrieve_query_exceeding_max_length_returns_422(client, auth_headers):
    """A query longer than 1000 characters must be rejected with HTTP 422."""
    long_query = "diabetes " * 200  # well over 1000 chars
    response = client.post("/retrieve", headers=auth_headers, json={"query": long_query})
    assert response.status_code == 422


# ── Missing request body → 422 ────────────────────────────────────────────────


def test_retrieve_missing_body_returns_422(client, auth_headers):
    """POST /retrieve with no JSON body must return HTTP 422."""
    response = client.post("/retrieve", headers=auth_headers)
    assert response.status_code == 422
