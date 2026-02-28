"""
tests/test_generate.py
───────────────────────
Integration tests for POST /generate.

Success criteria validated:
  [SC-1]  HTTP 200 returned with a non-empty answer.
  [SC-2]  output_language defaults to the detected query language.
  [SC-3]  English query → output_language = "en" (no translation).
  [SC-4]  Japanese query → output_language = "ja".
  [SC-5]  Explicit output_language="en" forces English output.
  [SC-6]  Explicit output_language="ja" routes through translator.
  [SC-7]  MockTranslator output is verifiable via [MOCK:JA] tag.
  [SC-8]  `query` field in response echoes the input exactly.
  [SC-9]  `sources` list is non-empty and contains the right fields.
  [SC-10] `model_note` field is present in the response.
  [SC-11] Sources have all required sub-fields.
  [SC-12] HTTP 403 for missing / wrong API key.
  [SC-13] HTTP 422 for empty query string.
  [SC-14] HTTP 422 for query > 1000 chars.
  [SC-15] HTTP 422 for invalid output_language value.
"""

import io

# ── Helpers ────────────────────────────────────────────────────────────────────


def _ingest(client, auth_headers, text: str, filename: str) -> None:
    resp = client.post(
        "/ingest",
        headers=auth_headers,
        files={"file": (filename, io.BytesIO(text.encode("utf-8")), "text/plain")},
    )
    assert resp.status_code == 201, f"Setup ingest failed: {resp.text}"


def _generate(client, auth_headers, query: str, output_language: str | None = None):
    body = {"query": query}
    if output_language is not None:
        body["output_language"] = output_language
    return client.post("/generate", headers=auth_headers, json=body)


# ── SC-1: Happy path ───────────────────────────────────────────────────────────


def test_generate_returns_200_with_answer(client, auth_headers, ingested_docs):
    """POST /generate returns HTTP 200 with a non-empty answer string."""
    response = _generate(client, auth_headers, "What is the recommended blood pressure target?")
    assert response.status_code == 200
    data = response.json()
    assert len(data["answer"]) > 0


# ── SC-2 / SC-3: Default language mirrors English query ───────────────────────


def test_generate_english_query_defaults_to_english_output(client, auth_headers, ingested_docs):
    """
    When output_language is omitted, an English query must produce English output.

    This validates the language-mirror behaviour in GeneratorService.generate():
    detect query language → use as output language when not explicitly set.
    """
    response = _generate(client, auth_headers, "What are the first-line antihypertensive drugs?")
    assert response.status_code == 200
    data = response.json()
    assert data["output_language"] == "en"
    # English output goes through no translation; MockTranslator tag must not appear.
    assert "[MOCK:" not in data["answer"]


# ── SC-4: Japanese query auto-detected ────────────────────────────────────────


def test_generate_japanese_query_defaults_to_japanese_output(client, auth_headers, ingested_docs):
    """
    When output_language is omitted and the query is Japanese, the response
    language must be 'ja' and the answer must contain the MockTranslator tag.
    """
    # The Japanese text is long enough for reliable langdetect detection.
    ja_query = "高血圧の第一選択薬は何ですか?カルシウム拮抗薬について教えてください。"
    response = _generate(client, auth_headers, ja_query)
    assert response.status_code == 200
    data = response.json()
    assert data["output_language"] == "ja"
    assert "[MOCK:JA]" in data["answer"]


# ── SC-5: Explicit output_language="en" skips translation ─────────────────────


def test_generate_explicit_en_skips_mock_translation(client, auth_headers, ingested_docs):
    """Forcing output_language='en' must produce output without the mock translator tag."""
    response = _generate(
        client,
        auth_headers,
        "Describe lifestyle modifications for hypertension.",
        output_language="en",
    )
    assert response.status_code == 200
    data = response.json()
    assert data["output_language"] == "en"
    assert "[MOCK:" not in data["answer"]


# ── SC-6 / SC-7: Explicit output_language="ja" routes through translator ──────


def test_generate_explicit_ja_uses_translator(client, auth_headers, ingested_docs):
    """
    Forcing output_language='ja' on an English query must route through the
    translator.  The MockTranslator prepends [MOCK:JA] so we can verify
    the routing path without a real translation service.
    """
    response = _generate(
        client,
        auth_headers,
        "What medications are used for resistant hypertension?",
        output_language="ja",
    )
    assert response.status_code == 200
    data = response.json()
    assert data["output_language"] == "ja"
    assert "[MOCK:JA]" in data["answer"], (
        "Expected MockTranslator prefix in Japanese output. "
        "Translation routing may not be working."
    )


# ── SC-8: Query echoed in response ────────────────────────────────────────────


def test_generate_echoes_query_in_response(client, auth_headers, ingested_docs):
    """The `query` field in the response must exactly match the input query."""
    query = "What is oseltamivir used for in influenza treatment?"
    response = _generate(client, auth_headers, query)
    assert response.status_code == 200
    assert response.json()["query"] == query


# ── SC-9: Sources list is non-empty ───────────────────────────────────────────


def test_generate_response_has_non_empty_sources(client, auth_headers, ingested_docs):
    """The `sources` list must contain at least one retrieved document."""
    response = _generate(client, auth_headers, "antiviral treatment influenza oseltamivir")
    assert response.status_code == 200
    sources = response.json()["sources"]
    assert isinstance(sources, list)
    assert len(sources) >= 1, "Sources list is empty; RAG retrieval did not return results."


# ── SC-10: model_note present ─────────────────────────────────────────────────


def test_generate_response_has_model_note(client, auth_headers, ingested_docs):
    """
    The `model_note` field must be present to clearly label mock output.

    This is a safety requirement: in a healthcare context, generated text
    must be explicitly labelled as mock/non-clinical to prevent misuse.
    """
    response = _generate(client, auth_headers, "blood pressure medication")
    assert response.status_code == 200
    data = response.json()
    assert "model_note" in data
    assert len(data["model_note"]) > 0, "model_note must be a non-empty string."


# ── SC-11: Sources have all required sub-fields ───────────────────────────────


def test_generate_sources_have_all_required_fields(client, auth_headers, ingested_docs):
    """
    Each source document in the response must include all required fields.
    These are the same fields as the /retrieve endpoint result schema.
    """
    response = _generate(client, auth_headers, "hypertension treatment guidelines")
    assert response.status_code == 200
    required_source_fields = {
        "doc_id",
        "filename",
        "chunk_index",
        "content",
        "similarity_score",
        "language",
    }
    for source in response.json()["sources"]:
        missing = required_source_fields - set(source.keys())
        assert not missing, f"Source missing fields: {missing}"
        assert 0.0 <= source["similarity_score"] <= 1.0
        assert source["language"] in ("en", "ja")


def test_generate_sources_ordered_by_relevance(client, auth_headers, ingested_docs):
    """Sources must be ordered by descending similarity_score (most relevant first)."""
    response = _generate(client, auth_headers, "ACE inhibitor lisinopril antihypertensive")
    assert response.status_code == 200
    scores = [s["similarity_score"] for s in response.json()["sources"]]
    assert scores == sorted(
        scores, reverse=True
    ), f"Sources are not sorted by descending relevance: {scores}"


# ── SC-12: Authentication ──────────────────────────────────────────────────────


def test_generate_missing_api_key_returns_403(client):
    """Request without X-API-Key must be rejected with HTTP 403."""
    response = client.post("/generate", json={"query": "blood pressure"})
    assert response.status_code == 403


def test_generate_wrong_api_key_returns_403(client):
    """Request with a wrong API key must be rejected with HTTP 403."""
    response = client.post(
        "/generate",
        headers={"X-API-Key": "wrong-key"},
        json={"query": "blood pressure"},
    )
    assert response.status_code == 403


def test_generate_auth_error_response_is_json(client):
    """403 response body must be JSON, not plain text."""
    response = client.post("/generate", json={"query": "test"})
    assert response.headers["content-type"].startswith("application/json")
    assert "detail" in response.json()


# ── SC-13: Empty query → 422 ──────────────────────────────────────────────────


def test_generate_empty_query_returns_422(client, auth_headers):
    """An empty query string must be rejected with HTTP 422."""
    response = client.post("/generate", headers=auth_headers, json={"query": ""})
    assert response.status_code == 422


# ── SC-14: Query too long → 422 ───────────────────────────────────────────────


def test_generate_query_exceeding_max_length_returns_422(client, auth_headers):
    """A query longer than 1000 characters must be rejected with HTTP 422."""
    long_query = "treatment " * 200  # ~2000 chars
    response = client.post("/generate", headers=auth_headers, json={"query": long_query})
    assert response.status_code == 422


# ── SC-15: Invalid output_language → 422 ─────────────────────────────────────


def test_generate_invalid_language_code_returns_422(client, auth_headers):
    """An unsupported output_language value ('fr', 'de', etc.) must return 422."""
    response = client.post(
        "/generate",
        headers=auth_headers,
        json={"query": "influenza treatment", "output_language": "fr"},
    )
    assert response.status_code == 422


def test_generate_invalid_language_code_de_returns_422(client, auth_headers):
    """Same check for another unsupported language code."""
    response = client.post(
        "/generate",
        headers=auth_headers,
        json={"query": "some query", "output_language": "de"},
    )
    assert response.status_code == 422
