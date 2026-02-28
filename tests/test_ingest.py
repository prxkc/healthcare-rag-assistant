"""
tests/test_ingest.py
─────────────────────
Integration tests for POST /ingest.

Success criteria validated:
  [SC-1]  HTTP 201 returned on success with required response fields.
  [SC-2]  doc_id is a UUID4 (36 chars, 4 hyphens in correct positions).
  [SC-3]  filename is preserved in the response.
  [SC-4]  detected_language is "en" for English text.
  [SC-5]  detected_language is "ja" for Japanese text.
  [SC-6]  chunk_count reflects actual chunking (> 1 for large documents).
  [SC-7]  Uploading the same file twice produces two distinct doc_ids.
  [SC-8]  HTTP 403 for missing X-API-Key header.
  [SC-9]  HTTP 403 for wrong X-API-Key value.
  [SC-10] HTTP 422 for non-.txt file extension.
  [SC-11] HTTP 422 for empty file.
  [SC-12] HTTP 422 for whitespace-only content.
  [SC-13] Path traversal in filename is sanitised (not rejected, sanitised).
  [SC-14] The default success message is present.
"""

import io
import re

# ── Helpers ────────────────────────────────────────────────────────────────────


def _ingest(client, auth_headers, text: str, filename: str = "test.txt"):
    return client.post(
        "/ingest",
        headers=auth_headers,
        files={"file": (filename, io.BytesIO(text.encode("utf-8")), "text/plain")},
    )


def _is_uuid4(value: str) -> bool:
    """Validate UUID4 format: 8-4-4-4-12 hex chars, version bit = 4."""
    pattern = re.compile(
        r"^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$",
        re.IGNORECASE,
    )
    return bool(pattern.match(value))


# ── SC-1: Happy path — English document ───────────────────────────────────────


def test_ingest_english_returns_201(client, auth_headers, sample_english_text):
    """POST /ingest with a valid English .txt file returns HTTP 201."""
    response = _ingest(client, auth_headers, sample_english_text, "diabetes_guidelines.txt")
    assert response.status_code == 201


def test_ingest_english_response_fields(client, auth_headers, sample_english_text):
    """Response body contains all required fields with correct types."""
    response = _ingest(client, auth_headers, sample_english_text, "guidelines.txt")
    data = response.json()

    assert set(data.keys()) >= {"doc_id", "filename", "detected_language", "chunk_count", "message"}
    assert isinstance(data["doc_id"], str)
    assert isinstance(data["filename"], str)
    assert isinstance(data["chunk_count"], int)
    assert data["chunk_count"] >= 1


# ── SC-2: doc_id is a UUID4 ────────────────────────────────────────────────────


def test_ingest_doc_id_is_uuid4(client, auth_headers, sample_english_text):
    """doc_id must be a valid UUID4 string."""
    data = _ingest(client, auth_headers, sample_english_text, "uuid_test.txt").json()
    assert _is_uuid4(data["doc_id"]), f"Not a UUID4: {data['doc_id']}"


# ── SC-3: filename preserved ───────────────────────────────────────────────────


def test_ingest_filename_preserved(client, auth_headers, sample_english_text):
    """The original filename is echoed in the response."""
    data = _ingest(client, auth_headers, sample_english_text, "my_guideline.txt").json()
    assert data["filename"] == "my_guideline.txt"


# ── SC-4: English language detection ──────────────────────────────────────────


def test_ingest_detects_english(client, auth_headers, sample_english_text):
    """detected_language must be 'en' for English text."""
    data = _ingest(client, auth_headers, sample_english_text, "en.txt").json()
    assert data["detected_language"] == "en"


# ── SC-5: Japanese language detection ─────────────────────────────────────────


def test_ingest_detects_japanese(client, auth_headers, sample_japanese_text):
    """detected_language must be 'ja' for Japanese text."""
    data = _ingest(client, auth_headers, sample_japanese_text, "ja.txt").json()
    assert data["detected_language"] == "ja"


# ── SC-6: chunk_count > 1 for large documents ─────────────────────────────────


def test_ingest_large_document_produces_multiple_chunks(client, auth_headers, sample_english_text):
    """A document larger than the 512-word chunk window must produce > 1 chunks."""
    # Repeat the sample text to exceed the 512-word chunk boundary.
    large_text = (sample_english_text + " ") * 15  # ~1500 words → 3+ chunks
    data = _ingest(client, auth_headers, large_text, "large_doc.txt").json()
    assert (
        data["chunk_count"] > 1
    ), f"Expected multiple chunks for a large document, got {data['chunk_count']}"


# ── SC-7: Uploading same file twice → two different doc_ids ───────────────────


def test_ingest_same_file_twice_produces_different_doc_ids(
    client, auth_headers, sample_english_text
):
    """
    Uploading identical content twice must produce distinct doc_ids.

    Rationale: clinicians upload updated versions of guidelines over time;
    each upload must be independently retrievable (UUID4 not UUID5/content-hash).
    """
    data_1 = _ingest(client, auth_headers, sample_english_text, "dupe.txt").json()
    data_2 = _ingest(client, auth_headers, sample_english_text, "dupe.txt").json()

    assert (
        data_1["doc_id"] != data_2["doc_id"]
    ), "Two separate uploads of the same file must produce different doc_ids."


# ── SC-8: Missing API key → 403 ───────────────────────────────────────────────


def test_ingest_missing_api_key_returns_403(client, sample_english_text):
    """Request without X-API-Key header must be rejected with HTTP 403."""
    response = client.post(
        "/ingest",
        files={"file": ("test.txt", io.BytesIO(sample_english_text.encode()), "text/plain")},
    )
    assert response.status_code == 403


def test_ingest_missing_api_key_response_is_json(client, sample_english_text):
    """403 response body must be JSON (not plain text)."""
    response = client.post(
        "/ingest",
        files={"file": ("test.txt", io.BytesIO(sample_english_text.encode()), "text/plain")},
    )
    assert response.headers["content-type"].startswith("application/json")
    data = response.json()
    assert "detail" in data


# ── SC-9: Wrong API key → 403 ─────────────────────────────────────────────────


def test_ingest_wrong_api_key_returns_403(client, sample_english_text):
    """Request with an incorrect API key must be rejected with HTTP 403."""
    response = client.post(
        "/ingest",
        headers={"X-API-Key": "not-the-right-key"},
        files={"file": ("test.txt", io.BytesIO(sample_english_text.encode()), "text/plain")},
    )
    assert response.status_code == 403


# ── SC-10: Non-.txt file → 422 ────────────────────────────────────────────────


def test_ingest_pdf_file_rejected(client, auth_headers):
    """Uploading a .pdf file must return HTTP 422 with a helpful message."""
    response = client.post(
        "/ingest",
        headers=auth_headers,
        files={"file": ("report.pdf", io.BytesIO(b"%PDF-1.4 fake"), "application/pdf")},
    )
    assert response.status_code == 422
    assert "txt" in response.json()["detail"].lower()


def test_ingest_docx_file_rejected(client, auth_headers):
    """Uploading a .docx file must return HTTP 422."""
    response = client.post(
        "/ingest",
        headers=auth_headers,
        files={
            "file": ("report.docx", io.BytesIO(b"PK fake docx"), "application/vnd.openxmlformats")
        },
    )
    assert response.status_code == 422


# ── SC-11: Empty file → 422 ───────────────────────────────────────────────────


def test_ingest_empty_file_rejected(client, auth_headers):
    """Uploading a zero-byte .txt file must return HTTP 422."""
    response = client.post(
        "/ingest",
        headers=auth_headers,
        files={"file": ("empty.txt", io.BytesIO(b""), "text/plain")},
    )
    assert response.status_code == 422


# ── SC-12: Whitespace-only content → 422 ─────────────────────────────────────


def test_ingest_whitespace_only_file_rejected(client, auth_headers):
    """A file containing only spaces and newlines must return HTTP 422."""
    response = client.post(
        "/ingest",
        headers=auth_headers,
        files={"file": ("spaces.txt", io.BytesIO(b"   \n\n\t  "), "text/plain")},
    )
    assert response.status_code == 422


# ── SC-13: Path traversal in filename ─────────────────────────────────────────


def test_ingest_path_traversal_filename_is_sanitised(client, auth_headers, sample_english_text):
    """
    A filename with path traversal characters (../) must be accepted but
    sanitised — the dangerous component must not appear in the response.

    We sanitise rather than reject because an API client may legitimately
    send a filename with a directory component (e.g. from a multipart form
    that preserves the original file path).
    """
    response = _ingest(client, auth_headers, sample_english_text, "../../etc/passwd.txt")
    # The ingest should succeed (201) — we sanitise, not reject.
    assert response.status_code == 201
    returned_filename = response.json()["filename"]
    # Only the directory separator '/' poses a traversal risk; '.._.._etc_passwd.txt'
    # is a flat, safe filename.  Assert only that '/' is gone.
    assert "/" not in returned_filename


# ── SC-14: Success message field ──────────────────────────────────────────────


def test_ingest_response_has_success_message(client, auth_headers, sample_english_text):
    """Response must include a human-readable success message field."""
    data = _ingest(client, auth_headers, sample_english_text, "msg_test.txt").json()
    assert "message" in data
    assert len(data["message"]) > 0
