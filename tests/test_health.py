"""
tests/test_health.py
─────────────────────
Tests for the /health endpoint and global middleware behaviour.

Success criteria validated:
  [SC-1]  GET /health returns HTTP 200 without any authentication.
  [SC-2]  GET /health returns a JSON body with status="ok".
  [SC-3]  GET /health response includes the X-Request-ID header (middleware).
  [SC-4]  Every authenticated response also carries X-Request-ID.
  [SC-5]  An unknown route returns HTTP 404 (not 500).
  [SC-6]  The 404 response body is JSON (not plain text).
  [SC-7]  Using the wrong HTTP method returns HTTP 405 (not 500).
  [SC-8]  POST /ingest with GET method returns 405 (not 500).
"""


# ── SC-1 / SC-2: Health check basics ─────────────────────────────────────────


def test_health_returns_200(client):
    """GET /health must return HTTP 200 without any API key."""
    response = client.get("/health")
    assert response.status_code == 200


def test_health_does_not_require_auth(client):
    """
    GET /health must succeed with no X-API-Key header.

    This is critical for Docker HEALTHCHECK and Kubernetes liveness probes,
    which cannot carry API credentials.  The endpoint is intentionally kept
    outside the auth dependency.
    """
    response = client.get("/health", headers={})  # explicitly no auth header
    assert response.status_code == 200


def test_health_response_body_is_json(client):
    """GET /health must return a JSON response."""
    response = client.get("/health")
    assert response.headers["content-type"].startswith("application/json")


def test_health_response_contains_status_ok(client):
    """GET /health must include {"status": "ok"} in the response body."""
    data = client.get("/health").json()
    assert data.get("status") == "ok"


def test_health_response_contains_service_name(client):
    """GET /health response should identify the service."""
    data = client.get("/health").json()
    assert "service" in data
    assert len(data["service"]) > 0


# ── SC-3: X-Request-ID on /health ────────────────────────────────────────────


def test_health_response_has_request_id_header(client):
    """
    The log_requests middleware must inject X-Request-ID into every response.

    This header allows API callers to correlate a specific request with server-
    side logs without needing to parse timestamps.
    """
    response = client.get("/health")
    assert (
        "x-request-id" in response.headers
    ), "Missing X-Request-ID header — request logging middleware may not be registered."
    request_id = response.headers["x-request-id"]
    assert len(request_id) > 0


def test_request_id_is_different_per_request(client):
    """
    Each request must receive a unique X-Request-ID (generated per request,
    not a static value).
    """
    r1 = client.get("/health")
    r2 = client.get("/health")
    assert (
        r1.headers["x-request-id"] != r2.headers["x-request-id"]
    ), "X-Request-ID must be unique per request — using a UUID per call."


# ── SC-4: X-Request-ID on authenticated endpoints ─────────────────────────────


def test_authenticated_endpoint_also_has_request_id(client, auth_headers):
    """X-Request-ID must be present on authenticated endpoint responses too."""
    response = client.post(
        "/retrieve",
        headers=auth_headers,
        json={"query": "blood pressure"},
    )
    # Even if the response is 404 (empty index), the header must be there.
    assert "x-request-id" in response.headers


# ── SC-5 / SC-6: Unknown route returns JSON 404 ───────────────────────────────


def test_unknown_route_returns_404(client):
    """GET /nonexistent-endpoint must return HTTP 404 (not 500)."""
    response = client.get("/nonexistent-endpoint")
    assert response.status_code == 404


def test_unknown_route_response_is_json(client):
    """404 response must be JSON, not Starlette's plain-text fallback."""
    response = client.get("/this-does-not-exist")
    assert response.headers["content-type"].startswith("application/json")


# ── SC-7 / SC-8: Wrong HTTP method returns 405 ────────────────────────────────


def test_get_on_ingest_endpoint_returns_405(client, auth_headers):
    """
    GET /ingest must return HTTP 405 Method Not Allowed (not 500 or 404).

    FastAPI registers routes per-method; hitting a valid path with the wrong
    verb should produce a clear 405, not an obscure server error.
    """
    response = client.get("/ingest", headers=auth_headers)
    assert response.status_code == 405


def test_get_on_retrieve_endpoint_returns_405(client, auth_headers):
    """GET /retrieve must return HTTP 405."""
    response = client.get("/retrieve", headers=auth_headers)
    assert response.status_code == 405


def test_get_on_generate_endpoint_returns_405(client, auth_headers):
    """GET /generate must return HTTP 405."""
    response = client.get("/generate", headers=auth_headers)
    assert response.status_code == 405
