"""
tests/conftest.py
──────────────────
Shared pytest fixtures for all test modules.

Architecture decisions:
- Session-scoped TestClient: the embedding model takes ~5 s to load; loading
  it once per session (not per test) makes the suite practical to run locally.
- FAISS index lives in a per-process tempdir: isolates test state from any
  existing data/ directory without requiring cleanup logic.
- `ingested_docs` is session-scoped: ingests three clinically distinct documents
  (hypertension EN, influenza EN, hypertension JA) once per session so that
  semantic relevance tests can reference known doc_ids without repeated ingestion.
- All realistic fixture texts are long enough for reliable langdetect results
  and varied enough to produce meaningful semantic differentiation.
"""

import io
import os
import tempfile

import pytest
from fastapi.testclient import TestClient

# ── Environment setup (must happen before the app module is imported) ─────────
os.environ.setdefault("API_KEY", "test-api-key-12345")
os.environ.setdefault("TRANSLATION_BACKEND", "mock")

_tmp = tempfile.mkdtemp()
os.environ.setdefault("FAISS_INDEX_PATH", f"{_tmp}/faiss.index")
os.environ.setdefault("FAISS_METADATA_PATH", f"{_tmp}/metadata.json")

# ── Realistic clinical fixture texts ─────────────────────────────────────────
# These are long enough for langdetect to work reliably (>100 words) and
# semantically distinct enough for the embedding model to separate them.

DIABETES_EN = (
    "Type 2 diabetes mellitus management guidelines recommend a target HbA1c of "
    "less than 7% for most non-pregnant adults with diabetes. First-line "
    "pharmacotherapy is metformin unless contraindicated by reduced eGFR or "
    "gastrointestinal intolerance. Lifestyle interventions including dietary "
    "modification and aerobic exercise are the foundation of glycaemic control. "
    "SGLT-2 inhibitors and GLP-1 receptor agonists are recommended as add-on "
    "therapy for patients with established cardiovascular disease or at high "
    "cardiovascular risk. Insulin therapy should be initiated when oral agents "
    "fail to achieve glycaemic targets. Blood glucose self-monitoring is advised "
    "for patients on insulin. Annual screening for diabetic nephropathy, "
    "retinopathy, and neuropathy is recommended for all patients."
)

HYPERTENSION_EN = (
    "Hypertension management guidelines specify a blood pressure target of below "
    "130/80 mmHg for adults aged 18 to 65 with established cardiovascular risk. "
    "First-line antihypertensive medications include ACE inhibitors such as "
    "lisinopril and ramipril, angiotensin-receptor blockers, thiazide diuretics, "
    "and calcium channel blockers such as amlodipine. Beta-blockers including "
    "metoprolol are reserved for patients with co-existing heart failure or "
    "post-myocardial infarction status. Resistant hypertension, defined as blood "
    "pressure above goal despite three antihypertensive agents, may require "
    "aldosterone antagonists such as spironolactone as a fourth-line agent. "
    "Ambulatory blood pressure monitoring is preferred over office measurement "
    "for diagnosis. Lifestyle modifications including sodium restriction, aerobic "
    "exercise, and smoking cessation are recommended alongside pharmacotherapy."
)

INFLUENZA_EN = (
    "Influenza treatment guidelines recommend antiviral therapy with oseltamivir "
    "for all hospitalised patients and outpatients at high risk of complications. "
    "Oseltamivir, a neuraminidase inhibitor, reduces the duration of influenza "
    "illness by approximately one day when initiated within 48 hours of symptom "
    "onset. Fever, myalgia, and cough are the cardinal symptoms of influenza A "
    "and B infection. Zanamivir is an alternative neuraminidase inhibitor "
    "delivered by inhalation. Annual influenza vaccination is the most effective "
    "preventive measure and is recommended for all individuals aged six months "
    "and older. Baloxavir marboxil, a cap-dependent endonuclease inhibitor, "
    "provides a single-dose oral treatment option for uncomplicated influenza "
    "in adults and adolescents. Isolation precautions should be observed to "
    "prevent nosocomial transmission in healthcare settings."
)

# Longer Japanese text for reliable ja detection — repeated core paragraph.
HYPERTENSION_JA = (
    "高血圧の管理ガイドラインでは、心血管リスクを有する成人において、血圧の目標値を"
    "130/80 mmHg未満と定めています。第一選択薬にはリシノプリルやラミプリルなどの"
    "ACE阻害薬、アンジオテンシン受容体拮抗薬、サイアザイド系利尿薬、アムロジピンなどの"
    "カルシウム拮抗薬が含まれます。心不全または心筋梗塞後の患者には、メトプロロールなどの"
    "β遮断薬が使用されます。治療抵抗性高血圧には、スピロノラクトンなどの"
    "アルドステロン拮抗薬が第四選択薬として推奨されます。"
    "高血圧の管理ガイドラインでは、心血管リスクを有する成人において、血圧の目標値を"
    "130/80 mmHg未満と定めています。第一選択薬にはリシノプリルやラミプリルなどの"
    "ACE阻害薬、アンジオテンシン受容体拮抗薬、サイアザイド系利尿薬、アムロジピンなどの"
    "カルシウム拮抗薬が含まれます。"
)


# ── Session-scoped helpers ─────────────────────────────────────────────────────


def _do_ingest(client: TestClient, text: str, filename: str) -> dict:
    """Low-level ingest helper used by session fixtures (before auth_headers fixture exists)."""
    key = os.environ["API_KEY"]
    resp = client.post(
        "/ingest",
        headers={"X-API-Key": key},
        files={"file": (filename, io.BytesIO(text.encode("utf-8")), "text/plain")},
    )
    assert resp.status_code == 201, f"Setup ingest failed: {resp.text}"
    return resp.json()


# ── Core fixtures ─────────────────────────────────────────────────────────────


@pytest.fixture(scope="session")
def client():
    """
    Session-scoped TestClient.

    Shares one embedding model load and one FAISS index across the entire test
    session.  The cost of a small amount of shared state is far outweighed by
    not reloading 120 MB of model weights for every test.
    """
    from app.main import create_app

    app = create_app()
    with TestClient(app) as c:
        yield c


@pytest.fixture
def auth_headers() -> dict[str, str]:
    """Valid X-API-Key headers for authenticated requests."""
    return {"X-API-Key": os.environ["API_KEY"]}


@pytest.fixture(scope="session")
def ingested_docs(client: TestClient) -> dict[str, str]:
    """
    Session-scoped fixture: ingest three clinically distinct documents once
    and return a {name: doc_id} mapping.

    This allows semantic relevance tests to look up known doc_ids in FAISS
    results without re-ingesting on every test function.

    Documents are chosen to be maximally semantically distinct so the
    multilingual embedding model can clearly separate them:
    - hypertension_en  → antihypertensive drugs, ACE inhibitors, mmHg
    - influenza_en     → antiviral, oseltamivir, neuraminidase, fever
    - hypertension_ja  → 高血圧, ACE阻害薬 (same domain as hypertension_en but JA)
    """
    return {
        "hypertension_en": _do_ingest(client, HYPERTENSION_EN, "hypertension_en.txt")["doc_id"],
        "influenza_en": _do_ingest(client, INFLUENZA_EN, "influenza_en.txt")["doc_id"],
        "hypertension_ja": _do_ingest(client, HYPERTENSION_JA, "hypertension_ja.txt")["doc_id"],
    }


# ── Text fixtures ──────────────────────────────────────────────────────────────


@pytest.fixture
def sample_english_text() -> str:
    return DIABETES_EN


@pytest.fixture
def sample_japanese_text() -> str:
    return HYPERTENSION_JA


@pytest.fixture
def sample_hypertension_text() -> str:
    return HYPERTENSION_EN


@pytest.fixture
def sample_influenza_text() -> str:
    return INFLUENZA_EN
