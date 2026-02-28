# Manual Testing Guide

## Setup

### 1. Start the server

```bash
cd /mnt/c/assessments/acme-llm/healthcare-rag-assistant
source .venv/bin/activate
uvicorn app.main:app --reload
```

Wait for this line before sending requests:
```
INFO:     Application startup complete.
```

The server runs at **http://127.0.0.1:8000**

### 2. Export the API key (saves typing)

```bash
export KEY=<KEY>
```

---

## Health Check

```bash
curl -s http://127.0.0.1:8000/health | python3 -m json.tool
```

Expected:
```json
{
    "status": "ok",
    "service": "healthcare-rag-assistant"
}
```

---

## Ingest Documents

Run each command in a new terminal (keep the server running in the original).

### English documents

```bash
# Diabetes guidelines (English)
curl -s -X POST http://127.0.0.1:8000/ingest \
  -H "X-API-Key: $KEY" \
  -F "file=@diabetes.txt" | python3 -m json.tool

# Hypertension guidelines (English)
curl -s -X POST http://127.0.0.1:8000/ingest \
  -H "X-API-Key: $KEY" \
  -F "file=@hypertension.txt" | python3 -m json.tool

# Influenza / antiviral treatment (English)
curl -s -X POST http://127.0.0.1:8000/ingest \
  -H "X-API-Key: $KEY" \
  -F "file=@influenza.txt" | python3 -m json.tool

# Asthma management (English)
curl -s -X POST http://127.0.0.1:8000/ingest \
  -H "X-API-Key: $KEY" \
  -F "file=@asthma.txt" | python3 -m json.tool

# Heart failure (English)
curl -s -X POST http://127.0.0.1:8000/ingest \
  -H "X-API-Key: $KEY" \
  -F "file=@heart_failure.txt" | python3 -m json.tool
```

### Japanese documents

```bash
# Hypertension guidelines (Japanese)
curl -s -X POST http://127.0.0.1:8000/ingest \
  -H "X-API-Key: $KEY" \
  -F "file=@hypertension_ja.txt" | python3 -m json.tool

# Diabetes guidelines (Japanese)
curl -s -X POST http://127.0.0.1:8000/ingest \
  -H "X-API-Key: $KEY" \
  -F "file=@diabetes_ja.txt" | python3 -m json.tool
```

Each response looks like:
```json
{
    "doc_id": "3fa85f64-5717-4562-b3fc-2c963f66afa6",
    "filename": "diabetes.txt",
    "detected_language": "en",
    "chunk_count": 1,
    "message": "Document ingested successfully."
}
```

---

## Retrieve — Semantic Search

### Domain-specific queries (verify the right document ranks first)

```bash
# Should rank diabetes.txt first
curl -s -X POST http://127.0.0.1:8000/retrieve \
  -H "X-API-Key: $KEY" \
  -H "Content-Type: application/json" \
  -d '{"query": "HbA1c metformin SGLT-2 blood glucose diabetes"}' \
  | python3 -m json.tool

# Should rank hypertension.txt first
curl -s -X POST http://127.0.0.1:8000/retrieve \
  -H "X-API-Key: $KEY" \
  -H "Content-Type: application/json" \
  -d '{"query": "ACE inhibitor lisinopril systolic blood pressure antihypertensive"}' \
  | python3 -m json.tool

# Should rank influenza.txt first
curl -s -X POST http://127.0.0.1:8000/retrieve \
  -H "X-API-Key: $KEY" \
  -H "Content-Type: application/json" \
  -d '{"query": "oseltamivir neuraminidase antiviral influenza treatment"}' \
  | python3 -m json.tool

# Should rank asthma.txt first
curl -s -X POST http://127.0.0.1:8000/retrieve \
  -H "X-API-Key: $KEY" \
  -H "Content-Type: application/json" \
  -d '{"query": "inhaled corticosteroid salbutamol bronchospasm asthma"}' \
  | python3 -m json.tool

# Should rank heart_failure.txt first
curl -s -X POST http://127.0.0.1:8000/retrieve \
  -H "X-API-Key: $KEY" \
  -H "Content-Type: application/json" \
  -d '{"query": "ejection fraction sacubitril carvedilol heart failure HFrEF"}' \
  | python3 -m json.tool
```

### Cross-lingual queries (English query → Japanese document)

```bash
# English query that should surface the Japanese hypertension doc
curl -s -X POST http://127.0.0.1:8000/retrieve \
  -H "X-API-Key: $KEY" \
  -H "Content-Type: application/json" \
  -d '{"query": "blood pressure calcium channel blocker antihypertensive"}' \
  | python3 -m json.tool
```

Look for `"language": "ja"` and `"filename": "hypertension_ja.txt"` in the results.

### Japanese queries

```bash
# Query in Japanese — hypertension
curl -s -X POST http://127.0.0.1:8000/retrieve \
  -H "X-API-Key: $KEY" \
  -H "Content-Type: application/json" \
  -d '{"query": "高血圧 ACE阻害薬 血圧管理"}' \
  | python3 -m json.tool

# Query in Japanese — diabetes
curl -s -X POST http://127.0.0.1:8000/retrieve \
  -H "X-API-Key: $KEY" \
  -H "Content-Type: application/json" \
  -d '{"query": "糖尿病 メトホルミン HbA1c 血糖"}' \
  | python3 -m json.tool
```

### Your own custom queries

```bash
curl -s -X POST http://127.0.0.1:8000/retrieve \
  -H "X-API-Key: $KEY" \
  -H "Content-Type: application/json" \
  -d '{"query": "YOUR QUERY HERE"}' \
  | python3 -m json.tool
```

---

## Generate — Full RAG Pipeline

### English answer

```bash
curl -s -X POST http://127.0.0.1:8000/generate \
  -H "X-API-Key: $KEY" \
  -H "Content-Type: application/json" \
  -d '{"query": "What is the first-line treatment for type 2 diabetes?"}' \
  | python3 -m json.tool
```

### Force Japanese output

```bash
curl -s -X POST http://127.0.0.1:8000/generate \
  -H "X-API-Key: $KEY" \
  -H "Content-Type: application/json" \
  -d '{"query": "What is the blood pressure target for high-risk patients?", "output_language": "ja"}' \
  | python3 -m json.tool
```

### Japanese query → Japanese answer (auto-detected)

```bash
curl -s -X POST http://127.0.0.1:8000/generate \
  -H "X-API-Key: $KEY" \
  -H "Content-Type: application/json" \
  -d '{"query": "高血圧の第一選択薬は何ですか"}' \
  | python3 -m json.tool
```

### More custom queries

```bash
# Asthma
curl -s -X POST http://127.0.0.1:8000/generate \
  -H "X-API-Key: $KEY" \
  -H "Content-Type: application/json" \
  -d '{"query": "What rescue inhaler is used for acute asthma attacks?"}' \
  | python3 -m json.tool

# Heart failure
curl -s -X POST http://127.0.0.1:8000/generate \
  -H "X-API-Key: $KEY" \
  -H "Content-Type: application/json" \
  -d '{"query": "Which medications reduce mortality in heart failure with reduced ejection fraction?"}' \
  | python3 -m json.tool

# Influenza
curl -s -X POST http://127.0.0.1:8000/generate \
  -H "X-API-Key: $KEY" \
  -H "Content-Type: application/json" \
  -d '{"query": "How soon should antiviral treatment start after influenza symptoms begin?"}' \
  | python3 -m json.tool
```

---

## Error Cases (Confirm they behave correctly)

```bash
# Missing API key → 403
curl -s -o /dev/null -w "%{http_code}" -X POST http://127.0.0.1:8000/retrieve \
  -H "Content-Type: application/json" \
  -d '{"query": "diabetes"}'

# Wrong API key → 403
curl -s -o /dev/null -w "%{http_code}" -X POST http://127.0.0.1:8000/retrieve \
  -H "X-API-Key: wrong-key" \
  -H "Content-Type: application/json" \
  -d '{"query": "diabetes"}'

# Empty query → 422
curl -s -o /dev/null -w "%{http_code}" -X POST http://127.0.0.1:8000/retrieve \
  -H "X-API-Key: $KEY" \
  -H "Content-Type: application/json" \
  -d '{"query": ""}'

# Query too long → 422
curl -s -o /dev/null -w "%{http_code}" -X POST http://127.0.0.1:8000/retrieve \
  -H "X-API-Key: $KEY" \
  -H "Content-Type: application/json" \
  -d "{\"query\": \"$(python3 -c 'print("x" * 1001)')\"}"

# Non-txt file → 422
curl -s -X POST http://127.0.0.1:8000/ingest \
  -H "X-API-Key: $KEY" \
  -F "file=@requirements.txt;filename=report.pdf" | python3 -m json.tool
```

Expected HTTP codes: `403`, `403`, `422`, `422`, `422`

---

## Run the Automated Test Suite

```bash
# All 102 tests
pytest tests/ -v

# With coverage report
pytest tests/ -v --cov=app --cov-report=term-missing

# One file at a time
pytest tests/test_ingest.py -v
pytest tests/test_retrieve.py -v
pytest tests/test_generate.py -v
pytest tests/test_health.py -v
pytest tests/test_helpers.py -v
pytest tests/test_language.py -v
```

---

## Interactive API Docs

Open in browser while the server is running:

- Swagger UI: http://127.0.0.1:8000/docs
- ReDoc:       http://127.0.0.1:8000/redoc

Click the lock icon (🔒) in Swagger, enter the API key, then try any endpoint directly in the browser.

---

## What to Check in Responses

| Field | What to verify |
|---|---|
| `detected_language` | `"en"` for English files, `"ja"` for Japanese files |
| `chunk_count` | `> 1` only for large documents (the provided files are all single chunks) |
| `doc_id` | Unique UUID4 per upload — uploading the same file twice gives different IDs |
| `similarity_score` | Between `0.0` and `1.0`; the top result should always match the query topic |
| `total_results` | Equals `len(results)` — should be `3` after ingesting 3+ documents |
| `output_language` | Matches the requested language or the detected query language |
| `answer` | Contains `[MOCK:JA]` prefix when translating to Japanese |
