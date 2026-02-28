import asyncio
import logging

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status

from app.dependencies import verify_api_key
from app.models.schemas import IngestResponse, Language
from app.services.embedding import get_embedding_service
from app.services.language import get_language_detector
from app.services.vector_store import get_vector_store
from app.utils.helpers import chunk_text, generate_doc_id, sanitise_filename

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/ingest", tags=["Ingestion"])


@router.post(
    "",
    response_model=IngestResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Ingest a document",
    description=(
        "Upload a .txt file in English or Japanese. The service auto-detects "
        "the language, chunks the text, generates multilingual embeddings, and "
        "stores them in the FAISS vector index."
    ),
)
async def ingest_document(
    file: UploadFile = File(..., description="A plain-text (.txt) document to ingest."),
    _api_key: str = Depends(verify_api_key),
) -> IngestResponse:
    safe_filename = sanitise_filename(file.filename or "upload.txt")

    if not safe_filename.lower().endswith(".txt"):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Only .txt files are accepted. Please convert your document first.",
        )

    raw_bytes = await file.read()
    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        text = raw_bytes.decode("utf-8", errors="replace")
        logger.warning("File %s had non-UTF-8 bytes; replaced with placeholders.", safe_filename)

    if not text.strip():
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="The uploaded file is empty.",
        )

    detector = get_language_detector()
    detected_lang = detector.detect(text)
    logger.info("Detected language for %s: %s", safe_filename, detected_lang)

    chunks = chunk_text(text, chunk_size=512, overlap=50)
    if not chunks:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Could not extract any text chunks from the uploaded file.",
        )

    # Offload to a thread so the async event loop is not blocked during CPU-bound inference.
    embedding_svc = get_embedding_service()
    vectors = await asyncio.to_thread(embedding_svc.encode, chunks)

    doc_id = generate_doc_id()
    vector_store = get_vector_store(dimension=embedding_svc.dimension)
    vector_store.add(
        vectors=vectors,
        doc_id=doc_id,
        filename=safe_filename,
        chunks=chunks,
        language=detected_lang,
    )

    logger.info(
        "Ingested doc_id=%s, filename=%s, language=%s, chunks=%d",
        doc_id,
        safe_filename,
        detected_lang,
        len(chunks),
    )

    return IngestResponse(
        doc_id=doc_id,
        filename=safe_filename,
        detected_language=Language(detected_lang),
        chunk_count=len(chunks),
    )
