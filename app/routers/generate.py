import asyncio
import logging

from fastapi import APIRouter, Depends, HTTPException, status

from app.config import get_settings
from app.dependencies import verify_api_key
from app.models.schemas import GenerateRequest, GenerateResponse, Language, RetrievedDocument
from app.services.embedding import get_embedding_service
from app.services.generator import get_generator_service
from app.services.vector_store import get_vector_store

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/generate", tags=["Generation"])


@router.post(
    "",
    response_model=GenerateResponse,
    summary="Generate a clinical answer",
    description=(
        "Retrieve the most relevant document chunks and synthesise them into a "
        "structured clinical answer.  Uses the Gemini API when GEMINI_API_KEY is "
        "configured; falls back to a clearly-labelled mock response otherwise.  "
        "Set output_language to 'en' or 'ja' to force a specific output language; "
        "defaults to mirroring the query language."
    ),
)
async def generate_answer(
    request: GenerateRequest,
    _api_key: str = Depends(verify_api_key),
) -> GenerateResponse:
    settings = get_settings()
    embedding_svc = get_embedding_service()
    vector_store = get_vector_store(dimension=embedding_svc.dimension)

    if vector_store.total_vectors == 0:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="The knowledge base is empty. Please ingest documents first.",
        )

    query_vector = await asyncio.to_thread(embedding_svc.encode_single, request.query)
    raw_results = vector_store.search(query_vector=query_vector, top_k=settings.top_k)

    retrieved_docs = [
        RetrievedDocument(
            doc_id=r["doc_id"],
            filename=r["filename"],
            chunk_index=r["chunk_index"],
            content=r["content"],
            similarity_score=r["similarity_score"],
            language=Language(r["language"]),
        )
        for r in raw_results
    ]

    generator = get_generator_service()
    response = generator.generate(
        query=request.query,
        retrieved_docs=retrieved_docs,
        output_language=request.output_language,
    )

    logger.info(
        "Generated answer for query: %.60s... | output_language=%s",
        request.query,
        response.output_language,
    )

    return response
