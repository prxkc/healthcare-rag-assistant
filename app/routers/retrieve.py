import asyncio
import logging

from fastapi import APIRouter, Depends, HTTPException, status

from app.config import get_settings
from app.dependencies import verify_api_key
from app.models.schemas import Language, RetrievedDocument, RetrieveRequest, RetrieveResponse
from app.services.embedding import get_embedding_service
from app.services.vector_store import get_vector_store

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/retrieve", tags=["Retrieval"])


@router.post(
    "",
    response_model=RetrieveResponse,
    summary="Retrieve relevant documents",
    description=(
        "Embed the query and return the top-3 most semantically similar "
        "document chunks from the FAISS index, along with cosine similarity scores."
    ),
)
async def retrieve_documents(
    request: RetrieveRequest,
    _api_key: str = Depends(verify_api_key),
) -> RetrieveResponse:
    settings = get_settings()
    embedding_svc = get_embedding_service()

    query_vector = await asyncio.to_thread(embedding_svc.encode_single, request.query)

    vector_store = get_vector_store(dimension=embedding_svc.dimension)

    if vector_store.total_vectors == 0:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="The knowledge base is empty. Please ingest documents first.",
        )

    raw_results = vector_store.search(query_vector=query_vector, top_k=settings.top_k)

    results = [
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

    logger.info("Retrieved %d results for query: %.60s...", len(results), request.query)

    return RetrieveResponse(
        query=request.query,
        results=results,
        total_results=len(results),
    )
