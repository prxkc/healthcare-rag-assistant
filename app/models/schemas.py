from enum import Enum
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field


class Language(str, Enum):
    EN = "en"
    JA = "ja"


class IngestResponse(BaseModel):
    doc_id: Annotated[
        str, Field(description="Unique identifier assigned to the ingested document.")
    ]
    filename: Annotated[str, Field(description="Original filename of the uploaded document.")]
    detected_language: Annotated[
        Language,
        Field(description="Auto-detected language of the document content."),
    ]
    chunk_count: Annotated[
        int,
        Field(description="Number of text chunks stored in the vector index.", ge=1),
    ]
    message: str = "Document ingested successfully."


class RetrieveRequest(BaseModel):
    query: Annotated[
        str,
        Field(
            description="The search query in English or Japanese.",
            min_length=1,
            max_length=1000,
        ),
    ]


class RetrievedDocument(BaseModel):
    doc_id: Annotated[str, Field(description="Unique document identifier.")]
    filename: Annotated[str, Field(description="Source filename.")]
    chunk_index: Annotated[int, Field(description="Which chunk of the source document this is.")]
    content: Annotated[str, Field(description="The text content of this chunk.")]
    similarity_score: Annotated[
        float,
        Field(
            description="Cosine similarity score in [0, 1]. Higher = more relevant.",
            ge=0.0,
            le=1.0,
        ),
    ]
    language: Annotated[Language, Field(description="Detected language of this chunk.")]


class RetrieveResponse(BaseModel):
    query: str
    results: list[RetrievedDocument]
    total_results: int


class GenerateRequest(BaseModel):
    query: Annotated[
        str,
        Field(
            description="The clinical question in English or Japanese.",
            min_length=1,
            max_length=1000,
        ),
    ]
    output_language: Annotated[
        Language | None,
        Field(
            default=None,
            description=(
                "Force the response into a specific language. "
                "If omitted, the response mirrors the query language."
            ),
        ),
    ] = None


class GenerateResponse(BaseModel):
    # Pydantic reserves the `model_` prefix; override to allow the `model_note` field.
    model_config = ConfigDict(protected_namespaces=())

    query: str
    answer: Annotated[str, Field(description="Generated clinical answer.")]
    output_language: Annotated[Language, Field(description="Language of the answer.")]
    sources: Annotated[
        list[RetrievedDocument],
        Field(description="Top-K source chunks used to generate the answer."),
    ]
    model_note: str = ""
