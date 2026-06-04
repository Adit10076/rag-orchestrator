import asyncio
import json
import logging
from enum import Enum

import httpx
import ollama
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from shared.kafka_utils import get_producer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)
logger = logging.getLogger(__name__)

app = FastAPI(title="RAG Orchestrator", version="1.0.0")

producer = get_producer()

ROUTING_MODELS = ("llama3", "mistral")
SYNTHESIS_MODELS = ("llama3", "mistral")
DOCUMENT_INGESTION_TOPIC = "document-ingestion"

SERVICE_URLS = {
    "vector": "http://vector-service:8001/retrieve",
    "vectorless": "http://vectorless-service:8002/retrieve",
    "graph": "http://graph-service:8003/retrieve",
}

CLASSIFICATION_PROMPT = """Classify the following user query into exactly one retrieval strategy:

- vector: semantic similarity search over embedded document chunks
- vectorless: keyword, BM25, or traditional full-text search
- graph: knowledge-graph traversal, entity-relationship, or linked-data queries

User query:
{query}

Choose the single best route."""

SYNTHESIS_SYSTEM_PROMPT = """You are the synthesis layer of a Hybrid RAG system.
Answer the user's question using only the retrieved context below.
Be concise, accurate, and cite facts from the context when possible.
If the context does not contain enough information, say so clearly.

Retrieved context:
{context}"""


class RouteTarget(str, Enum):
    VECTOR = "vector"
    VECTORLESS = "vectorless"
    GRAPH = "graph"


class RoutingDecision(BaseModel):
    route: RouteTarget = Field(
        ...,
        description="The retrieval microservice that should handle this query.",
    )


class IngestRequest(BaseModel):
    document_id: str
    content: str


class IngestResponse(BaseModel):
    status: str
    document_id: str


class QueryResponse(BaseModel):
    answer: str
    route: RouteTarget
    model_used: str


def _ollama_chat_with_fallback(
    models: tuple[str, ...],
    messages: list[dict[str, str]],
    *,
    format_schema: dict | None = None,
) -> tuple[dict, str]:
    last_error: Exception | None = None

    for model in models:
        try:
            kwargs: dict = {"model": model, "messages": messages}
            if format_schema is not None:
                kwargs["format"] = format_schema

            response = ollama.chat(**kwargs)
            logger.info("Ollama call succeeded with model=%s", model)
            return response, model
        except Exception as exc:
            last_error = exc
            logger.warning("Ollama model %s unavailable: %s", model, exc)

    raise HTTPException(
        status_code=503,
        detail=f"All Ollama models unavailable: {last_error}",
    )


def classify_query(user_query: str) -> RoutingDecision:
    messages = [
        {
            "role": "user",
            "content": CLASSIFICATION_PROMPT.format(query=user_query),
        }
    ]

    response, _ = _ollama_chat_with_fallback(
        ROUTING_MODELS,
        messages,
        format_schema=RoutingDecision.model_json_schema(),
    )

    decision = RoutingDecision.model_validate_json(response["message"]["content"])
    logger.info("Routing decision for query=%r -> %s", user_query, decision.route.value)
    return decision


def synthesize_answer(user_query: str, context: str) -> tuple[str, str]:
    messages = [
        {
            "role": "system",
            "content": SYNTHESIS_SYSTEM_PROMPT.format(context=context),
        },
        {"role": "user", "content": user_query},
    ]

    response, model = _ollama_chat_with_fallback(SYNTHESIS_MODELS, messages)
    answer = response["message"]["content"]
    return answer, model


def _extract_context(response: httpx.Response) -> str:
    content_type = response.headers.get("content-type", "")

    if "application/json" in content_type:
        payload = response.json()
        if isinstance(payload, str):
            return payload
        if isinstance(payload, dict):
            for key in ("context", "result", "data", "answer"):
                value = payload.get(key)
                if isinstance(value, str):
                    return value
            return json.dumps(payload)

    return response.text


async def _retrieve_context(route: RouteTarget, user_query: str) -> str:
    url = SERVICE_URLS[route.value]

    async with httpx.AsyncClient() as client:
        try:
            response = await client.get(
                url,
                params={"q": user_query},
                timeout=30.0,
            )
            response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            logger.error(
                "Retrieval service %s returned HTTP %s",
                route.value,
                exc.response.status_code,
            )
            raise HTTPException(
                status_code=502,
                detail=f"{route.value} service returned HTTP {exc.response.status_code}",
            ) from exc
        except httpx.RequestError as exc:
            logger.error("Retrieval service %s unreachable: %s", route.value, exc)
            raise HTTPException(
                status_code=503,
                detail=f"{route.value} service unreachable: {exc}",
            ) from exc

    context = _extract_context(response)
    logger.info(
        "Retrieved context from %s service (%d chars)",
        route.value,
        len(context),
    )
    return context


@app.post("/ingest", response_model=IngestResponse)
async def ingest(request: IngestRequest) -> IngestResponse:
    payload = request.model_dump()

    try:
        producer.produce(
            topic=DOCUMENT_INGESTION_TOPIC,
            key=request.document_id.encode("utf-8"),
            value=json.dumps(payload).encode("utf-8"),
        )
        producer.flush()
    except Exception as exc:
        logger.exception("Failed to publish document %s to Kafka", request.document_id)
        raise HTTPException(
            status_code=503,
            detail=f"Failed to publish to Kafka: {exc}",
        ) from exc

    logger.info("Published document_id=%s to topic=%s", request.document_id, DOCUMENT_INGESTION_TOPIC)
    return IngestResponse(status="accepted", document_id=request.document_id)


@app.get("/query", response_model=QueryResponse)
async def query(
    user_query: str = Query(..., min_length=1, description="Natural language question"),
) -> QueryResponse:
    decision = await asyncio.to_thread(classify_query, user_query)

    context = await _retrieve_context(decision.route, user_query)

    answer, model_used = await asyncio.to_thread(
        synthesize_answer,
        user_query,
        context,
    )

    logger.info(
        "Query completed route=%s model=%s query=%r",
        decision.route.value,
        model_used,
        user_query,
    )

    return QueryResponse(
        answer=answer,
        route=decision.route,
        model_used=model_used,
    )
