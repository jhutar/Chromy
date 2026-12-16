from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from chromadb import QueryResult

from chromy.chroma_functions import (
    add_data,
    delete_data,
    fetch_documents,
    has_data_for_file,
    query_data,
)
from chromy.chunking import chunk_file
from chromy.embedding import Embedder, embed
from chromy.search import (
    QueryMode,
    bm25_scores,
    reciprocal_rank_fusion,
    tokenize,
)

DEFAULT_N_RESULTS = 10


def parse_key_value_pairs(s: str, option_name: str) -> dict[str, str]:
    """
    Parse a comma-separated ``key=value`` string into a dict.

    Splits on the first ``=`` of each item so values may themselves contain
    ``=``. Keys and values are stripped; an empty or whitespace-only value, an
    item without ``=``, an empty key, or an empty value raises ``ValueError``.
    Duplicate keys are resolved by the last occurrence.

    Args:
        s (str): The comma-separated ``key=value`` string to parse.
        option_name (str): The CLI option name, used in the error message.

    Raises:
        ValueError: If any item is malformed.

    Returns:
        dict[str, str]: The parsed key-value pairs.
    """

    message = (
        f"Invalid {option_name} value. Expected comma-separated <key>=<value> pairs."
    )

    if not s.strip():
        raise ValueError(message)

    pairs: dict[str, str] = {}

    for item in s.split(","):
        key, separator, value = item.partition("=")
        key = key.strip()
        value = value.strip()

        if separator == "" or not key or not value:
            raise ValueError(message)

        pairs[key] = value

    return pairs


def ingest_file(
    collection_name: str,
    file_path: str,
    extra_metadata: dict[str, str] | None = None,
    *,
    embedding_function: Embedder,
    chunk_size: int,
) -> int:
    """
    Chunk, embed, and add the file at ``file_path`` to ``collection_name``.

    Args:
        collection_name (str): The target collection.
        file_path (str): The file to ingest.
        extra_metadata (dict[str, str] | None): Extra metadata stored on each
            record; a ``file_name`` entry overrides the path used for the
            per-file dedup check.
        embedding_function (EmbeddingFunction): The collection's embedder.
        chunk_size (int): The per-chunk token budget for the collection's model.

    Returns:
        int: The number of records added.
    """

    metadata = extra_metadata or {}
    effective_file_name = metadata.get("file_name", file_path)

    if has_data_for_file(collection_name, effective_file_name):
        delete_data(collection_name, {"file_name": effective_file_name})

    chunks = chunk_file(file_path, chunk_size=chunk_size)
    embeddings = embed(chunks, embedding_function=embedding_function)
    add_data(collection_name, embeddings, effective_file_name, metadata)
    return len(embeddings)


def run_query(
    collection_name: str,
    query_text: str,
    where: dict[str, str] | None = None,
    n_results: int | None = None,
    mode: str = QueryMode.SEMANTIC.value,
) -> QueryResult:
    """
    Query a collection in keyword, semantic, or hybrid mode.

    ``semantic`` delegates to vector search. ``keyword`` ranks the (optionally
    filtered) documents with BM25. ``hybrid`` runs both and merges the two
    rankings with Reciprocal Rank Fusion.

    Args:
        collection_name (str): The target collection.
        query_text (str): The query text.
        where (dict[str, str] | None): Optional metadata filter.
        n_results (int | None): Number of results to return (top-k); when
            ``None``, the database default is used for semantic mode and
            ``DEFAULT_N_RESULTS`` for the other modes.
        mode (str): One of ``keyword``, ``semantic``, ``hybrid``.

    Raises:
        ValueError: If ``mode`` is not a known query mode.

    Returns:
        QueryResult: The query result, with relevance scores in ``distances``
        for keyword and hybrid modes.
    """

    if mode not in (query_mode.value for query_mode in QueryMode):
        raise ValueError(f"Unknown query mode: {mode}")

    if mode == QueryMode.SEMANTIC.value:
        return query_data(collection_name, [query_text], where, n_results)

    top_k = n_results if n_results is not None else DEFAULT_N_RESULTS
    ids, documents, metadatas = fetch_documents(collection_name, where)

    query_tokens = tokenize(query_text)
    scores = bm25_scores(query_tokens, documents)
    # Rank by descending BM25 score; skip documents with no matching term.
    keyword_ranking = [
        index
        for index, score in sorted(
            enumerate(scores), key=lambda item: (-item[1], item[0])
        )
        if score > 0
    ]

    if mode == QueryMode.KEYWORD.value:
        return _build_result(
            [(ids[i], scores[i]) for i in keyword_ranking[:top_k]],
            ids,
            documents,
            metadatas,
        )

    semantic = query_data(collection_name, [query_text], where, top_k)
    semantic_ids = semantic.get("ids", [[]])[0] if semantic.get("ids") else []
    fused = reciprocal_rank_fusion([semantic_ids, [ids[i] for i in keyword_ranking]])

    return _build_result(fused[:top_k], ids, documents, metadatas)


def _build_result(
    ranked: Sequence[tuple[str, float]],
    ids: Sequence[str],
    documents: Sequence[str],
    metadatas: Sequence[Mapping[str, Any]],
) -> QueryResult:
    """
    Build a single-query ``QueryResult`` from ranked ``(id, score)`` pairs.

    Args:
        ranked (Sequence[tuple[str, float]]): Record ids with relevance
            scores, best first.
        ids (Sequence[str]): All record ids from the corpus fetch.
        documents (Sequence[str]): All document texts.
        metadatas (Sequence[Mapping[str, Any]]): All metadata rows.

    Returns:
        QueryResult: The result consumed by the output formatter.
    """

    index_by_id = {record_id: index for index, record_id in enumerate(ids)}

    result_ids: list[str] = []
    result_scores: list[float] = []
    result_documents: list[str] = []
    result_metadatas: list[Mapping[str, Any]] = []

    for record_id, score in ranked:
        index = index_by_id.get(record_id)
        if index is None:
            continue
        result_ids.append(record_id)
        result_scores.append(score)
        result_documents.append(documents[index])
        result_metadatas.append(metadatas[index])

    return {
        "ids": [result_ids],
        "documents": [result_documents],
        "metadatas": [result_metadatas],
        "distances": [result_scores],
        "embeddings": None,
        "uris": None,
        "data": None,
        "included": ["documents", "metadatas", "distances"],
    }


def is_probably_text_file(path: str | Path, sample_size: int = 8192) -> bool:
    """
    Return whether a file appears to contain text.

    Args:
        path (str | Path): The path to the file to inspect.
        sample_size (int): The maximum number of bytes to read from the file.

    Returns:
        bool: ``True`` if the sampled bytes decode as UTF-8, UTF-8 with BOM,
        UTF-16, or UTF-32, or if the file is empty. Otherwise, ``False``.
    """

    path = Path(path)

    with path.open("rb") as f:
        sample = f.read(sample_size)

    if not sample:
        return True

    encodings = (
        "utf-8",
        "utf-8-sig",
        "utf-16",
        "utf-32",
    )

    for encoding in encodings:
        try:
            sample.decode(encoding)
            return True
        except UnicodeDecodeError:
            pass

    return False
