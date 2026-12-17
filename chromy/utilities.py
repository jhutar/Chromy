from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

from chromadb import QueryResult

from chromy.chroma_functions import (
    add_data,
    delete_data,
    fetch_documents,
    has_data_for_file,
    metadata_matches_globs,
    query_data,
    split_where_filters,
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

# Candidate pool sizes for --post-grep and glob --where patterns: the search
# first retrieves this many results (at least), then drops non-matching ones
# and keeps the top n-results.
POST_GREP_POOL_MINIMUM = 100
POST_GREP_POOL_MULTIPLIER = 5

# Metadata key filtered and sorted by --from-time/--to-time/--sort in browse.
BROWSE_TIME_KEY = "from_time"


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
    drop_chunks_without_alphanumerics: bool = False,
    shorten_long_urls: bool = False,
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
        drop_chunks_without_alphanumerics (bool): When ``True``, drop chunks
            that contain no alphanumeric character before embedding.
        shorten_long_urls (bool): When ``True``, shorten http(s) URLs longer
            than 100 characters before chunking.

    Returns:
        int: The number of records added.
    """

    metadata = extra_metadata or {}
    effective_file_name = metadata.get("file_name", file_path)

    if has_data_for_file(collection_name, effective_file_name):
        delete_data(collection_name, {"file_name": effective_file_name})

    chunks = chunk_file(
        file_path,
        chunk_size=chunk_size,
        drop_chunks_without_alphanumerics=drop_chunks_without_alphanumerics,
        shorten_long_urls=shorten_long_urls,
    )
    embeddings = embed(chunks, embedding_function=embedding_function)
    add_data(collection_name, embeddings, effective_file_name, metadata)
    return len(embeddings)


def run_query(
    collection_name: str,
    query_text: str,
    where: dict[str, str] | None = None,
    n_results: int | None = None,
    mode: str = QueryMode.SEMANTIC.value,
    post_grep: str | None = None,
) -> QueryResult:
    """
    Query a collection in keyword, semantic, or hybrid mode.

    ``semantic`` delegates to vector search. ``keyword`` ranks the (optionally
    filtered) documents with BM25. ``hybrid`` runs both and merges the two
    rankings with Reciprocal Rank Fusion.

    Args:
        collection_name (str): The target collection.
        query_text (str): The query text.
        where (dict[str, str] | None): Optional metadata filter; exact pairs
            go to Chroma, values containing ``*`` or ``?`` are glob patterns
            matched in memory.
        n_results (int | None): Number of results to return (top-k); when
            ``None``, the database default is used for semantic mode and
            ``DEFAULT_N_RESULTS`` for the other modes.
        mode (str): One of ``keyword``, ``semantic``, ``hybrid``.
        post_grep (str | None): Regex post-filter applied to the full stored
            document text after the search; non-matching results are dropped
            and ranking order is preserved.

    Raises:
        ValueError: If ``mode`` is not a known query mode or ``post_grep`` is
            not a valid regex.

    Returns:
        QueryResult: The query result, with relevance scores in ``distances``
        for keyword and hybrid modes.
    """

    if mode not in (query_mode.value for query_mode in QueryMode):
        raise ValueError(f"Unknown query mode: {mode}")

    exact, globs = split_where_filters(where) if where is not None else ({}, {})
    exact_where: dict[str, str] | None = exact or None

    pattern = _compile_post_grep(post_grep) if post_grep is not None else None
    top_k = n_results if n_results is not None else DEFAULT_N_RESULTS
    needs_pool = pattern is not None or bool(globs)
    pool_k = _post_grep_pool_size(top_k) if needs_pool else None

    if mode == QueryMode.SEMANTIC.value:
        result = query_data(
            collection_name,
            [query_text],
            exact_where,
            pool_k if pool_k is not None else n_results,
        )
        if needs_pool:
            return _filter_query_result(result, pattern, globs, top_k)
        return result

    ids, documents, metadatas = fetch_documents(collection_name, exact_where)

    if globs:
        kept = [
            index
            for index, metadata in enumerate(metadatas)
            if isinstance(metadata, Mapping) and metadata_matches_globs(metadata, globs)
        ]
        ids = [ids[index] for index in kept]
        documents = [documents[index] for index in kept]
        metadatas = [metadatas[index] for index in kept]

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
    if pattern is not None:
        keyword_ranking = [
            index for index in keyword_ranking if pattern.search(documents[index])
        ]

    if mode == QueryMode.KEYWORD.value:
        return _build_result(
            [(ids[i], scores[i]) for i in keyword_ranking[:top_k]],
            ids,
            documents,
            metadatas,
        )

    semantic = query_data(
        collection_name,
        [query_text],
        exact_where,
        pool_k if pool_k is not None else top_k,
    )
    semantic_ids = semantic.get("ids", [[]])[0] if semantic.get("ids") else []
    fused = reciprocal_rank_fusion([semantic_ids, [ids[i] for i in keyword_ranking]])
    if needs_pool:
        index_by_id = {record_id: index for index, record_id in enumerate(ids)}
        fused = [
            (record_id, score)
            for record_id, score in fused
            if record_id in index_by_id
            and _result_row_kept(
                documents[index_by_id[record_id]],
                metadatas[index_by_id[record_id]],
                pattern,
                globs,
            )
        ]

    return _build_result(fused[:top_k], ids, documents, metadatas)


def _compile_post_grep(pattern: str) -> re.Pattern[str]:
    """Compile the ``--post-grep`` regex, raising ``ValueError`` on bad input."""

    try:
        return re.compile(pattern)
    except re.error as exc:
        raise ValueError(f"Invalid --post-grep pattern: {exc}") from exc


def _post_grep_pool_size(top_k: int) -> int:
    """Return the candidate pool size for post-grep filtering."""

    return max(POST_GREP_POOL_MINIMUM, POST_GREP_POOL_MULTIPLIER * top_k)


def _result_row_kept(
    document: str,
    metadata: Mapping[str, Any],
    pattern: re.Pattern[str] | None,
    globs: Mapping[str, str],
) -> bool:
    """Return whether a result row passes the post-grep and glob filters."""

    if pattern is not None and not pattern.search(document):
        return False
    if not globs:
        return True
    return metadata_matches_globs(metadata, globs)


def _filter_query_result(
    result: QueryResult,
    pattern: re.Pattern[str] | None,
    globs: Mapping[str, str],
    top_k: int,
) -> QueryResult:
    """
    Keep only result rows matching the post-grep pattern and glob filters.

    Args:
        result (QueryResult): A single-query Chroma result.
        pattern (re.Pattern[str] | None): The compiled post-grep regex.
        globs (Mapping[str, str]): Glob metadata patterns that must all match.
        top_k (int): Maximum number of rows to keep.

    Returns:
        QueryResult: Filtered result, preserving the original ranking order.
    """

    ids = (result.get("ids") or [[]])[0]
    documents = (result.get("documents") or [[]])[0]
    metadatas = (result.get("metadatas") or [[]])[0]
    distances = (result.get("distances") or [[]])[0]

    kept = [
        index
        for index, document in enumerate(documents)
        if _result_row_kept(
            document,
            metadatas[index] if index < len(metadatas) else {},
            pattern,
            globs,
        )
    ][:top_k]

    return {
        "ids": [[ids[index] for index in kept]],
        "documents": [[documents[index] for index in kept]],
        "metadatas": [[metadatas[index] for index in kept]],
        "distances": [[distances[index] for index in kept]],
        "embeddings": None,
        "uris": None,
        "data": None,
        "included": list(
            result.get("included") or ["documents", "metadatas", "distances"]
        ),
    }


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


def browse_collection(
    collection_name: str,
    where_str: str | None = None,
    grep: str | None = None,
    from_time: str | None = None,
    to_time: str | None = None,
    sort: str | None = None,
    limit: int | None = None,
) -> list[tuple[str, str, Mapping[str, Any]]]:
    """
    Enumerate collection documents without any embedding search.

    Records are fetched with the exact ``--where`` pairs pushed to Chroma,
    then the glob ``--where`` patterns, the ``--grep`` substring filter, the
    ``--from-time``/``--to-time`` range on the ``from_time`` metadata key,
    ``--sort`` ordering, and ``--limit`` are applied in memory. No embedding
    model is loaded, so browsing works fully offline.

    Args:
        collection_name (str): The collection to browse.
        where_str (str | None): Comma-separated ``key=value`` filter; values
            may contain ``*`` or ``?`` globs.
        grep (str | None): Plain substring that must appear in the document.
        from_time (str | None): ISO 8601 lower bound on ``from_time``.
        to_time (str | None): ISO 8601 upper bound on ``from_time``.
        sort (str | None): ``KEY[:asc|desc]`` metadata sort specification.
        limit (int | None): Maximum number of rows to return.

    Raises:
        ValueError: If ``--where``, ``--from-time``, ``--to-time``, or
            ``--sort`` is malformed.

    Returns:
        list: ``(id, document, metadata)`` tuples in final order.
    """

    where = (
        parse_key_value_pairs(where_str, "--where") if where_str is not None else None
    )
    exact, globs = split_where_filters(where) if where is not None else ({}, {})

    start = _parse_browse_time(from_time, "--from-time") if from_time else None
    end = _parse_browse_time(to_time, "--to-time") if to_time else None

    sort_key, sort_desc = parse_browse_sort(sort) if sort is not None else (None, False)

    ids, documents, metadatas = fetch_documents(collection_name, exact or None)
    rows: list[tuple[str, str, Mapping[str, Any]]] = list(
        zip(ids, documents, metadatas, strict=False)
    )

    if globs:
        rows = [row for row in rows if metadata_matches_globs(row[2], globs)]
    if grep is not None:
        rows = [row for row in rows if grep in row[1]]
    if start is not None or end is not None:
        rows = [row for row in rows if _browse_row_in_time_range(row[2], start, end)]
    if sort_key is not None:
        rows = _sort_browse_rows(rows, sort_key, sort_desc)
    if limit is not None:
        rows = rows[:limit]

    return rows


# Maximum number of record ids listed in ambiguous 'show' selector errors.
SHOW_MAX_LISTED_IDS = 10


def show_document(
    collection_name: str,
    selector: str | None = None,
    where_str: str | None = None,
) -> tuple[str, str, Mapping[str, Any]]:
    """
    Resolve a single stored record by id, file_name/URL, or unique --where.

    A ``selector`` first matches a record id exactly, then the ``file_name``
    metadata field exactly (many ingest flows store the source URL there).
    Alternatively, ``--where`` parses like in ``browse`` (exact pairs are
    pushed to Chroma, glob values are matched in memory) and must match
    exactly one record. No embedding model is loaded.

    Args:
        collection_name (str): The collection to read.
        selector (str | None): Record id or exact ``file_name``/URL value.
        where_str (str | None): Comma-separated ``key=value`` filter.

    Raises:
        ValueError: If both or neither selector and ``--where`` are given,
            the ``--where`` value is malformed, or nothing or more than one
            record matches (the error lists the matching ids on ambiguity).

    Returns:
        tuple: ``(id, document, metadata)`` of the resolved record.
    """

    if selector is not None and where_str is not None:
        raise ValueError("Pass either a selector or --where, not both.")
    if selector is None and where_str is None:
        raise ValueError("Provide a record id, a file_name/URL, or a --where filter.")

    if selector is not None:
        rows = _zip_records(fetch_documents(collection_name, ids=[selector]))
        if not rows:
            rows = _zip_records(
                fetch_documents(collection_name, {"file_name": selector})
            )
        if not rows:
            raise ValueError(
                f"No document found for {selector!r} in collection '{collection_name}'."
            )
    elif where_str is not None:
        where = parse_key_value_pairs(where_str, "--where")
        exact, globs = split_where_filters(where)
        rows = _zip_records(fetch_documents(collection_name, exact or None))
        if globs:
            rows = [row for row in rows if metadata_matches_globs(row[2], globs)]
        if not rows:
            raise ValueError(
                f"No document matches --where {where_str!r} in collection "
                f"'{collection_name}'."
            )

    if len(rows) > 1:
        raise ValueError(_ambiguous_show_selector_message(rows))

    return rows[0]


def _ambiguous_show_selector_message(
    rows: list[tuple[str, str, Mapping[str, Any]]],
) -> str:
    """Build the error for a selector matching several records, listing ids."""

    listed_ids = ", ".join(row[0] for row in rows[:SHOW_MAX_LISTED_IDS])
    message = (
        f"The selector matches {len(rows)} records; use one of these ids: {listed_ids}."
    )
    hidden = len(rows) - SHOW_MAX_LISTED_IDS
    if hidden > 0:
        message += f" ({hidden} more omitted; 'browse --format ids' lists them all)"
    return message


def _zip_records(
    fetched: tuple[list[str], list[str], list[Mapping[str, Any]]],
) -> list[tuple[str, str, Mapping[str, Any]]]:
    """Zip a ``fetch_documents`` result into (id, document, metadata) rows."""

    return list(zip(fetched[0], fetched[1], fetched[2], strict=False))


def _parse_browse_time(value: str, option_name: str) -> datetime:
    """Parse an ISO 8601 ``--from-time``/``--to-time`` value, dropping any timezone."""

    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(
            f"Invalid {option_name} value: {value!r}. Expected an ISO 8601 timestamp."
        ) from exc

    return parsed.replace(tzinfo=None)


def _browse_row_in_time_range(
    metadata: Mapping[str, Any],
    start: datetime | None,
    end: datetime | None,
) -> bool:
    """Return whether the row's ``from_time`` metadata falls in the range."""

    raw = metadata.get(BROWSE_TIME_KEY) if isinstance(metadata, Mapping) else None
    if raw is None:
        return False

    try:
        when = datetime.fromisoformat(str(raw)).replace(tzinfo=None)
    except ValueError:
        return False

    if start is not None and when < start:
        return False
    return not (end is not None and when > end)


def parse_browse_sort(sort: str) -> tuple[str, bool]:
    """
    Parse a ``--sort KEY[:asc|desc]`` specification.

    Args:
        sort (str): The sort specification; the direction defaults to ``asc``.

    Raises:
        ValueError: If the key is empty or the direction is unknown.

    Returns:
        tuple: ``(key, descending)``.
    """

    key, _, direction = sort.partition(":")
    key = key.strip()
    direction = direction.strip().lower() or "asc"

    if not key:
        raise ValueError("Invalid --sort value. Expected <key>[:asc|desc].")
    if direction not in ("asc", "desc"):
        raise ValueError(
            f"Invalid --sort direction: {direction!r}. Expected asc or desc."
        )

    return key, direction == "desc"


def _sort_browse_rows(
    rows: Sequence[tuple[str, str, Mapping[str, Any]]],
    key: str,
    descending: bool,
) -> list[tuple[str, str, Mapping[str, Any]]]:
    """Sort rows by a metadata key; rows missing the key go last."""

    present = [row for row in rows if key in row[2]]
    missing = [row for row in rows if key not in row[2]]
    present.sort(key=lambda row: str(row[2][key]), reverse=descending)
    return present + missing
