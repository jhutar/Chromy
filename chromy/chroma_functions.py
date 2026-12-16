from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from fnmatch import fnmatchcase
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, cast
from uuid import uuid4

import chromadb
from chromadb.api import ClientAPI
from chromadb.api.types import QueryResult, Where
from chromadb.errors import NotFoundError
from chromadb.utils.embedding_functions import DefaultEmbeddingFunction

from chromy.embedding import (
    Embedder,
    EmbeddingRecord,
    build_embedding_function,
    embedding_budget_tokens,
    model_max_tokens,
    spec_from_embedding_function,
)
from chromy.errors import ChromaPathError, EmbeddingFunctionError

CHROMA_FOLDER_ENV_VAR = "CHROMA_FOLDER"
CHROMA_SUBDIRECTORY = "chroma"
CHROMY_MAX_TOKENS_METADATA_KEY = "chromy_max_tokens"

# Characters that mark a --where value as a glob pattern.
GLOB_WILDCARDS = ("*", "?")

_chroma_folder_override: str | None = None


def split_where_filters(
    flat: Mapping[str, str],
) -> tuple[dict[str, str], dict[str, str]]:
    """
    Split parsed ``--where`` pairs into exact-match and glob-pattern pairs.

    A value containing ``*`` or ``?`` is a glob pattern matched in memory
    with :func:`fnmatch.fnmatchcase`; other pairs are passed to Chroma as
    exact matches. Shared by ``query``, ``delete``, and ``browse``.

    Args:
        flat (Mapping[str, str]): The parsed key-value pairs to split.

    Returns:
        tuple: ``(exact, globs)`` dicts; both may be empty.
    """

    exact: dict[str, str] = {}
    globs: dict[str, str] = {}

    for key, value in flat.items():
        if any(char in value for char in GLOB_WILDCARDS):
            globs[key] = value
        else:
            exact[key] = value

    return exact, globs


def metadata_matches_globs(
    metadata: Mapping[str, Any],
    globs: Mapping[str, str],
) -> bool:
    """
    Return whether ``metadata`` satisfies every glob ``--where`` pattern.

    Args:
        metadata (Mapping[str, Any]): The record metadata row.
        globs (Mapping[str, str]): Glob patterns keyed by metadata key.

    Returns:
        bool: ``True`` when all patterns match; a missing key never matches.
    """

    for key, pattern in globs.items():
        if key not in metadata:
            return False
        if not fnmatchcase(str(metadata[key]), pattern):
            return False

    return True


def set_chroma_folder(value: str | None) -> None:
    """Set the CLI-provided Chroma parent folder used by get_client()."""
    global _chroma_folder_override
    _chroma_folder_override = value


def _configured_parent() -> str | None:
    """Return the effective Chroma parent folder from CLI or env."""
    if _chroma_folder_override is not None:
        return _chroma_folder_override
    return os.getenv(CHROMA_FOLDER_ENV_VAR)


def _resolve_persistence_path() -> Path | None:
    configured_parent = _configured_parent()

    if configured_parent is None:
        return None

    trimmed_parent = configured_parent.strip()
    if not trimmed_parent:
        raise ChromaPathError(
            f"{CHROMA_FOLDER_ENV_VAR} is set but empty. Please set a valid parent "
            "directory path."
        )

    parent_path = Path(trimmed_parent).expanduser().resolve()
    return parent_path / CHROMA_SUBDIRECTORY


def _ensure_persistence_path_is_usable(path: Path, configured_parent: str) -> None:
    try:
        path.mkdir(parents=True, exist_ok=True)

        if not path.is_dir():
            raise ChromaPathError(
                f"Configured Chroma directory '{path}' is not a directory."
            )

        with NamedTemporaryFile(dir=path, prefix=".chromy-write-test-", delete=True):
            pass
    except ChromaPathError:
        raise
    except OSError as exc:
        raise ChromaPathError(
            f"Could not create or access Chroma directory '{path}' from "
            f"{CHROMA_FOLDER_ENV_VAR}='{configured_parent}': {exc}"
        ) from exc


def get_client() -> ClientAPI:
    configured_parent = _configured_parent()
    persistence_path = _resolve_persistence_path()

    if persistence_path is None:
        return chromadb.PersistentClient()

    assert configured_parent is not None  # path exists only when parent set
    _ensure_persistence_path_is_usable(persistence_path, configured_parent)

    try:
        return chromadb.PersistentClient(path=str(persistence_path))
    except Exception as exc:  # pragma: no cover - defensive wrapper
        raise ChromaPathError(
            f"Could not initialize Chroma client at '{persistence_path}' from "
            f"{CHROMA_FOLDER_ENV_VAR}='{configured_parent}': {exc}"
        ) from exc


def _get_client_and_collection(
    collection_name: str,
) -> tuple[ClientAPI, chromadb.Collection]:
    client = get_client()

    try:
        collection = client.get_collection(name=collection_name)
    except NotFoundError:
        raise

    return client, collection


def list_collections() -> list[tuple[str, str]]:
    client = get_client()
    collections = client.list_collections()

    if not collections:
        return []

    return [
        (
            getattr(collection, "name", str(collection)),
            spec_from_embedding_function(_collection_embedding_function(collection)),
        )
        for collection in collections
    ]


def create_collection(
    name: str,
    model: str = "default",
    max_tokens: int | None = None,
) -> str:
    """
    Create a collection with the given embedding model.

    The embedding function is persisted by Chroma in the collection
    configuration, and ``max_tokens`` (when supplied) is stored in collection
    metadata under ``chromy_max_tokens``.

    Args:
        name (str): The collection name.
        model (str): The embedding model spec (e.g. ``default``,
            ``sentence-transformers:<model>``).
        max_tokens (int | None): Explicit token limit, required when ``model``
            does not report one.

    Raises:
        EmbeddingFunctionError: If the model cannot be built or reports no
            token limit and ``max_tokens`` was not supplied.

    Returns:
        str: The created collection name.
    """

    embedding_function = build_embedding_function(model)

    if max_tokens is None and model_max_tokens(embedding_function) is None:
        raise EmbeddingFunctionError(
            f"Embedding model '{model}' does not report a maximum input length. "
            "Pass --max-tokens N when creating this collection."
        )

    metadata: dict[str, int] | None = None
    if max_tokens is not None:
        metadata = {CHROMY_MAX_TOKENS_METADATA_KEY: max_tokens}

    client = get_client()
    collection = client.create_collection(
        name=name,
        embedding_function=embedding_function,
        metadata=metadata,
    )

    return getattr(collection, "name", name)


def _collection_embedding_function(
    collection: chromadb.Collection,
) -> Embedder:
    configuration = getattr(collection, "configuration", None) or {}
    embedding_function = configuration.get("embedding_function")
    if embedding_function is not None:
        return cast(Embedder, embedding_function)

    return DefaultEmbeddingFunction()


def get_collection_embedding_context(
    collection_name: str,
) -> tuple[Embedder, int]:
    """
    Resolve a collection's embedder and its chunk token budget.

    The budget comes from the embedder's reported limit, or from the stored
    ``chromy_max_tokens`` metadata, otherwise it raises.

    Args:
        collection_name (str): The collection name.

    Raises:
        EmbeddingFunctionError: If no token limit can be determined.

    Returns:
        tuple[EmbeddingFunction, int]: The embedder and the chunk token budget.
    """

    _, collection = _get_client_and_collection(collection_name)
    embedding_function = _collection_embedding_function(collection)

    metadata = getattr(collection, "metadata", None) or {}
    stored_max_tokens = metadata.get(CHROMY_MAX_TOKENS_METADATA_KEY)
    try:
        stored_max_tokens = (
            int(stored_max_tokens) if stored_max_tokens is not None else None
        )
    except (TypeError, ValueError):
        stored_max_tokens = None

    try:
        chunk_size = embedding_budget_tokens(
            embedding_function,
            max_tokens=stored_max_tokens,
        )
    except EmbeddingFunctionError as exc:
        raise EmbeddingFunctionError(f"Collection '{collection_name}': {exc}") from exc

    return embedding_function, chunk_size


def delete_collection(name: str) -> None:
    client = get_client()
    client.delete_collection(name=name)


def build_where(flat: Mapping[str, str]) -> Where:
    """
    Convert flat key-value pairs into a Chroma ``Where`` filter.

    Chroma's ``validate_where`` requires exactly one key per dict level, so a
    single pair is returned as-is while two or more pairs are wrapped in an
    ``$and`` expression. This is shared by ``query_data`` and ``delete_data``.

    Args:
        flat (Mapping[str, str]): The parsed key-value pairs to filter on.

    Returns:
        Where: A Chroma-compatible ``Where`` expression.
    """

    if len(flat) == 1:
        return cast(Where, dict(flat))

    return cast(Where, {"$and": [{key: value} for key, value in flat.items()]})


def delete_data(collection_name: str, where: Mapping[str, str]) -> int:
    """
    Delete records matching a ``--where`` filter.

    Exact pairs are pushed to Chroma. Glob patterns (values containing
    ``*`` or ``?``) are matched in memory against the fetched metadata and
    the matching record ids are deleted by id.

    Args:
        collection_name (str): The collection to delete from.
        where (Mapping[str, str]): The parsed key-value pairs to filter on.

    Returns:
        int: The number of records deleted.
    """

    exact, globs = split_where_filters(where)
    _, collection = _get_client_and_collection(collection_name)

    if not globs:
        result = collection.delete(where=build_where(exact))
        return int(result.get("deleted", 0))

    get_kwargs: dict[str, Any] = {"include": ["metadatas"]}
    if exact:
        get_kwargs["where"] = build_where(exact)

    fetched = collection.get(**get_kwargs)
    fetched_ids = list(fetched.get("ids") or [])
    fetched_metadatas = list(fetched.get("metadatas") or [])
    matching_ids = [
        record_id
        for record_id, metadata in zip(fetched_ids, fetched_metadatas, strict=False)
        if isinstance(metadata, Mapping) and metadata_matches_globs(metadata, globs)
    ]
    if not matching_ids:
        return 0

    collection.delete(ids=matching_ids)
    return len(matching_ids)


def has_data_for_file(collection_name: str, file_name: str) -> bool:
    _, collection = _get_client_and_collection(collection_name)
    result = collection.get(where=cast(Where, {"file_name": file_name}))
    ids = result.get("ids", [])

    return len(ids) > 0


def count_collection(collection_name: str) -> int:
    _, collection = _get_client_and_collection(collection_name)
    return collection.count()


def add_data(
    collection_name: str,
    data: Sequence[EmbeddingRecord],
    file_name: str,
    extra_metadata: Mapping[str, str] | None = None,
) -> None:
    if not data:
        return

    _, collection = _get_client_and_collection(collection_name)

    embeddings: list[Sequence[float]] = [record["embedding"] for record in data]
    extra = dict(extra_metadata or {})

    collection.add(
        ids=[str(uuid4()) for _ in data],
        metadatas=[{**extra, "file_name": file_name} for _ in data],
        documents=[record["text"] for record in data],
        embeddings=embeddings,
    )


def fetch_documents(
    collection_name: str,
    where: Mapping[str, str] | None = None,
    ids: Sequence[str] | None = None,
) -> tuple[list[str], list[str], list[Mapping[str, Any]]]:
    """
    Fetch every document id, text, and metadata row from a collection.

    Used by keyword and hybrid search, which rank the full (optionally
    filtered) corpus in memory, and by ``show``, which resolves a single
    record by id.

    Args:
        collection_name (str): The collection to read.
        where (Mapping[str, str] | None): Optional metadata filter.
        ids (Sequence[str] | None): Optional record ids to fetch; when given,
            only those records are returned.

    Returns:
        tuple: Parallel lists of ids, documents, and metadatas.
    """

    _, collection = _get_client_and_collection(collection_name)

    get_kwargs: dict[str, Any] = {"include": ["documents", "metadatas"]}
    if where is not None:
        get_kwargs["where"] = build_where(where)
    if ids is not None:
        get_kwargs["ids"] = list(ids)

    result = collection.get(**get_kwargs)

    return (
        list(result.get("ids") or []),
        list(result.get("documents") or []),
        list(result.get("metadatas") or []),
    )


def query_data(
    collection_name: str,
    texts: Sequence[str],
    where: Mapping[str, str] | None = None,
    n_results: int | None = None,
) -> QueryResult:
    """
    Query a collection, optionally with a metadata filter and result limit.

    Args:
        collection_name (str): The collection to query.
        texts (Sequence[str]): The query text(s).
        where (Mapping[str, str] | None): Optional metadata filter.
        n_results (int | None): Number of results to return (top-k); when
            ``None``, Chroma's default is used.

    Returns:
        QueryResult: The query result from Chroma.
    """

    if not texts:
        return {
            "ids": [],
            "documents": [],
            "metadatas": [],
            "distances": [],
            "embeddings": None,
            "uris": None,
            "data": None,
            "included": ["documents", "metadatas", "distances"],
        }

    _, collection = _get_client_and_collection(collection_name)

    query_kwargs: dict[str, Any] = {"query_texts": list(texts)}
    if where is not None:
        query_kwargs["where"] = build_where(where)
    if n_results is not None:
        query_kwargs["n_results"] = n_results

    return collection.query(**query_kwargs)
