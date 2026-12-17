from __future__ import annotations

from typing import Annotated, Callable

import typer
from chromadb.errors import InternalError, NotFoundError
from rich import print

from chromy.chroma_functions import CHROMA_FOLDER_ENV_VAR, set_chroma_folder
from chromy.embedding.registry import MODEL_SPEC_EXAMPLES
from chromy.errors import ChromaPathError, EmbeddingFunctionError
from chromy.handlers.batch_import_data import handle_batch_import
from chromy.handlers.browse import handle_browse
from chromy.handlers.count_collection import handle_count_collection
from chromy.handlers.create_collection import handle_create_collection
from chromy.handlers.delete_collection import (
    handle_delete_collection,
    handle_delete_records,
)
from chromy.handlers.import_data import handle_import
from chromy.handlers.list_collections import handle_list_collections
from chromy.handlers.query import handle_query
from chromy.handlers.show import handle_show
from chromy.output import BrowseFormat
from chromy.search import QueryMode

app = typer.Typer(
    help=(
        "Chromy, local RAG CLI based on Chromadb.\n\n"
        "Storage location:\n"
        "- By default, Chromy uses Chroma's default persistent location behavior.\n"
        "- Override it with the --chroma-folder option or the CHROMA_FOLDER "
        "environment variable (a parent directory); the option wins when "
        "both are set.\n"
        f"- Chromy stores data in <{CHROMA_FOLDER_ENV_VAR}>/chroma.\n\n"
        "Command aliases:\n"
        "- list-collections: lc\n"
        "- create-collection: cc\n"
        "- delete-collection: dc\n"
        "- count: c\n"
        "- import: i\n"
        "- batch-import: bi\n"
        "- query: q\n"
        "- delete: del"
    ),
    context_settings={"help_option_names": ["-h", "--help"]},
    invoke_without_command=True,
)

ExitCodeHandler = Callable[[], int]


def _run(handler: ExitCodeHandler) -> None:
    try:
        exit_code = handler()
    except ChromaPathError as exc:
        _fail(str(exc))
    except EmbeddingFunctionError as exc:
        _fail(str(exc))

    if exit_code != 0:
        raise typer.Exit(exit_code)


def _fail(message: str) -> None:
    print("[bold red]Error[/]:", message)
    raise typer.Exit(1)


@app.callback()
def main(
    ctx: typer.Context,
    chroma_folder: Annotated[
        str | None,
        typer.Option(
            "--chroma-folder",
            help=(
                "Parent directory for database storage. Overrides the "
                f"{CHROMA_FOLDER_ENV_VAR} environment variable."
            ),
        ),
    ] = None,
) -> None:
    """Run the CLI and show help when no command is provided."""
    if chroma_folder is not None:
        set_chroma_folder(chroma_folder)
    if ctx.invoked_subcommand is None:
        print("[bold red]Error[/]: Missing command.")
        typer.echo(ctx.get_help())
        raise typer.Exit(1)


# ------------------------------------------------------------------------------
# LIST COLLECTIONS
# ------------------------------------------------------------------------------
@app.command("lc", help="Alias for list-collections.")
@app.command(
    "list-collections",
    help="List all collections stored in the local Chroma database. Alias: lc.",
)
def list_collections() -> None:
    _run(handle_list_collections)


# ------------------------------------------------------------------------------
# CREATE A COLLECTION
# ------------------------------------------------------------------------------
@app.command("cc", help="Alias for create-collection.")
@app.command(
    "create-collection",
    help="Create a collection in the local Chroma database. Alias: cc.",
)
def create_collection(
    collection: Annotated[
        str,
        typer.Argument(help="Name of the collection to create."),
    ],
    model: Annotated[
        str,
        typer.Option(
            "--model",
            help=f"Embedding model spec: {MODEL_SPEC_EXAMPLES}.",
        ),
    ] = "default",
    max_tokens: Annotated[
        int | None,
        typer.Option(
            "--max-tokens",
            help=(
                "Maximum input length for models that do not report one; "
                "stored per collection."
            ),
        ),
    ] = None,
) -> None:
    try:
        _run(lambda: handle_create_collection(collection, model, max_tokens))
    except InternalError:
        _fail(f"Collection '{collection}' already exists.")


# ------------------------------------------------------------------------------
# DELETE A COLLECTION
# ------------------------------------------------------------------------------
@app.command("dc", help="Alias for delete-collection.")
@app.command(
    "delete-collection",
    help="Delete a collection from the local Chroma database. Alias: dc.",
)
def delete_collection(
    collection: Annotated[
        str,
        typer.Argument(help="Name of the collection to delete."),
    ],
) -> None:
    try:
        _run(lambda: handle_delete_collection(collection))
    except NotFoundError:
        _fail(f"Collection '{collection}' does not exist.")


# ------------------------------------------------------------------------------
# COUNT RECORDS
# ------------------------------------------------------------------------------
@app.command("c", help="Alias for count.")
@app.command(
    "count",
    help="Count records in a collection from the local Chroma database. Alias: c.",
)
def count(
    collection: Annotated[
        str,
        typer.Argument(help="Name of the collection to count."),
    ],
) -> None:
    try:
        _run(lambda: handle_count_collection(collection))
    except NotFoundError:
        _fail(f"Collection '{collection}' does not exist.")


# ------------------------------------------------------------------------------
# IMPORT DATA
# ------------------------------------------------------------------------------
@app.command("i", help="Alias for import.")
@app.command(
    "import",
    help=(
        "Chunk, embed, and add one or more files to a collection in the "
        "local Chroma database. Alias: i."
    ),
)
def import_data(
    collection: Annotated[
        str,
        typer.Argument(help="Name of the target collection."),
    ],
    files: Annotated[
        list[str],
        typer.Argument(
            help="Path(s) to the file(s) to chunk and add to the collection."
        ),
    ],
    metadata: Annotated[
        str | None,
        typer.Option(
            "--metadata",
            help=(
                "Comma-separated key=value pairs to attach to every chunk, "
                "e.g. 'ticket=PROJ-123'. The reserved 'file_name' key overrides "
                "the document identity."
            ),
            metavar="KEY=VALUE[,KEY=VALUE...]",
        ),
    ] = None,
    drop_chunks_without_alphanumerics: Annotated[
        bool,
        typer.Option(
            "--drop-chunks-without-alphanumerics",
            help=(
                "Drop chunks that contain no alphanumeric character before "
                "embedding, e.g. pure-punctuation fragments produced by "
                "overlong whitespace-free tokens such as giant URLs."
            ),
        ),
    ] = False,
    shorten_long_urls: Annotated[
        bool,
        typer.Option(
            "--shorten-long-urls",
            help=(
                "Shorten http(s) URLs longer than 100 characters to their "
                "first 100 characters plus '...' before chunking."
            ),
        ),
    ] = False,
) -> None:
    try:
        _run(
            lambda: handle_import(
                collection,
                files,
                metadata,
                drop_chunks_without_alphanumerics,
                shorten_long_urls,
            )
        )
    except NotFoundError:
        _fail(f"Collection '{collection}' does not exist.")
    except ValueError as exc:
        _fail(str(exc))


# ------------------------------------------------------------------------------
# BATCH IMPORT DATA
# ------------------------------------------------------------------------------
@app.command("bi", help="Alias for batch-import.")
@app.command(
    "batch-import",
    help=(
        "Import every top-level file in a directory into a collection, "
        "optionally with per-file metadata from a file. Alias: bi."
    ),
)
def batch_import_data(
    collection: Annotated[
        str,
        typer.Argument(help="Name of the target collection."),
    ],
    directory: Annotated[
        str,
        typer.Argument(
            help=("Directory whose top-level files are imported (no recursion).")
        ),
    ],
    metadata_file: Annotated[
        str | None,
        typer.Option(
            "--metadata-file",
            help=(
                "File mapping file names to comma-separated key=value pairs, "
                "one 'file_name k=v[,k=v...]' line per file; blank lines and "
                "'#' comments are ignored. If given, every file in the "
                "directory (except the metadata file itself) must be listed."
            ),
            metavar="FILE",
        ),
    ] = None,
    drop_chunks_without_alphanumerics: Annotated[
        bool,
        typer.Option(
            "--drop-chunks-without-alphanumerics",
            help=(
                "Drop chunks that contain no alphanumeric character before "
                "embedding, e.g. pure-punctuation fragments produced by "
                "overlong whitespace-free tokens such as giant URLs."
            ),
        ),
    ] = False,
    shorten_long_urls: Annotated[
        bool,
        typer.Option(
            "--shorten-long-urls",
            help=(
                "Shorten http(s) URLs longer than 100 characters to their "
                "first 100 characters plus '...' before chunking."
            ),
        ),
    ] = False,
) -> None:
    try:
        _run(
            lambda: handle_batch_import(
                collection,
                directory,
                metadata_file,
                drop_chunks_without_alphanumerics,
                shorten_long_urls,
            )
        )
    except NotFoundError:
        _fail(f"Collection '{collection}' does not exist.")
    except FileNotFoundError as exc:
        _fail(str(exc))
    except ValueError as exc:
        _fail(str(exc))


# ------------------------------------------------------------------------------
# QUERY
# ------------------------------------------------------------------------------
@app.command("q", help="Alias for query.")
@app.command("query", help="Query a collection with the provided text. Alias: q.")
def query(
    collection: Annotated[
        str,
        typer.Argument(help="Name of the target collection."),
    ],
    query_text: Annotated[
        str,
        typer.Argument(help="The text to query."),
    ],
    where: Annotated[
        str | None,
        typer.Option(
            "--where",
            help=(
                "Comma-separated key=value metadata filter, e.g. "
                "'ticket=PROJ-123,content_type=comment'. Matches are ANDed. "
                "Values may contain '*' or '?' globs, e.g. "
                "'file_name=docs/*.md'."
            ),
            metavar="KEY=VALUE[,KEY=VALUE...]",
        ),
    ] = None,
    n_results: Annotated[
        int | None,
        typer.Option(
            "--n-results",
            "-n",
            min=1,
            help=(
                "Number of results to return (top-k). Defaults to the "
                "database default when omitted."
            ),
            metavar="N",
        ),
    ] = None,
    mode: Annotated[
        QueryMode,
        typer.Option(
            "--mode",
            help=(
                "Search mode: 'keyword' matches exact terms (BM25), "
                "'semantic' matches meaning (vectors, default), 'hybrid' "
                "combines both with reciprocal rank fusion."
            ),
        ),
    ] = QueryMode.SEMANTIC,
    post_grep: Annotated[
        str | None,
        typer.Option(
            "--post-grep",
            help=(
                "Regex post-filter applied to the full stored document text "
                "after the search. Keeps the ranking order and drops "
                "non-matching results."
            ),
            metavar="PATTERN",
        ),
    ] = None,
) -> None:
    try:
        _run(
            lambda: handle_query(
                collection, query_text, where, n_results, mode.value, post_grep
            )
        )
    except NotFoundError:
        _fail(f"Collection '{collection}' does not exist.")
    except ValueError as exc:
        _fail(str(exc))


# ------------------------------------------------------------------------------
# BROWSE DOCUMENTS
# ------------------------------------------------------------------------------
@app.command(
    "browse",
    help=(
        "List documents in a collection without embedding search (works "
        "offline, no model load). Supports metadata filters, a plain-text "
        "grep over the stored document text, a time range, sorting, and "
        "table/ids/paths output."
    ),
)
def browse(
    collection: Annotated[
        str,
        typer.Argument(help="Name of the collection to browse."),
    ],
    where: Annotated[
        str | None,
        typer.Option(
            "--where",
            help=(
                "Comma-separated key=value metadata filter, e.g. "
                "'ticket=PROJ-123'. Matches are ANDed. Values may contain "
                "'*' or '?' globs, e.g. 'file_name=docs/*.md'."
            ),
            metavar="KEY=VALUE[,KEY=VALUE...]",
        ),
    ] = None,
    grep: Annotated[
        str | None,
        typer.Option(
            "--grep",
            help=(
                "Plain substring filter on the full stored document text, "
                "e.g. 'KANARY-1234'. No embedding model is involved."
            ),
            metavar="TEXT",
        ),
    ] = None,
    from_time: Annotated[
        str | None,
        typer.Option(
            "--from-time",
            help=(
                "ISO 8601 lower bound on the 'from_time' metadata field, "
                "e.g. '2026-12-01' or '2026-12-01T00:00:00'."
            ),
            metavar="ISO",
        ),
    ] = None,
    to_time: Annotated[
        str | None,
        typer.Option(
            "--to-time",
            help="ISO 8601 upper bound on the 'from_time' metadata field.",
            metavar="ISO",
        ),
    ] = None,
    sort: Annotated[
        str | None,
        typer.Option(
            "--sort",
            help=(
                "Metadata key to sort by, with optional direction, e.g. "
                "'from_time:desc'. Defaults to ascending; rows missing the "
                "key sort last."
            ),
            metavar="KEY[:asc|desc]",
        ),
    ] = None,
    output_format: Annotated[
        BrowseFormat,
        typer.Option(
            "--format",
            help=(
                "Output format: 'table' (default) shows id, metadata, counts, "
                "and a snippet; 'ids' prints record ids; 'paths' prints "
                "unique file_name values."
            ),
        ),
    ] = BrowseFormat.TABLE,
    limit: Annotated[
        int | None,
        typer.Option(
            "--limit",
            min=1,
            help="Maximum number of documents to show.",
            metavar="N",
        ),
    ] = None,
) -> None:
    try:
        _run(
            lambda: handle_browse(
                collection,
                where_str=where,
                grep=grep,
                from_time=from_time,
                to_time=to_time,
                sort=sort,
                output_format=output_format,
                limit=limit,
            )
        )
    except NotFoundError:
        _fail(f"Collection '{collection}' does not exist.")
    except ValueError as exc:
        _fail(str(exc))


# ------------------------------------------------------------------------------
# SHOW DOCUMENT
# ------------------------------------------------------------------------------
@app.command(
    "show",
    help=(
        "Print a full stored document by record id, by exact file_name/URL "
        "metadata, or by a --where filter that matches exactly one record "
        "(no model load). Options: --with-metadata, --offset N, --limit L."
    ),
)
def show(
    collection: Annotated[
        str,
        typer.Argument(help="Name of the collection to read."),
    ],
    selector: Annotated[
        str | None,
        typer.Argument(
            help=(
                "Record id, or the exact file_name/source URL stored in the "
                "record metadata."
            ),
        ),
    ] = None,
    where: Annotated[
        str | None,
        typer.Option(
            "--where",
            help=(
                "Comma-separated key=value metadata filter, e.g. "
                "'ticket=PROJ-123'. Values may contain '*' or '?' globs. "
                "Must match exactly one record."
            ),
            metavar="KEY=VALUE[,KEY=VALUE...]",
        ),
    ] = None,
    with_metadata: Annotated[
        bool,
        typer.Option(
            "--with-metadata",
            help="Print the record metadata after the document text.",
        ),
    ] = False,
    offset: Annotated[
        int,
        typer.Option(
            "--offset",
            min=0,
            help="Skip the first N lines of the document.",
            metavar="N",
        ),
    ] = 0,
    limit: Annotated[
        int | None,
        typer.Option(
            "--limit",
            min=1,
            help="Print at most N lines of the document.",
            metavar="L",
        ),
    ] = None,
) -> None:
    try:
        _run(
            lambda: handle_show(
                collection,
                selector=selector,
                where_str=where,
                with_metadata=with_metadata,
                offset=offset,
                limit=limit,
            )
        )
    except NotFoundError:
        _fail(f"Collection '{collection}' does not exist.")
    except ValueError as exc:
        _fail(str(exc))


# ------------------------------------------------------------------------------
# DELETE DATA
# ------------------------------------------------------------------------------
@app.command("del", help="Alias for delete.")
@app.command(
    "delete",
    help="Delete records from a collection using a metadata filter. Alias: del.",
)
def delete_records(
    collection: Annotated[
        str,
        typer.Argument(help="Name of the target collection."),
    ],
    where: Annotated[
        str,
        typer.Option(
            "--where",
            help=(
                "Metadata filter in the format <condition>=<value>. Values "
                "may contain '*' or '?' globs, e.g. 'file_name=docs/*.md'."
            ),
            metavar="CONDITION=VALUE",
        ),
    ],
) -> None:
    try:
        _run(lambda: handle_delete_records(collection, where))
    except NotFoundError:
        _fail(f"Collection '{collection}' does not exist.")
    except ValueError as exc:
        _fail(str(exc))
