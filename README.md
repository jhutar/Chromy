> [!CAUTION]
> This is fork of <https://github.com/mrosati84/Chromy> with some vibe-coded changes for my use-case.

<div align="center">
  <img src="logo.png" width="300" alt="Chromy logo: a detective evidence board" />

  # Chromy

  **A small local retrieval-augmented generation (RAG) CLI powered by Chroma.**
</div>

Chromy is a command-line utility for working with a local Chroma vector
database. It lets you create collections, ingest text files as chunked
embeddings, and run semantic similarity queries against stored documents. All
data is persisted locally, so a hosted database is not required. Chromy can also
be used by agentic coding tools through a skill (see the
[included example](./skills/chromy/SKILL.md)).

## Contents

- [What it does](#what-it-does)
- [Technology](#technology)
- [Codebase structure](#codebase-structure)
- [Installation](#installation)
- [Running the CLI](#running-the-cli)
- [Configuration](#configuration)
- [Commands](#commands)
- [How ingestion works](#how-ingestion-works)
- [Import metadata and filtering](#import-metadata-and-filtering)
- [Local development](#local-development)

## What it does

- manages local Chroma collections
- chunks files with `semchunk`
- generates embeddings with Chroma's default embedding function
- stores chunk text plus the source file's absolute path in metadata
- queries collections and prints readable results

## Requirements

- Python 3.12+
- a local environment able to install the project dependencies in `pyproject.toml`

## Technology

Chromy is a Python 3.12+ application packaged with setuptools and exposed as a
[Typer](https://typer.tiangolo.com/) command-line application. It stores vectors
in a persistent local [Chroma](https://www.trychroma.com/) database, uses
`semchunk` to split input, and uses Chroma's default embedding function to turn
chunks into vectors. `uv.lock` provides reproducible dependency resolution for
development and builds.

### Runtime libraries

- `chromadb` — persistent vector database used to store collections, embeddings, documents, and metadata.
- `openai` — declared for model and API integrations; the CLI does not call the
  OpenAI API directly.
- `pymupdf4llm` — declared for PDF-to-Markdown support; PDF ingestion is not yet
  wired into the text-only `import` command.
- `python-dotenv` — loads environment variables from local `.env` files.
- `rich` — provides styled terminal output and progress bars.
- `semchunk` — splits source documents into chunks before embedding.
- `tiktoken` — tokenization support used during chunking and embedding preparation.
- `transformers` — declared for model and tokenizer support; the CLI's current
  embedding implementation uses Chroma's default embedding function.
- `typer` — powers the CLI commands and argument parsing.

### Development libraries

- `mypy` — static type checking.
- `nuitka[onefile]` — builds standalone one-file executables.
- `pytest` — test runner for the project.
- `ruff` — linting and formatting.

## Codebase structure

```text
.
├── chromy/
│   ├── main.py                  # console entrypoint and .env loading
│   ├── cli.py                   # Typer commands, aliases, and CLI error handling
│   ├── chroma_functions.py      # Chroma client and collection/data operations
│   ├── utilities.py             # ingestion, querying, browsing, and text-file detection
│   ├── search.py               # BM25 and reciprocal rank fusion ranking
│   ├── output.py                # Rich terminal formatting
│   ├── errors.py                # shared application exceptions
│   ├── chunking/service.py      # semantic text chunking
│   ├── embedding/service.py     # Chroma default embedding integration
│   └── handlers/                # command-specific orchestration
├── skills/chromy/SKILL.md       # example coding-agent integration
├── tests/                       # pytest unit tests
├── pyproject.toml               # package metadata and tool configuration
├── uv.lock                      # locked dependency graph
├── romeo_and_juliet.txt         # sample text for manual runs and tests
└── logo.png                     # project logo used above
```

The usual execution path is `main.py` → `cli.py` → a command handler. Handlers
coordinate reusable operations from `utilities.py` and `chroma_functions.py`;
chunking and embedding remain isolated in their respective service modules.

## Installation

Clone the repository, enter it, and install the locked runtime and development
dependencies with [`uv`](https://docs.astral.sh/uv/):

```bash
git clone <repository-url>
cd Chromy
uv sync
```

Or with pip:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

## Build

Build the source distribution and wheel with `uv`:

```bash
uv build
```

The build artifacts are written to `dist/`.

## Install as a tool with uv

The project exposes a `chromy` command through the Python packaging entrypoint.
Install it as a standalone `uv` tool from the project directory:

```bash
uv tool install .
```

After installation, run the CLI directly:

```bash
chromy --help
```

To install from a built wheel instead:

```bash
uv build
uv tool install dist/chromy-1.1.0-py3-none-any.whl
```

During development, install the tool in editable mode so changes in the working
tree are picked up without reinstalling:

```bash
uv tool install --editable .
```

## Choosing an embedding model

By default every collection uses Chroma's bundled ONNX MiniLM embedder
(`all-MiniLM-L6-v2`, 384 dimensions). You can pick a different model per
collection at creation time with the sentence-transformers backend:

```bash
chromy create-collection my-collection --model default
chromy create-collection my-collection --model sentence-transformers:all-MiniLM-L6-v2
```

The embedding function is persisted with the collection and used for both
importing and querying. `list-collections` shows each collection's model.

These models do not report a maximum input length, so an explicit token limit
is required, which drives chunking for that collection:

```bash
chromy create-collection my-collection --model sentence-transformers:all-MiniLM-L6-v2 --max-tokens 512
```

The model and vector dimensions are fixed at creation time; changing the model
requires deleting and recreating the collection, then re-importing the data.

Install the sentence-transformers backend (pulls PyTorch, heavy):

```bash
uv sync --extra models
uv tool install '.[models]'     # standalone tool install with the model backend
```

> **Note:** When using a `sentence-transformers:<model>` collection, every run
> makes an online check to the Hugging Face Hub even though the model is cached
> locally. If you are not authenticated, the Hub replies with a warning header
> that Chromy prints, e.g.
> `Warning: You are sending unauthenticated requests to the HF Hub. ...`.
> To skip the Hub entirely and use only the local model cache, add
> `HF_HUB_OFFLINE=1` to your `.env` (see [Configuration](#configuration)).
> Do this after the model has been downloaded once, since offline mode fails
> instead of downloading when a model is missing from the cache.

## Running the CLI

The project entrypoint is available as the `chromy` command after installing the
tool:

```bash
chromy --help
```

You can also run it from the source tree without installing the tool:

```bash
uv run python -m chromy.main --help
```

## Configuration

`chromy.main` loads a local `.env` file via `python-dotenv`. No API key is
required for the current local embedding and storage workflow. If you want to
keep the database outside the working directory, add the optional setting below
to `.env` (which should remain uncommitted):

```dotenv
CHROMA_FOLDER=/absolute/path/to/a/parent-directory
```

Optionally, set `HF_HUB_OFFLINE=1` in `.env` to prevent sentence-transformers
models from contacting the Hugging Face Hub; models are then loaded from the
local cache only and the unauthenticated-request warning is suppressed (see
[Choosing an embedding model](#choosing-an-embedding-model)).

### Chroma storage location

By default, Chromy uses Chroma's default persistent location behavior (a local
`chroma/` directory based on your current working directory when you run the
command).

You can override this with `CHROMA_FOLDER` environment variable or with
`--chroma-folder` command line option.

- `CHROMA_FOLDER` must point to a **parent directory**.
- Chromy will store data in `<CHROMA_FOLDER>/chroma`.
- Relative paths are supported and are resolved from the current working directory.
- If `CHROMA_FOLDER` is set, it takes precedence over the default behavior.
- If the configured location is invalid or not writable, the command fails with an explicit error (no fallback to the default location).

Setting the variable once in `.zprofile` or `.profile` ensures a consistent usage of the variable.

Examples:

```bash
# absolute parent path
CHROMA_FOLDER=/tmp/chromy-data chromy list-collections

# relative parent path (resolved from current directory)
CHROMA_FOLDER=.local-data chromy create-collection notes
```

## Local development

After running `uv sync`, commands can be executed in the managed environment
without activating its virtual environment. A typical validation cycle is:

```bash
uv run pytest -q
uv run ruff check .
uv run ruff format --check .
uv run mypy chromy tests
uv build
```

### Running tests

Run the test suite with pytest:

```bash
uv run pytest -q
```

### Development checks

Run Ruff linting:

```bash
uv run ruff check .
```

Check Ruff formatting:

```bash
uv run ruff format --check .
```

Run static type checking with mypy:

```bash
uv run mypy chromy tests
```

## Commands

```text
list-collections | lc
create-collection <collection> | cc <collection>
delete-collection <collection> | dc <collection>
count <collection> | c <collection>
import <collection> <file> [<file> ...] [--metadata <key>=<value>[,...]] [--drop-chunks-without-alphanumerics] [--shorten-long-urls] | i <collection> <file> [<file> ...] [--metadata <key>=<value>[,...]] [--drop-chunks-without-alphanumerics] [--shorten-long-urls]
batch-import <collection> <directory> [--metadata-file <file>] [--drop-chunks-without-alphanumerics] [--shorten-long-urls] | bi <collection> <directory> [--metadata-file <file>] [--drop-chunks-without-alphanumerics] [--shorten-long-urls]
query <collection> <query_text> [--where <key>=<value>[,...]] [--n-results <n>] [--mode <keyword|semantic|hybrid>] [--post-grep <pattern>] | q <collection> <query_text> [--where <key>=<value>[,...]] [--n-results <n>] [--mode <keyword|semantic|hybrid>] [--post-grep <pattern>]
browse <collection> [--where <key>=<value>[,...]] [--grep <text>] [--from-time <iso>] [--to-time <iso>] [--sort <key>[:asc|desc]] [--format <table|ids|paths>] [--limit <n>]
show <collection> [<selector>] [--where <key>=<value>[,...]] [--with-metadata] [--offset <n>] [--limit <l>]
delete <collection> --where <key>=<value>[,...] | del <collection> --where <key>=<value>[,...]
```

### Aliases

- `lc` → `list-collections`
- `cc` → `create-collection`
- `dc` → `delete-collection`
- `c` → `count`
- `i` → `import`
- `bi` → `batch-import`
- `q` → `query`
- `del` → `delete`

### Examples

Create a collection:

```bash
chromy create-collection notes
# alias
chromy cc notes
```

Add one or more text files:

```bash
chromy import notes ./docs/example.txt
chromy import notes ./docs/intro.md ./docs/setup.md
chromy import notes *.md
# alias
chromy i notes ./docs/example.txt
```

Attach metadata to every chunk, overriding the document identity:

```bash
chromy import notes /tmp/randomname \
    --metadata ticket=PROJ-123,file_name=/files/PROJ-123.md
```

`--metadata` applies to a single import, so it requires exactly one file;
importing several files with `--metadata` is an error (see `batch-import`
for per-file metadata).

Drop junk chunks that contain no alphanumeric character (typically
punctuation-only fragments produced by overlong whitespace-free tokens
such as giant auto-generated URLs):

```bash
chromy import notes ./docs/example.txt --drop-chunks-without-alphanumerics
```

Shorten http(s) URLs longer than 100 characters to their first 100
characters plus `...` before chunking, so overlong whitespace-free URLs
do not produce junk chunks and giant embeddings:

```bash
chromy import notes ./docs/example.txt --shorten-long-urls
```

The same option is available for `batch-import`:

```bash
chromy batch-import notes ./docs --drop-chunks-without-alphanumerics
chromy batch-import notes ./docs --shorten-long-urls
```

Batch-import a directory of files with per-file metadata:

```bash
chromy batch-import notes ./docs \
    --metadata-file ./docs/metadata.txt
chromy batch-import notes ./docs   # no metadata
# alias
chromy bi notes ./docs
```

`metadata.txt` maps file names to comma-separated `key=value` pairs, one file
per line:

```text
file1.md ticket=PROJ-123,content_type=comment
file2.md ticket=PROJ-456
```

- Only the top level of the directory is scanned; subdirectories are an error.
- If a metadata file is given, every file in the directory (except the
  metadata file itself, if it lives inside the directory) must be listed, and
  every listed file must exist — otherwise the command fails before
  importing anything.
- Blank lines and `#` comment lines are ignored; a line's file name and
  metadata are separated by whitespace; values may contain `=` but not `,`.
- Duplicate file names in the metadata file are an error.

Import a large batch of files with `find`:

```bash
find ./docs -type f \( -name '*.md' -o -name '*.txt' \) -exec chromy import notes {} +
```

Count stored records:

```bash
chromy count notes
# alias
chromy c notes
```

Search the collection:

```bash
chromy query notes "How do I configure this project?"
# return more results (top-k) when the default is too small
chromy query notes "How do I configure this project?" --n-results 50
# short alias for --n-results
chromy query notes "How do I configure this project?" -n 50
# filter by metadata (multiple pairs are ANDed)
chromy query notes "what is the status?" --where ticket=PROJ-123
chromy query notes "any open items?" --where ticket=PROJ-123,content_type=comment
# glob wildcards in --where values
chromy query notes "any open items?" --where file_name=docs/*.md
# switch search mode (keyword / semantic / hybrid)
chromy query notes "PROJ-123 false positive" --mode keyword
chromy query notes "PROJ-123 false positive" --mode hybrid
# post-filter results by a regex over the full stored document text;
# ranking order is kept, non-matching results are dropped
chromy query notes "How do I configure this project?" --post-grep "KONFLUX-[0-9]+"
chromy query notes "How do I configure this project?" --post-grep "[sS]omething"
# alias
chromy q notes "How do I configure this project?"
```

Browse the collection without embedding search:

```bash
# table with id, metadata, char/word counts, and a one-line snippet
chromy browse notes
# metadata filter with a glob, combined with a plain-text grep
chromy browse notes --where channel=dev,file_name=*.md --grep KANARY-1234
# newest first, then take the ids for a list-then-read workflow
chromy browse notes --sort from_time:desc --limit 20 --format ids
# documents from December 2026 in channel dev
chromy browse notes --where channel=dev --from-time 2026-12-01 --to-time 2026-12-31
```

List collections:

```bash
chromy list-collections
# alias
chromy lc
```

Delete a collection:

```bash
chromy delete-collection notes
# alias
chromy dc notes
```

Show a full stored document (record id, file_name/URL, or a --where filter matching exactly one record):

```bash
chromy show notes 3f2b1a4e-...-9c8d
chromy show notes https://chat.example.com/thread/123
chromy show notes --where ticket=PROJ-123 --with-metadata
chromy show notes 3f2b1a4e-...-9c8d --offset 40 --limit 20
```

Delete records by metadata (all pairs must match, AND; globs work here too):

```bash
chromy delete notes --where file_name=/absolute/path/to/docs/example.txt
chromy delete notes --where ticket=PROJ-123,content_type=stale
chromy delete notes --where file_name=docs/*.md
# alias
chromy del notes --where file_name=/absolute/path/to/docs/example.txt
```

## How ingestion works

When you run `import`, each file is:

1. read from disk
2. split into chunks sized for the collection's embedding model
3. embedded with the collection's embedding model
4. inserted into the target collection with the source file's absolute path stored
   in the `file_name` metadata field, plus any extra `--metadata` pairs.

Importing the same absolute path again replaces that file's existing records in
the collection (delete-then-add). Query results include the stored document
chunk, its ID, distance, and the `file_name` and any extra metadata fields when
available.

## Import metadata and filtering

### `import --metadata`

Attach comma-separated `key=value` pairs to the chunks of the imported file.
`--metadata` requires exactly one file — for per-file metadata across a
directory, use `batch-import`:

```bash
chromy import tasks /tmp/tmp.123abc --metadata task_id=PROJ-123,file_name=/files/PROJ-123.md
```

- By default, `file_name` key is taken from actual file name.
- The reserved `file_name` key overrides the document's logical identity: the
  value becomes the chunk-replacement key and the stored `file_name` metadata
  instead of the real absolute path. It is stored verbatim — it is a logical
  identity (`/files/PROJ-123.md`, not necessarily a real file) — and must be
  unique within a collection.
- All non-reserved keys pass through to each chunk's metadata and are returned
  by `query`.
- Keys and values are trimmed; duplicate keys resolve to the last occurrence.
- Values are stored as strings only, so filtering via `--where` is exact string
  match; numeric or range comparisons are not supported.
- A literal comma inside a value is not supported.
- **Important:** two unrelated files imported with the same `file_name` override are
  the same logical document — importing the second replaces the first's chunks
  (the same delete-then-add behavior as re-importing one absolute path). This is
  intentional.

### `query --where` and `delete --where`

Filter results or records by metadata with comma-separated `key=value` pairs;
two or more pairs are combined with AND semantics:

```bash
chromy query tasks "what is the status?" --where task_id=PROJ-123
chromy delete tasks --where task_id=PROJ-123,content_type=stale
```

- Parsing rules match `--metadata` (trimming, last-wins, malformed entries
  rejected with exit code 1).
- A value containing `*` or `?` is a glob pattern matched in memory
  (e.g. `file_name=docs/*.md` matches `docs/example.md`); other values are
  exact string matches passed to the database.
- `query` without `--where` queries the whole database.
- `delete` still requires `--where` and now accepts multiple pairs.

### `query --n-results`

Control how many best-matching documents `query` returns (top-k). The default
keeps today's behavior; larger values trade a bit of precision for recall and
cost little on a local, single-user database:

```bash
chromy query notes "How do I configure this project?" --n-results 50
# alias
chromy q notes "How do I configure this project?" -n 50
# combines with --where
chromy query tasks "what is the status?" --where task_id=PROJ-123 --n-results 50
```

- Every result shows its number, distance, and metadata, so longer result
  lists stay readable.

### `query --mode`

Choose how `query` matches documents. The default (`semantic`) preserves the
original behavior:

- `keyword` — exact text matching with BM25, the classic ranking algorithm
  used by search engines like Lucene/Elasticsearch. It counts how often your
  search terms appear in a document and weighs rare terms higher than common
  ones. Use it for exact names, identifiers, or error strings.
- `semantic` — vector search (the default). Matches the *meaning* of the
  query, so "car" can match "vehicle", but it can miss literal keyword
  matches and ranks approximately. Use it for fuzzy "what was that about X"
  questions.
- `hybrid` — runs both and merges the two rankings with Reciprocal Rank
  Fusion (RRF): each document earns `1/(60 + rank)` points from each ranking
  it appears in, so documents that rank well in *either* list score high.
  Recommended for general search, especially when the query may use different
  words than the documents (vocabulary mismatch).

In `keyword` and `hybrid` modes the `distance` field shown per result is a
relevance score (higher is better) instead of a vector distance. `--where`
filtering and `--n-results` work in all modes.

```bash
chromy query notes "PROJ-123 connection refused" --mode keyword
chromy query notes "why did the detector flag that incident?" --mode hybrid
# combines with --where and --n-results
chromy query tasks "PROJ-123" --mode keyword --where task_id=PROJ-123 -n 5
```

### `query --post-grep`

Post-filter `query` results with a regex over the full stored document text
(the chunks ingested, not just the preview shown in results). Use it when you
know an exact word, identifier, or phrase that must appear — an error string,
a handle like `@somebody`, a ticket ID — but do not want to drop semantic
ranking:

```bash
# keep only results mentioning any Konflux ticket
chromy query notes "detector incident" --post-grep "KONFLUX-[0-9]+"
# regex works, e.g. match both spellings
chromy query notes "How do I configure this?" --post-grep "[sS]omething"
# plain substring match works too (every plain string is a valid regex)
chromy query notes "How do I configure this?" --post-grep kanary
```

- The filter runs *after* the search: ranking order is preserved and
  non-matching results are simply dropped.
- For the pool of candidates the search first retrieves at least
  `max(100, 5 x --n-results)` results, then keeps the top `--n-results`
  survivors.
- `--where` filtering, `--n-results`, and `--mode` all combine with
  `--post-grep`; an invalid pattern fails with exit code 1.

### `browse`

Enumerate documents in a collection without any embedding search — a simple
searchable table over the collection metadata and raw text, like `ls` + `grep`
for the database. Unlike `query`, no embedding model is loaded, so it works
fully offline and is fast:

```bash
# table with id, file_name, from_time, char/word counts, and a snippet
chromy browse notes
# metadata filter with a glob, combined with a plain-text grep
chromy browse notes --where channel=dev,file_name=*.md --grep KANARY-1234
# newest first
chromy browse notes --sort from_time:desc
# documents from December 2026 in channel dev
chromy browse notes --where channel=dev --from-time 2026-12-01 --to-time 2026-12-31
# ids only, for a list-then-read workflow
chromy browse notes --format ids --limit 20
# unique file_name values only
chromy browse notes --format paths
```

- `--where` uses the same parsing and glob support as `query --where` and
  `delete --where` (multiple pairs are ANDed).
- `--grep TEXT` keeps only documents whose full stored text contains the
  given plain substring — the exact word you remember (`kanary`,
  `@somebody`, `KANARY-1234`) becomes a usable filter without any model.
- `--from-time`/`--to-time` filter on the `from_time` metadata field with
  ISO 8601 values (e.g. `2026-12-01` or `2026-12-01T00:00:00`); records
  without a parseable `from_time` are excluded when a bound is given.
- `--sort KEY[:asc|desc]` sorts by any metadata key (ascending by default);
  rows missing the key sort last.
- `--format table` (default) shows id, `file_name`, `from_time` (when
  present), char/word counts, and a one-line snippet; `--format ids` prints
  record ids and `--format paths` unique `file_name` values, one per line.
- `--limit N` truncates the output after sorting.
- All filters combine; malformed `--where`, `--from-time`, `--to-time`, or
  `--sort` values fail with exit code 1.

### `show`

Print one stored document in full — `cat` for database documents. Combined
with `browse --format ids` it enables the two-step search workflow: list
candidate records, then read them completely. No embedding model is loaded,
so it works offline and is fast:

```bash
# by record id
chromy show notes 3f2b1a4e-...-9c8d
# by exact file_name metadata, e.g. the source URL of a chat thread
chromy show notes https://chat.example.com/thread/123
# by a --where filter that must match exactly one record
chromy show notes --where ticket=PROJ-123
```

- The selector matches a record id first, then the exact `file_name`
  metadata value. A pasted source URL works when the ingest flow stored it
  as `file_name`.
- `--where KEY=VALUE[,...]` uses the same parsing and glob support as
  `query --where` and `browse --where`; when it matches multiple records,
  the command fails with exit code 1 and lists the matching ids so you can
  pick one. It also fails with exit code 1 when nothing matches.
- `--with-metadata` prints the record metadata after the document text.
- `--offset N` skips the first N lines and `--limit L` prints at most L
  lines, for very large documents (e.g. `--offset 40 --limit 20` to read
  messages 41–60 of a 60-message thread).

## Notes

- by default, collections are stored in a local persistent Chroma database in the current directory
- set `CHROMA_FOLDER` to override the parent location; Chromy will use `<CHROMA_FOLDER>/chroma`
- `import` requires the target collection to already exist
- `import` accepts one or more text-file paths; directories, missing files, and
  files detected as non-text are reported as failures
- unquoted glob patterns such as `*.md` are expanded by the shell before `chromy` starts
- quoted glob patterns such as `"*.md"` are treated as literal paths and are not expanded by `chromy`
- unmatched unquoted globs may behave differently by shell: `zsh` commonly fails before `chromy` starts, while `bash` may pass the literal pattern through depending on shell settings
- the CLI reports file-specific import failures and continues with the remaining files
- when importing multiple files in an interactive terminal, the CLI shows a Rich progress bar
