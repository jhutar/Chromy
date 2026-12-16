from __future__ import annotations

import io
import unittest
from collections.abc import Sequence

from chromadb import QueryResult
from rich.console import Console

from chromy.output import BrowseFormat, format_browse_rows, format_query_result


def _render(result: QueryResult) -> str:
    lines = format_query_result(result)
    return "\n".join(str(line) for line in lines)


def _render_lines(lines: Sequence[object]) -> str:
    """Render rich lines (including Table objects) to plain text."""

    buffer = io.StringIO()
    console = Console(file=buffer, width=300)
    for line in lines:
        console.print(line)
    return buffer.getvalue()


class FormatQueryResultTests(unittest.TestCase):
    def test_renders_extra_metadata_fields(self) -> None:
        result: QueryResult = {
            "ids": [["1"]],
            "documents": [["chunk text"]],
            "distances": [[0.5]],
            "metadatas": [
                [
                    {
                        "file_name": "/tmp/x",
                        "ticket": "PROJ-123",
                        "content_type": "comment",
                    }
                ]
            ],
            "embeddings": None,
            "uris": None,
            "data": None,
            "included": ["documents", "metadatas", "distances"],
        }

        rendered = _render(result)

        self.assertIn("file_name\t/tmp/x", rendered)
        self.assertIn("content_type\tcomment", rendered)
        self.assertIn("ticket\tPROJ-123", rendered)

    def test_extra_metadata_fields_sorted_after_file_name(self) -> None:
        result: QueryResult = {
            "ids": [["1"]],
            "documents": [["chunk text"]],
            "distances": [[0.5]],
            "metadatas": [[{"zeta": "z", "alpha": "a", "file_name": "/tmp/x"}]],
            "embeddings": None,
            "uris": None,
            "data": None,
            "included": ["documents", "metadatas", "distances"],
        }

        rendered = _render(result)
        file_name_index = rendered.index("file_name\t/tmp/x")
        alpha_index = rendered.index("alpha\ta")
        zeta_index = rendered.index("zeta\tz")

        self.assertLess(alpha_index, zeta_index)
        self.assertLess(file_name_index, alpha_index)

    def test_no_metadata_fields_when_metadatas_empty(self) -> None:
        result: QueryResult = {
            "ids": [["1"]],
            "documents": [["chunk text"]],
            "distances": [[0.5]],
            "metadatas": [[{}]],
            "embeddings": None,
            "uris": None,
            "data": None,
            "included": ["documents", "metadatas", "distances"],
        }

        rendered = _render(result)

        self.assertIn("chunk text", rendered)
        self.assertNotIn("file_name", rendered)

    def test_no_results_returns_notice(self) -> None:
        result: QueryResult = {
            "ids": [[]],
            "documents": [[]],
            "distances": [[]],
            "metadatas": [[]],
            "embeddings": None,
            "uris": None,
            "data": None,
            "included": ["documents", "metadatas", "distances"],
        }

        rendered = _render(result)

        self.assertEqual(rendered, "No results found.")


if __name__ == "__main__":
    unittest.main()


class FormatBrowseRowsTests(unittest.TestCase):
    def _rows(self) -> list[tuple[str, str, dict[str, str]]]:
        return [
            (
                "id-1",
                "First  chunk text\nwith newlines everywhere in it",
                {
                    "file_name": "/docs/a.md",
                    "from_time": "2026-12-02",
                },
            ),
            (
                "id-2",
                "Second document text that is short",
                {"file_name": "/docs/b.txt"},
            ),
        ]

    def test_table_shows_counts_snippet_and_from_time(self) -> None:
        lines = format_browse_rows(self._rows(), BrowseFormat.TABLE)
        rendered = _render_lines(lines)

        self.assertIn("id-1", rendered)
        self.assertIn("/docs/a.md", rendered)
        self.assertIn("2026-12-02", rendered)
        self.assertIn("chars", rendered)
        self.assertIn("words", rendered)
        # Newlines are collapsed into the one-line snippet.
        self.assertIn("First chunk text with newlines everywhere in it", rendered)

    def test_ids_format_prints_one_id_per_row(self) -> None:
        lines = format_browse_rows(self._rows(), BrowseFormat.IDS)

        self.assertEqual([str(line) for line in lines], ["id-1", "id-2"])

    def test_paths_format_prints_unique_file_names(self) -> None:
        rows = self._rows() + [
            ("id-3", "duplicate path", {"file_name": "/docs/a.md"}),
        ]

        lines = format_browse_rows(rows, BrowseFormat.PATHS)

        self.assertEqual(
            [str(line) for line in lines],
            ["/docs/a.md", "/docs/b.txt"],
        )

    def test_snippet_is_truncated(self) -> None:
        rows = [("id-1", "x" * 200, {"file_name": "a"})]

        lines = format_browse_rows(rows, BrowseFormat.TABLE)
        rendered = _render_lines(lines)

        self.assertIn("…", rendered)
        self.assertNotIn("x" * 100, rendered)
