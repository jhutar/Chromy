from __future__ import annotations

import io
import tempfile
import unittest
from collections.abc import Callable
from contextlib import redirect_stdout
from pathlib import Path
from typing import TypeVar
from unittest.mock import MagicMock, patch

from chromy.errors import EmbeddingFunctionError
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

CommandT = TypeVar("CommandT")


class HandlerTests(unittest.TestCase):
    @staticmethod
    def _fixture_path(path: str) -> str:
        return str(Path(path).resolve())

    def test_list_collections_prints_empty_message(self) -> None:
        with patch(
            "chromy.handlers.list_collections.list_collections", return_value=[]
        ):
            exit_code, output = _capture_output(
                handle_list_collections,
            )

        self.assertEqual(exit_code, 0)
        self.assertEqual(output, "No collections found.\n")

    def test_list_collections_prints_collection_names(self) -> None:
        with patch(
            "chromy.handlers.list_collections.list_collections",
            return_value=[
                ("notes", "default"),
                ("plays", "sentence-transformers:my-model"),
            ],
        ):
            exit_code, output = _capture_output(
                handle_list_collections,
            )

        self.assertEqual(exit_code, 0)
        self.assertIn("notes", output)
        self.assertIn("plays", output)
        self.assertIn("default", output)
        self.assertIn("sentence-transformers:my-model", output)

    def test_create_collection_uses_typed_input(self) -> None:
        with patch(
            "chromy.handlers.create_collection.create_collection",
            return_value="notes",
        ) as create_collection:
            exit_code, output = _capture_output(
                handle_create_collection,
                "notes",
            )

        create_collection.assert_called_once_with(
            "notes",
            model="default",
            max_tokens=None,
        )
        self.assertEqual(exit_code, 0)
        self.assertEqual(
            output,
            "Created: collection 'notes' with embedding model 'default'.\n",
        )

    def test_create_collection_passes_model_and_max_tokens(self) -> None:
        with patch(
            "chromy.handlers.create_collection.create_collection",
            return_value="notes",
        ) as create_collection:
            exit_code, output = _capture_output(
                handle_create_collection,
                "notes",
                "sentence-transformers:mini",
                512,
            )

        create_collection.assert_called_once_with(
            "notes",
            model="sentence-transformers:mini",
            max_tokens=512,
        )
        self.assertEqual(exit_code, 0)
        self.assertEqual(
            output,
            "Created: collection 'notes' with embedding model "
            "'sentence-transformers:mini'.\n",
        )

    def test_delete_collection_uses_typed_input(self) -> None:
        with patch("chromy.handlers.delete_collection.delete_collection") as delete:
            exit_code, output = _capture_output(
                handle_delete_collection,
                "notes",
            )

        delete.assert_called_once_with("notes")
        self.assertEqual(exit_code, 0)
        self.assertEqual(output, "Deleted collection 'notes'.\n")

    def test_count_collection_uses_typed_input(self) -> None:
        with patch(
            "chromy.handlers.count_collection.count_collection",
            return_value=7,
        ) as count:
            exit_code, output = _capture_output(
                handle_count_collection,
                "notes",
            )

        count.assert_called_once_with("notes")
        self.assertEqual(exit_code, 0)
        self.assertEqual(output, "The 'notes' collection contains 7 records.\n")

    def test_import_data_fails_fast_when_model_context_unavailable(self) -> None:
        with (
            patch(
                "chromy.handlers.import_data.get_collection_embedding_context",
                side_effect=EmbeddingFunctionError("no token budget"),
            ),
            self.assertRaises(EmbeddingFunctionError),
        ):
            _capture_output(handle_import, "notes", ["romeo_and_juliet.txt"])

    def test_import_data_uses_typed_input(self) -> None:
        with (
            patch(
                "chromy.handlers.import_data.get_collection_embedding_context",
                return_value=("EMBEDDER", 204),
            ),
            patch(
                "chromy.handlers.import_data.ingest_file",
                return_value=3,
            ) as ingest_file,
        ):
            exit_code, output = _capture_output(
                handle_import,
                "notes",
                ["romeo_and_juliet.txt"],
            )

        ingest_file.assert_called_once_with(
            "notes",
            self._fixture_path("romeo_and_juliet.txt"),
            None,
            embedding_function="EMBEDDER",
            chunk_size=204,
            drop_chunks_without_alphanumerics=False,
            shorten_long_urls=False,
        )
        self.assertEqual(exit_code, 0)
        self.assertEqual(
            output,
            "Added 3 records from 'romeo_and_juliet.txt' to collection 'notes'.\n"
            "Imported 1 file(s) successfully; 0 failed.\n",
        )

    def test_import_data_passes_metadata_to_every_file(self) -> None:
        with (
            patch(
                "chromy.handlers.import_data.get_collection_embedding_context",
                return_value=("EMBEDDER", 204),
            ),
            patch(
                "chromy.handlers.import_data.ingest_file",
                return_value=3,
            ) as ingest_file,
        ):
            exit_code, output = _capture_output(
                handle_import,
                "notes",
                ["romeo_and_juliet.txt"],
                "ticket=PROJ-123,file_name=/files/PROJ-123.md",
            )

        ingest_file.assert_called_once_with(
            "notes",
            self._fixture_path("romeo_and_juliet.txt"),
            {"ticket": "PROJ-123", "file_name": "/files/PROJ-123.md"},
            embedding_function="EMBEDDER",
            chunk_size=204,
            drop_chunks_without_alphanumerics=False,
            shorten_long_urls=False,
        )
        self.assertEqual(exit_code, 0)
        self.assertEqual(
            output,
            "Added 3 records from 'romeo_and_juliet.txt' to collection 'notes'.\n"
            "Imported 1 file(s) successfully; 0 failed.\n",
        )

    def test_import_data_rejects_metadata_with_multiple_files(self) -> None:
        with self.assertRaisesRegex(
            ValueError,
            "--metadata is only supported when importing exactly one file.",
        ):
            _capture_output(
                handle_import,
                "notes",
                ["romeo_and_juliet.txt", "README.md"],
                "ticket=PROJ-123",
            )

    def test_import_data_passes_drop_chunks_without_alphanumerics(self) -> None:
        with (
            patch(
                "chromy.handlers.import_data.get_collection_embedding_context",
                return_value=("EMBEDDER", 204),
            ),
            patch(
                "chromy.handlers.import_data.ingest_file",
                return_value=3,
            ) as ingest_file,
        ):
            _capture_output(
                handle_import,
                "notes",
                ["romeo_and_juliet.txt"],
                None,
                True,
            )

        ingest_file.assert_called_once_with(
            "notes",
            self._fixture_path("romeo_and_juliet.txt"),
            None,
            embedding_function="EMBEDDER",
            chunk_size=204,
            drop_chunks_without_alphanumerics=True,
            shorten_long_urls=False,
        )

    def test_import_data_passes_shorten_long_urls(self) -> None:
        with (
            patch(
                "chromy.handlers.import_data.get_collection_embedding_context",
                return_value=("EMBEDDER", 204),
            ),
            patch(
                "chromy.handlers.import_data.ingest_file",
                return_value=3,
            ) as ingest_file,
        ):
            _capture_output(
                handle_import,
                "notes",
                ["romeo_and_juliet.txt"],
                None,
                False,
                True,
            )

        ingest_file.assert_called_once_with(
            "notes",
            self._fixture_path("romeo_and_juliet.txt"),
            None,
            embedding_function="EMBEDDER",
            chunk_size=204,
            drop_chunks_without_alphanumerics=False,
            shorten_long_urls=True,
        )

    def test_import_data_parse_error_aborts_run(self) -> None:
        with self.assertRaisesRegex(ValueError, "Invalid --metadata value"):
            _capture_output(
                handle_import,
                "notes",
                ["romeo_and_juliet.txt"],
                "ticket",
            )

    def test_import_data_continues_after_missing_file(self) -> None:
        with (
            patch(
                "chromy.handlers.import_data.get_collection_embedding_context",
                return_value=("EMBEDDER", 204),
            ),
            patch(
                "chromy.handlers.import_data.ingest_file",
                return_value=3,
            ) as ingest_file,
        ):
            exit_code, output = _capture_output(
                handle_import,
                "notes",
                ["missing.txt", "romeo_and_juliet.txt"],
            )

        ingest_file.assert_called_once_with(
            "notes",
            self._fixture_path("romeo_and_juliet.txt"),
            None,
            embedding_function="EMBEDDER",
            chunk_size=204,
            drop_chunks_without_alphanumerics=False,
            shorten_long_urls=False,
        )
        self.assertEqual(exit_code, 1)
        self.assertEqual(
            output,
            "Error: The file 'missing.txt' was not found.\n"
            "Added 3 records from 'romeo_and_juliet.txt' to collection 'notes'.\n"
            "Imported 1 file(s) successfully; 1 failed.\n",
        )

    def test_import_data_rejects_non_text_files(self) -> None:
        with (
            patch(
                "chromy.handlers.import_data.get_collection_embedding_context",
                return_value=("EMBEDDER", 204),
            ),
            patch(
                "chromy.handlers.import_data.is_probably_text_file",
                return_value=False,
            ),
        ):
            exit_code, output = _capture_output(
                handle_import,
                "notes",
                ["romeo_and_juliet.txt"],
            )

        self.assertEqual(exit_code, 1)
        self.assertEqual(
            output,
            "Error: The file 'romeo_and_juliet.txt' is not a text file.\n"
            "Imported 0 file(s) successfully; 1 failed.\n",
        )

    def test_import_data_deduplicates_files(self) -> None:
        with (
            patch(
                "chromy.handlers.import_data.get_collection_embedding_context",
                return_value=("EMBEDDER", 204),
            ),
            patch(
                "chromy.handlers.import_data.ingest_file",
                return_value=3,
            ) as ingest_file,
        ):
            exit_code, output = _capture_output(
                handle_import,
                "notes",
                ["README.md", "./README.md"],
            )

        ingest_file.assert_called_once_with(
            "notes",
            self._fixture_path("README.md"),
            None,
            embedding_function="EMBEDDER",
            chunk_size=204,
            drop_chunks_without_alphanumerics=False,
            shorten_long_urls=False,
        )
        self.assertEqual(exit_code, 0)
        self.assertEqual(
            output,
            "Added 3 records from 'README.md' to collection 'notes'.\n"
            "Imported 1 file(s) successfully; 0 failed.\n",
        )

    def test_import_data_suppresses_per_file_output_with_progress(self) -> None:
        progress = MagicMock()
        progress.__enter__.return_value = progress
        progress.__exit__.return_value = None
        progress.console.print = print
        progress.add_task.return_value = 1

        with (
            patch("chromy.handlers.import_data.ingest_file", side_effect=[3, 2]),
            patch(
                "chromy.handlers.import_data.get_collection_embedding_context",
                return_value=("EMBEDDER", 204),
            ),
            patch(
                "chromy.handlers.import_data._should_show_progress",
                return_value=True,
            ),
            patch("chromy.handlers.import_data.Progress", return_value=progress),
        ):
            exit_code, output = _capture_output(
                handle_import,
                "notes",
                ["romeo_and_juliet.txt", "README.md"],
            )

        self.assertEqual(exit_code, 0)
        self.assertEqual(output, "Imported 2 file(s) successfully; 0 failed.\n")

    def test_import_data_truncates_long_file_names_in_progress(self) -> None:
        progress = MagicMock()
        progress.__enter__.return_value = progress
        progress.__exit__.return_value = None
        progress.console.print = print
        progress.add_task.return_value = 1

        with (
            patch(
                "chromy.handlers.import_data._get_absolute_path",
                side_effect=[
                    "/tmp/this_is_a_very_long_file_name.txt",
                    self._fixture_path("README.md"),
                    "/tmp/this_is_a_very_long_file_name.txt",
                    self._fixture_path("README.md"),
                ],
            ),
            patch("chromy.handlers.import_data._import_one", return_value=3),
            patch(
                "chromy.handlers.import_data.get_collection_embedding_context",
                return_value=("EMBEDDER", 204),
            ),
            patch(
                "chromy.handlers.import_data._should_show_progress",
                return_value=True,
            ),
            patch("chromy.handlers.import_data.Progress", return_value=progress),
        ):
            handle_import(
                "notes",
                ["this_is_a_very_long_file_name.txt", "README.md"],
            )

        progress.update.assert_any_call(
            1,
            description="Importing [bold]this_is_a_very_lo...[/]...",
        )

    def test_query_uses_typed_input(self) -> None:
        query_result = {"ids": [["1"]], "documents": [["hello"]]}
        with (
            patch("chromy.handlers.query.run_query", return_value=query_result) as run,
            patch(
                "chromy.handlers.query.format_query_result",
                return_value=["Query results:", "1"],
            ) as format_result,
        ):
            exit_code, output = _capture_output(
                handle_query,
                "notes",
                "hello",
            )

        run.assert_called_once_with("notes", "hello", None, None, "semantic", None)
        format_result.assert_called_once_with(query_result)
        self.assertEqual(exit_code, 0)
        self.assertEqual(output, "Query results:\n1\n")

    def test_query_passes_n_results(self) -> None:
        query_result = {"ids": [["1"]], "documents": [["hello"]]}
        with (
            patch("chromy.handlers.query.run_query", return_value=query_result) as run,
            patch(
                "chromy.handlers.query.format_query_result",
                return_value=["Query results:", "1"],
            ),
        ):
            exit_code, _ = _capture_output(
                handle_query,
                "notes",
                "hello",
                None,
                25,
            )

        run.assert_called_once_with("notes", "hello", None, 25, "semantic", None)
        self.assertEqual(exit_code, 0)

    def test_query_passes_where_filter(self) -> None:
        query_result = {"ids": [["1"]], "documents": [["hello"]]}
        with (
            patch("chromy.handlers.query.run_query", return_value=query_result) as run,
            patch(
                "chromy.handlers.query.format_query_result",
                return_value=["Query results:", "1"],
            ) as format_result,
        ):
            exit_code, output = _capture_output(
                handle_query,
                "notes",
                "hello",
                "ticket=PROJ-123,content_type=comment",
            )

        run.assert_called_once_with(
            "notes",
            "hello",
            {"ticket": "PROJ-123", "content_type": "comment"},
            None,
            "semantic",
            None,
        )
        format_result.assert_called_once_with(query_result)
        self.assertEqual(exit_code, 0)
        self.assertEqual(output, "Query results:\n1\n")

    def test_query_parse_error_propagates(self) -> None:
        with self.assertRaisesRegex(ValueError, "Invalid --where value"):
            _capture_output(
                handle_query,
                "notes",
                "hello",
                "ticket",
            )

    def test_query_passes_mode(self) -> None:
        query_result = {"ids": [["1"]], "documents": [["hello"]]}
        with (
            patch("chromy.handlers.query.run_query", return_value=query_result) as run,
            patch(
                "chromy.handlers.query.format_query_result",
                return_value=["Query results:", "1"],
            ),
        ):
            exit_code, _ = _capture_output(
                handle_query,
                "notes",
                "hello",
                None,
                None,
                "hybrid",
            )

        run.assert_called_once_with("notes", "hello", None, None, "hybrid", None)
        self.assertEqual(exit_code, 0)

    def test_query_passes_post_grep(self) -> None:
        query_result = {"ids": [["1"]], "documents": [["hello"]]}
        with (
            patch("chromy.handlers.query.run_query", return_value=query_result) as run,
            patch(
                "chromy.handlers.query.format_query_result",
                return_value=["Query results:", "1"],
            ),
        ):
            exit_code, _ = _capture_output(
                handle_query,
                "notes",
                "hello",
                None,
                None,
                "semantic",
                "[sS]omething",
            )

        run.assert_called_once_with(
            "notes", "hello", None, None, "semantic", "[sS]omething"
        )
        self.assertEqual(exit_code, 0)

    def test_delete_records_parses_where_filter(self) -> None:
        with patch(
            "chromy.handlers.delete_collection.delete_data",
            return_value=2,
        ) as delete_data:
            exit_code, output = _capture_output(
                handle_delete_records,
                "notes",
                " file_name = play.txt ",
            )

        delete_data.assert_called_once_with("notes", {"file_name": "play.txt"})
        self.assertEqual(exit_code, 0)
        self.assertEqual(
            output,
            "Deleted 2 record(s) from collection 'notes' where file_name=play.txt.\n",
        )

    def test_delete_records_supports_multiple_pairs(self) -> None:
        with patch(
            "chromy.handlers.delete_collection.delete_data",
            return_value=2,
        ) as delete_data:
            exit_code, output = _capture_output(
                handle_delete_records,
                "notes",
                "a=1,b=sub=2",
            )

        delete_data.assert_called_once_with(
            "notes",
            {"a": "1", "b": "sub=2"},
        )
        self.assertEqual(exit_code, 0)
        self.assertEqual(
            output,
            "Deleted 2 record(s) from collection 'notes' where a=1, b=sub=2.\n",
        )

    def test_delete_records_rejects_invalid_where_filter(self) -> None:
        with self.assertRaisesRegex(
            ValueError,
            "Invalid --where value. Expected comma-separated <key>=<value> pairs.",
        ):
            handle_delete_records("notes", "file_name")


class BatchImportHandlerTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.directory = Path(self._tmp.name)

    def _write(self, name: str, content: str = "text") -> Path:
        path = self.directory / name
        path.write_text(content, encoding="utf-8")
        return path

    def _write_metadata_file(self, content: str, name: str = "meta.txt") -> Path:
        path = self.directory / name
        path.write_text(content, encoding="utf-8")
        return path

    def test_batch_import_uses_typed_input(self) -> None:
        self._write("a.md")
        self._write("b.md")
        metadata_file = self._write_metadata_file("a.md ticket=A\nb.md ticket=B\n")

        with (
            patch(
                "chromy.handlers.batch_import_data.get_collection_embedding_context",
                return_value=("EMBEDDER", 204),
            ),
            patch(
                "chromy.handlers.import_data.ingest_file",
                return_value=3,
            ) as ingest_file,
        ):
            exit_code, output = _capture_output(
                handle_batch_import,
                "notes",
                str(self.directory),
                str(metadata_file),
            )

        ingest_file.assert_any_call(
            "notes",
            str(self.directory / "a.md"),
            {"ticket": "A"},
            embedding_function="EMBEDDER",
            chunk_size=204,
            drop_chunks_without_alphanumerics=False,
            shorten_long_urls=False,
        )
        ingest_file.assert_any_call(
            "notes",
            str(self.directory / "b.md"),
            {"ticket": "B"},
            embedding_function="EMBEDDER",
            chunk_size=204,
            drop_chunks_without_alphanumerics=False,
            shorten_long_urls=False,
        )
        self.assertEqual(ingest_file.call_count, 2)
        self.assertEqual(exit_code, 0)
        self.assertIn("Imported 2 file(s) successfully; 0 failed.", output)

    def test_batch_import_without_metadata_file(self) -> None:
        self._write("a.md")

        with (
            patch(
                "chromy.handlers.batch_import_data.get_collection_embedding_context",
                return_value=("EMBEDDER", 204),
            ),
            patch(
                "chromy.handlers.import_data.ingest_file",
                return_value=3,
            ) as ingest_file,
        ):
            exit_code, _ = _capture_output(
                handle_batch_import,
                "notes",
                str(self.directory),
            )

        ingest_file.assert_called_once_with(
            "notes",
            str(self.directory / "a.md"),
            None,
            embedding_function="EMBEDDER",
            chunk_size=204,
            drop_chunks_without_alphanumerics=False,
            shorten_long_urls=False,
        )
        self.assertEqual(exit_code, 0)

    def test_batch_import_passes_shorten_long_urls(self) -> None:
        self._write("a.md")

        with (
            patch(
                "chromy.handlers.batch_import_data.get_collection_embedding_context",
                return_value=("EMBEDDER", 204),
            ),
            patch(
                "chromy.handlers.import_data.ingest_file",
                return_value=3,
            ) as ingest_file,
        ):
            exit_code, _ = _capture_output(
                handle_batch_import,
                "notes",
                str(self.directory),
                None,
                False,
                True,
            )

        ingest_file.assert_called_once_with(
            "notes",
            str(self.directory / "a.md"),
            None,
            embedding_function="EMBEDDER",
            chunk_size=204,
            drop_chunks_without_alphanumerics=False,
            shorten_long_urls=True,
        )
        self.assertEqual(exit_code, 0)

    def test_batch_import_passes_drop_chunks_without_alphanumerics(self) -> None:
        self._write("a.md")

        with (
            patch(
                "chromy.handlers.batch_import_data.get_collection_embedding_context",
                return_value=("EMBEDDER", 204),
            ),
            patch(
                "chromy.handlers.import_data.ingest_file",
                return_value=3,
            ) as ingest_file,
        ):
            exit_code, _ = _capture_output(
                handle_batch_import,
                "notes",
                str(self.directory),
                None,
                True,
            )

        ingest_file.assert_called_once_with(
            "notes",
            str(self.directory / "a.md"),
            None,
            embedding_function="EMBEDDER",
            chunk_size=204,
            drop_chunks_without_alphanumerics=True,
            shorten_long_urls=False,
        )
        self.assertEqual(exit_code, 0)

    def test_batch_import_excludes_metadata_file_in_directory(self) -> None:
        self._write("a.md")
        self._write_metadata_file("a.md ticket=A\n")

        with (
            patch(
                "chromy.handlers.batch_import_data.get_collection_embedding_context",
                return_value=("EMBEDDER", 204),
            ),
            patch(
                "chromy.handlers.import_data.ingest_file",
                return_value=3,
            ) as ingest_file,
        ):
            exit_code, _ = _capture_output(
                handle_batch_import,
                "notes",
                str(self.directory),
                str(self.directory / "meta.txt"),
            )

        ingest_file.assert_called_once()
        self.assertEqual(exit_code, 0)

    def test_batch_import_rejects_subdirectory(self) -> None:
        self._write("a.md")
        (self.directory / "sub").mkdir()

        with self.assertRaisesRegex(
            ValueError, "contains a subdirectory or non-file entry"
        ):
            _capture_output(handle_batch_import, "notes", str(self.directory))

    def test_batch_import_rejects_missing_directory(self) -> None:
        with self.assertRaisesRegex(ValueError, "does not exist or is not a directory"):
            _capture_output(handle_batch_import, "notes", str(self.directory / "nope"))

    def test_batch_import_rejects_missing_metadata_file(self) -> None:
        self._write("a.md")

        with self.assertRaisesRegex(FileNotFoundError, "was not found"):
            _capture_output(
                handle_batch_import,
                "notes",
                str(self.directory),
                str(self.directory / "nope.txt"),
            )

    def test_batch_import_rejects_unlisted_file(self) -> None:
        self._write("a.md")
        self._write("b.md")
        metadata_file = self._write_metadata_file("a.md ticket=A\n")

        with self.assertRaisesRegex(ValueError, "not listed in the metadata file"):
            _capture_output(
                handle_batch_import,
                "notes",
                str(self.directory),
                str(metadata_file),
            )

    def test_batch_import_rejects_missing_listed_file(self) -> None:
        self._write("a.md")
        metadata_file = self._write_metadata_file("a.md ticket=A\ngone.md x=1\n")

        with self.assertRaisesRegex(ValueError, "are not in the directory"):
            _capture_output(
                handle_batch_import,
                "notes",
                str(self.directory),
                str(metadata_file),
            )

    def test_batch_import_rejects_self_listed_metadata_file(self) -> None:
        metadata_file = self._write_metadata_file("meta.txt ticket=A\n")

        with self.assertRaisesRegex(ValueError, "are not in the directory"):
            _capture_output(
                handle_batch_import,
                "notes",
                str(self.directory),
                str(metadata_file),
            )

    def test_batch_import_rejects_duplicate_file_name(self) -> None:
        self._write("a.md")
        metadata_file = self._write_metadata_file("a.md ticket=A\na.md ticket=B\n")

        with self.assertRaisesRegex(ValueError, "Duplicate file name"):
            _capture_output(
                handle_batch_import,
                "notes",
                str(self.directory),
                str(metadata_file),
            )

    def test_batch_import_rejects_malformed_line(self) -> None:
        self._write("a.md")
        metadata_file = self._write_metadata_file("a.md just-text\n")

        with self.assertRaisesRegex(ValueError, "Invalid line 1"):
            _capture_output(
                handle_batch_import,
                "notes",
                str(self.directory),
                str(metadata_file),
            )

    def test_batch_import_rejects_line_without_pairs(self) -> None:
        self._write("a.md")
        metadata_file = self._write_metadata_file("a.md\n")

        with self.assertRaisesRegex(ValueError, "Invalid line 1"):
            _capture_output(
                handle_batch_import,
                "notes",
                str(self.directory),
                str(metadata_file),
            )

    def test_batch_import_allows_comments_blank_lines_and_equals_in_values(
        self,
    ) -> None:
        self._write("a.md")
        metadata_file = self._write_metadata_file("# comment\n\na.md filter=a=b\n")

        with (
            patch(
                "chromy.handlers.batch_import_data.get_collection_embedding_context",
                return_value=("EMBEDDER", 204),
            ),
            patch(
                "chromy.handlers.import_data.ingest_file",
                return_value=3,
            ) as ingest_file,
        ):
            exit_code, _ = _capture_output(
                handle_batch_import,
                "notes",
                str(self.directory),
                str(metadata_file),
            )

        ingest_file.assert_called_once_with(
            "notes",
            str(self.directory / "a.md"),
            {"filter": "a=b"},
            embedding_function="EMBEDDER",
            chunk_size=204,
            drop_chunks_without_alphanumerics=False,
            shorten_long_urls=False,
        )
        self.assertEqual(exit_code, 0)


def _capture_output(
    handler: Callable[..., int],
    *arguments: object,
) -> tuple[int, str]:
    output = io.StringIO()

    with redirect_stdout(output):
        exit_code = handler(*arguments)

    return exit_code, output.getvalue()


if __name__ == "__main__":
    unittest.main()


class BrowseHandlerTests(unittest.TestCase):
    def test_browse_prints_formatted_rows(self) -> None:
        rows = [("id-1", "text", {"file_name": "/docs/a.md"})]

        with (
            patch(
                "chromy.handlers.browse.browse_collection",
                return_value=rows,
            ) as browse_collection,
            patch(
                "chromy.handlers.browse.format_browse_rows",
                return_value=["row 1"],
            ) as format_browse_rows,
        ):
            exit_code, output = _capture_output(
                handle_browse,
                "notes",
                "file_name=*.md",
                "KANARY-1234",
                "2026-12-01",
                "2026-12-31",
                "from_time:desc",
                BrowseFormat.TABLE,
                5,
            )

        browse_collection.assert_called_once_with(
            "notes",
            where_str="file_name=*.md",
            grep="KANARY-1234",
            from_time="2026-12-01",
            to_time="2026-12-31",
            sort="from_time:desc",
            limit=5,
        )
        format_browse_rows.assert_called_once_with(rows, BrowseFormat.TABLE)
        self.assertEqual(exit_code, 0)
        self.assertIn("row 1", output)

    def test_browse_passes_ids_format(self) -> None:
        with (
            patch(
                "chromy.handlers.browse.browse_collection",
                return_value=[("id-1", "text", {})],
            ),
            patch("chromy.handlers.browse.format_browse_rows", return_value=["id-1"]),
        ):
            exit_code, output = _capture_output(
                handle_browse,
                "notes",
                None,
                None,
                None,
                None,
                None,
                BrowseFormat.IDS,
                None,
            )

        self.assertEqual(exit_code, 0)
        self.assertIn("id-1", output)

    def test_browse_without_matches_prints_message(self) -> None:
        with patch(
            "chromy.handlers.browse.browse_collection",
            return_value=[],
        ):
            exit_code, output = _capture_output(handle_browse, "notes")

        self.assertEqual(exit_code, 0)
        self.assertIn("No documents found.", output)


class ShowHandlerTests(unittest.TestCase):
    def test_show_prints_full_document(self) -> None:
        with patch(
            "chromy.handlers.show.show_document",
            return_value=("id-1", "full text", {"file_name": "a.txt"}),
        ) as show_document:
            exit_code, output = _capture_output(
                handle_show,
                "notes",
                "id-1",
                None,
                False,
                0,
                None,
            )

        show_document.assert_called_once_with("notes", selector="id-1", where_str=None)
        self.assertEqual(exit_code, 0)
        self.assertIn("full text", output)
        self.assertNotIn("file_name", output)

    def test_show_prints_metadata_when_requested(self) -> None:
        with patch(
            "chromy.handlers.show.show_document",
            return_value=("id-1", "text", {"file_name": "a.txt", "ticket": "T-1"}),
        ):
            exit_code, output = _capture_output(
                handle_show,
                "notes",
                "id-1",
                None,
                True,
                0,
                None,
            )

        self.assertEqual(exit_code, 0)
        self.assertIn("file_name: a.txt", output)
        self.assertIn("ticket: T-1", output)
        self.assertIn("id: id-1", output)

    def test_show_applies_offset_and_limit_by_lines(self) -> None:
        with patch(
            "chromy.handlers.show.show_document",
            return_value=("id-1", "one\ntwo\nthree\nfour", {"file_name": "a.txt"}),
        ):
            exit_code, output = _capture_output(
                handle_show,
                "notes",
                "id-1",
                None,
                False,
                1,
                2,
            )

        self.assertEqual(exit_code, 0)
        self.assertEqual(output, "two\nthree\n")

    def test_show_beyond_offset_prints_nothing(self) -> None:
        with patch(
            "chromy.handlers.show.show_document",
            return_value=("id-1", "one\ntwo", {"file_name": "a.txt"}),
        ):
            exit_code, output = _capture_output(
                handle_show,
                "notes",
                "id-1",
                None,
                False,
                10,
                None,
            )

        self.assertEqual(exit_code, 0)
        self.assertEqual(output, "")

    def test_show_propagates_resolution_error(self) -> None:
        with (
            patch(
                "chromy.handlers.show.show_document",
                side_effect=ValueError("No document found for 'id-9' in 'notes'."),
            ),
            self.assertRaises(ValueError),
        ):
            handle_show("notes", "id-9")
