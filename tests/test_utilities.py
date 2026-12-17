from __future__ import annotations

import unittest
from unittest.mock import MagicMock, call, patch

from chromy.utilities import (
    browse_collection,
    ingest_file,
    parse_browse_sort,
    parse_key_value_pairs,
    run_query,
    show_document,
)


class KeyValueParserTests(unittest.TestCase):
    def test_parses_multiple_pairs(self) -> None:
        result = parse_key_value_pairs(
            "ticket=PROJ-123,content_type=comment",
            "--metadata",
        )

        self.assertEqual(
            result,
            {"ticket": "PROJ-123", "content_type": "comment"},
        )

    def test_trims_keys_and_values(self) -> None:
        result = parse_key_value_pairs(
            " ticket = PROJ-123 , file = /tmp/x ",
            "--metadata",
        )

        self.assertEqual(result, {"ticket": "PROJ-123", "file": "/tmp/x"})

    def test_allows_equals_sign_inside_value(self) -> None:
        result = parse_key_value_pairs("file_name=/path/a=b.txt", "--metadata")

        self.assertEqual(result, {"file_name": "/path/a=b.txt"})

    def test_duplicate_key_last_wins(self) -> None:
        result = parse_key_value_pairs("ticket=a,ticket=b", "--metadata")

        self.assertEqual(result, {"ticket": "b"})

    def test_rejects_empty_option(self) -> None:
        with self.assertRaisesRegex(ValueError, "Invalid --metadata value"):
            parse_key_value_pairs("", "--metadata")

    def test_rejects_whitespace_only_option(self) -> None:
        with self.assertRaisesRegex(ValueError, "Invalid --metadata value"):
            parse_key_value_pairs("   ", "--metadata")

    def test_rejects_item_without_equals(self) -> None:
        with self.assertRaisesRegex(ValueError, "Invalid --metadata value"):
            parse_key_value_pairs("ticket", "--metadata")

    def test_rejects_empty_key(self) -> None:
        with self.assertRaisesRegex(ValueError, "Invalid --metadata value"):
            parse_key_value_pairs("=value", "--metadata")

    def test_rejects_empty_value(self) -> None:
        with self.assertRaisesRegex(ValueError, "Invalid --metadata value"):
            parse_key_value_pairs("ticket=", "--metadata")

    def test_error_message_uses_option_name(self) -> None:
        with self.assertRaisesRegex(ValueError, "Invalid --where value"):
            parse_key_value_pairs("ticket", "--where")


_EMBEDDING_FUNCTION = MagicMock(name="embedding_function")
_CHUNK_SIZE = 128


class UtilityTests(unittest.TestCase):
    def test_ingest_file_adds_new_file_without_deleting(self) -> None:
        chunks = ["chunk 1", "chunk 2"]
        embeddings = [
            {"text": "chunk 1", "embedding": [0.1, 0.2]},
            {"text": "chunk 2", "embedding": [0.3, 0.4]},
        ]

        with (
            patch("chromy.utilities.has_data_for_file", return_value=False) as has_data,
            patch("chromy.utilities.delete_data") as delete_data,
            patch("chromy.utilities.chunk_file", return_value=chunks) as chunk_file,
            patch("chromy.utilities.embed", return_value=embeddings) as embed,
            patch("chromy.utilities.add_data") as add_data,
        ):
            records_added = ingest_file(
                "notes",
                "/tmp/play.txt",
                embedding_function=_EMBEDDING_FUNCTION,
                chunk_size=_CHUNK_SIZE,
            )

        has_data.assert_called_once_with("notes", "/tmp/play.txt")
        delete_data.assert_not_called()
        chunk_file.assert_called_once_with(
            "/tmp/play.txt",
            chunk_size=_CHUNK_SIZE,
            drop_chunks_without_alphanumerics=False,
            shorten_long_urls=False,
        )
        embed.assert_called_once_with(chunks, embedding_function=_EMBEDDING_FUNCTION)
        add_data.assert_called_once_with("notes", embeddings, "/tmp/play.txt", {})
        self.assertEqual(records_added, 2)

    def test_ingest_file_passes_drop_chunks_without_alphanumerics(self) -> None:
        embeddings = [{"text": "chunk 1", "embedding": [0.1, 0.2]}]

        with (
            patch("chromy.utilities.has_data_for_file", return_value=False),
            patch("chromy.utilities.delete_data"),
            patch(
                "chromy.utilities.chunk_file", return_value=["chunk 1"]
            ) as chunk_file,
            patch("chromy.utilities.embed", return_value=embeddings),
            patch("chromy.utilities.add_data"),
        ):
            ingest_file(
                "notes",
                "/tmp/play.txt",
                embedding_function=_EMBEDDING_FUNCTION,
                chunk_size=_CHUNK_SIZE,
                drop_chunks_without_alphanumerics=True,
                shorten_long_urls=False,
            )

        chunk_file.assert_called_once_with(
            "/tmp/play.txt",
            chunk_size=_CHUNK_SIZE,
            drop_chunks_without_alphanumerics=True,
            shorten_long_urls=False,
        )

    def test_ingest_file_passes_shorten_long_urls(self) -> None:
        embeddings = [{"text": "chunk 1", "embedding": [0.1, 0.2]}]

        with (
            patch("chromy.utilities.has_data_for_file", return_value=False),
            patch("chromy.utilities.delete_data"),
            patch(
                "chromy.utilities.chunk_file", return_value=["chunk 1"]
            ) as chunk_file,
            patch("chromy.utilities.embed", return_value=embeddings),
            patch("chromy.utilities.add_data"),
        ):
            ingest_file(
                "notes",
                "/tmp/play.txt",
                embedding_function=_EMBEDDING_FUNCTION,
                chunk_size=_CHUNK_SIZE,
                shorten_long_urls=True,
            )

        chunk_file.assert_called_once_with(
            "/tmp/play.txt",
            chunk_size=_CHUNK_SIZE,
            drop_chunks_without_alphanumerics=False,
            shorten_long_urls=True,
        )

    def test_ingest_file_replaces_existing_file_records_before_adding(self) -> None:
        chunks = ["chunk 1"]
        embeddings = [{"text": "chunk 1", "embedding": [0.1, 0.2]}]
        manager = MagicMock()

        with (
            patch("chromy.utilities.has_data_for_file", return_value=True) as has_data,
            patch("chromy.utilities.delete_data") as delete_data,
            patch("chromy.utilities.chunk_file", return_value=chunks) as chunk_file,
            patch("chromy.utilities.embed", return_value=embeddings) as embed,
            patch("chromy.utilities.add_data") as add_data,
        ):
            manager.attach_mock(has_data, "has_data")
            manager.attach_mock(delete_data, "delete_data")
            manager.attach_mock(chunk_file, "chunk_file")
            manager.attach_mock(embed, "embed")
            manager.attach_mock(add_data, "add_data")

            records_added = ingest_file(
                "notes",
                "/tmp/play.txt",
                embedding_function=_EMBEDDING_FUNCTION,
                chunk_size=_CHUNK_SIZE,
            )

        self.assertEqual(
            manager.mock_calls,
            [
                call.has_data("notes", "/tmp/play.txt"),
                call.delete_data("notes", {"file_name": "/tmp/play.txt"}),
                call.chunk_file(
                    "/tmp/play.txt",
                    chunk_size=_CHUNK_SIZE,
                    drop_chunks_without_alphanumerics=False,
                    shorten_long_urls=False,
                ),
                call.embed(chunks, embedding_function=_EMBEDDING_FUNCTION),
                call.add_data("notes", embeddings, "/tmp/play.txt", {}),
            ],
        )
        self.assertEqual(records_added, 1)

    def test_ingest_file_overrides_logical_file_name(self) -> None:
        chunks = ["chunk 1"]
        embeddings = [{"text": "chunk 1", "embedding": [0.1, 0.2]}]
        metadata = {"ticket": "PROJ-123", "file_name": "/files/PROJ-123.md"}
        manager = MagicMock()

        with (
            patch("chromy.utilities.has_data_for_file", return_value=True) as has_data,
            patch("chromy.utilities.delete_data") as delete_data,
            patch("chromy.utilities.chunk_file", return_value=chunks) as chunk_file,
            patch("chromy.utilities.embed", return_value=embeddings) as embed,
            patch("chromy.utilities.add_data") as add_data,
        ):
            manager.attach_mock(has_data, "has_data")
            manager.attach_mock(delete_data, "delete_data")
            manager.attach_mock(chunk_file, "chunk_file")
            manager.attach_mock(embed, "embed")
            manager.attach_mock(add_data, "add_data")

            records_added = ingest_file(
                "notes",
                "/tmp/play.txt",
                metadata,
                embedding_function=_EMBEDDING_FUNCTION,
                chunk_size=_CHUNK_SIZE,
            )

        self.assertEqual(
            manager.mock_calls,
            [
                call.has_data("notes", "/files/PROJ-123.md"),
                call.delete_data("notes", {"file_name": "/files/PROJ-123.md"}),
                call.chunk_file(
                    "/tmp/play.txt",
                    chunk_size=_CHUNK_SIZE,
                    drop_chunks_without_alphanumerics=False,
                    shorten_long_urls=False,
                ),
                call.embed(chunks, embedding_function=_EMBEDDING_FUNCTION),
                call.add_data(
                    "notes",
                    embeddings,
                    "/files/PROJ-123.md",
                    metadata,
                ),
            ],
        )
        self.assertEqual(records_added, 1)


class RunQueryModeTests(unittest.TestCase):
    def _corpus(self) -> tuple[list[str], list[str], list[dict[str, str]]]:
        return (
            ["1", "2"],
            [
                "the detector flagged a genuine incident",
                "totally unrelated text about gardening",
            ],
            [{"file_name": "a.txt"}, {"file_name": "b.txt"}],
        )

    def test_keyword_mode_ranks_by_bm25(self) -> None:
        ids, documents, metadatas = self._corpus()

        with patch(
            "chromy.utilities.fetch_documents",
            return_value=(ids, documents, metadatas),
        ):
            result = run_query("notes", "detector incident", mode="keyword")

        self.assertEqual(result["ids"], [["1"]])
        self.assertEqual(result["documents"], [[documents[0]]])
        result_metadatas = result["metadatas"] or [[]]
        self.assertEqual(len(result_metadatas[0]), 1)
        distances = result["distances"] or [[]]
        self.assertEqual(len(distances[0]), 1)
        self.assertGreater(distances[0][0], 0)

    def test_keyword_mode_respects_n_results_and_where(self) -> None:
        ids, documents, metadatas = self._corpus()
        where = {"ticket": "PROJ-123"}

        with (
            patch(
                "chromy.utilities.fetch_documents",
                return_value=(ids, documents, metadatas),
            ) as fetch,
            patch("chromy.utilities.query_data") as query_data,
        ):
            result = run_query(
                "notes", "detector incident", where, n_results=1, mode="keyword"
            )

        fetch.assert_called_once_with("notes", where)
        query_data.assert_not_called()
        self.assertEqual(result["ids"], [["1"]])

    def test_keyword_mode_without_matches_returns_empty(self) -> None:
        ids, documents, metadatas = self._corpus()

        with patch(
            "chromy.utilities.fetch_documents",
            return_value=(ids, documents, metadatas),
        ):
            result = run_query("notes", "zebra", mode="keyword")

        self.assertEqual(result["ids"], [[]])
        self.assertEqual(result["documents"], [[]])

    def test_hybrid_mode_fuses_both_rankings(self) -> None:
        ids, documents, metadatas = self._corpus()
        semantic = {
            "ids": [["2", "1"]],
            "documents": [[documents[1], documents[0]]],
            "metadatas": [[metadatas[1], metadatas[0]]],
            "distances": [[0.9, 0.8]],
        }

        with (
            patch(
                "chromy.utilities.fetch_documents",
                return_value=(ids, documents, metadatas),
            ),
            patch("chromy.utilities.query_data", return_value=semantic) as query_data,
        ):
            result = run_query("notes", "detector incident", mode="hybrid")

        query_data.assert_called_once_with("notes", ["detector incident"], None, 10)
        fused_ids = (result["ids"] or [[]])[0]
        # "1" tops the keyword list and is in the semantic list too, so RRF
        # must place it first.
        self.assertEqual(fused_ids[0], "1")
        self.assertEqual(set(fused_ids), {"1", "2"})
        result_documents = result["documents"] or [[]]
        result_metadatas = result["metadatas"] or [[]]
        self.assertEqual(result_documents[0][0], documents[0])
        self.assertEqual(result_metadatas[0][0], metadatas[0])

    def test_semantic_mode_delegates_to_query_data(self) -> None:
        with patch(
            "chromy.utilities.query_data", return_value={"ids": [["1"]]}
        ) as query_data:
            result = run_query("notes", "hello")

        query_data.assert_called_once_with("notes", ["hello"], None, None)
        self.assertEqual(result["ids"], [["1"]])

    def test_unknown_mode_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "Unknown query mode"):
            run_query("notes", "hello", mode="bogus")

    def test_semantic_post_grep_filters_and_queries_larger_pool(self) -> None:
        doc_matching = "the detector flagged a genuine incident"
        doc_other = "totally unrelated text about gardening"
        semantic = {
            "ids": [["1", "2"]],
            "documents": [[doc_matching, doc_other]],
            "metadatas": [
                [
                    {"file_name": "a.txt"},
                    {"file_name": "b.txt"},
                ]
            ],
            "distances": [[0.1, 0.9]],
        }

        with patch("chromy.utilities.query_data", return_value=semantic) as query_data:
            result = run_query("notes", "incident", n_results=5, post_grep="incident")

        # Pool must be larger than the requested top-k.
        query_data.assert_called_once_with("notes", ["incident"], None, 100)
        self.assertEqual(result["ids"], [["1"]])
        self.assertEqual(result["documents"], [[doc_matching]])
        self.assertEqual(result["metadatas"], [[{"file_name": "a.txt"}]])
        self.assertEqual(result["distances"], [[0.1]])

    def test_semantic_post_grep_uses_regex(self) -> None:
        semantic = {
            "ids": [["1", "2"]],
            "documents": [["Something happened", "something else"]],
            "metadatas": [[{}, {}]],
            "distances": [[0.1, 0.9]],
        }

        with patch("chromy.utilities.query_data", return_value=semantic):
            result = run_query("notes", "hello", post_grep="[sS]omething")

        self.assertEqual(result["ids"], [["1", "2"]])

    def test_keyword_post_grep_drops_non_matching_results(self) -> None:
        documents = [
            "the detector flagged a genuine incident in the garden",
            "the detector flagged a genuine incident elsewhere",
        ]
        corpus = (
            ["1", "2"],
            documents,
            [{"file_name": "a.txt"}, {"file_name": "b.txt"}],
        )

        with patch(
            "chromy.utilities.fetch_documents",
            return_value=corpus,
        ):
            result = run_query(
                "notes", "detector incident", mode="keyword", post_grep="garden"
            )

        # Only the garden document survives, even though it ranks second.
        self.assertEqual(result["ids"], [["1"]])
        self.assertEqual(result["documents"], [[documents[0]]])

    def test_hybrid_post_grep_drops_non_matching_results(self) -> None:
        ids, documents, metadatas = self._corpus()
        semantic = {
            "ids": [["2", "1"]],
            "documents": [[documents[1], documents[0]]],
            "metadatas": [[metadatas[1], metadatas[0]]],
            "distances": [[0.9, 0.8]],
        }

        with (
            patch(
                "chromy.utilities.fetch_documents",
                return_value=(ids, documents, metadatas),
            ),
            patch("chromy.utilities.query_data", return_value=semantic),
        ):
            result = run_query(
                "notes", "detector incident", mode="hybrid", post_grep="gardening"
            )

        self.assertEqual(result["ids"], [["2"]])
        self.assertEqual(result["documents"], [[documents[1]]])

    def test_invalid_post_grep_pattern_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "Invalid --post-grep pattern"):
            run_query("notes", "hello", post_grep="[")


if __name__ == "__main__":
    unittest.main()


class ParseBrowseSortTests(unittest.TestCase):
    def test_key_only_defaults_to_ascending(self) -> None:
        self.assertEqual(parse_browse_sort("from_time"), ("from_time", False))

    def test_explicit_asc_and_desc(self) -> None:
        self.assertEqual(parse_browse_sort("from_time:asc"), ("from_time", False))
        self.assertEqual(parse_browse_sort("from_time:desc"), ("from_time", True))

    def test_key_and_direction_are_trimmed(self) -> None:
        self.assertEqual(parse_browse_sort(" from_time : DESC "), ("from_time", True))

    def test_rejects_empty_key(self) -> None:
        with self.assertRaisesRegex(ValueError, "Invalid --sort value"):
            parse_browse_sort(":desc")

    def test_rejects_unknown_direction(self) -> None:
        with self.assertRaisesRegex(ValueError, "Invalid --sort direction"):
            parse_browse_sort("from_time:down")


class BrowseCollectionTests(unittest.TestCase):
    def _corpus(self) -> tuple[list[str], list[str], list[dict[str, str]]]:
        return (
            ["1", "2", "3"],
            [
                "Mentions KANARY-1234 in passing.",
                "About gardening only.",
                "KANARY-1234 again, second occurrence.",
            ],
            [
                {
                    "file_name": "/docs/a.md",
                    "channel": "dev",
                    "from_time": "2026-12-02",
                },
                {
                    "file_name": "/docs/b.txt",
                    "channel": "random",
                    "from_time": "2026-11-01",
                },
                {
                    "file_name": "/docs/c.md",
                    "channel": "dev",
                    "from_time": "2026-12-11",
                },
            ],
        )

    def test_browse_returns_everything_without_filters(self) -> None:
        ids, documents, metadatas = self._corpus()

        with patch(
            "chromy.utilities.fetch_documents",
            return_value=(ids, documents, metadatas),
        ) as fetch:
            rows = browse_collection("notes")

        fetch.assert_called_once_with("notes", None)
        self.assertEqual([row[0] for row in rows], ["1", "2", "3"])

    def test_browse_passes_exact_where_to_fetch_and_filters_globs(self) -> None:
        ids, documents, metadatas = self._corpus()

        with patch(
            "chromy.utilities.fetch_documents",
            return_value=(ids, documents, metadatas),
        ) as fetch:
            rows = browse_collection("notes", where_str="channel=dev,file_name=*.md")

        # Exact pair goes to the database, the glob is applied in memory.
        fetch.assert_called_once_with("notes", {"channel": "dev"})
        self.assertEqual([row[0] for row in rows], ["1", "3"])

    def test_browse_grep_substring_filter(self) -> None:
        ids, documents, metadatas = self._corpus()

        with patch(
            "chromy.utilities.fetch_documents",
            return_value=(ids, documents, metadatas),
        ):
            rows = browse_collection("notes", grep="KANARY-1234")

        self.assertEqual([row[0] for row in rows], ["1", "3"])

    def test_browse_grep_is_case_sensitive(self) -> None:
        ids, documents, metadatas = self._corpus()

        with patch(
            "chromy.utilities.fetch_documents",
            return_value=(ids, documents, metadatas),
        ):
            rows = browse_collection("notes", grep="kanary")

        self.assertEqual(rows, [])

    def test_browse_time_range_filters_on_from_time(self) -> None:
        ids, documents, metadatas = self._corpus()

        with patch(
            "chromy.utilities.fetch_documents",
            return_value=(ids, documents, metadatas),
        ):
            rows = browse_collection("notes", from_time="2026-12-01")

        self.assertEqual([row[0] for row in rows], ["1", "3"])

    def test_browse_time_range_with_upper_bound(self) -> None:
        ids, documents, metadatas = self._corpus()

        with patch(
            "chromy.utilities.fetch_documents",
            return_value=(ids, documents, metadatas),
        ):
            rows = browse_collection("notes", to_time="2026-12-01")

        self.assertEqual([row[0] for row in rows], ["2"])

    def test_browse_time_range_skips_rows_without_from_time(self) -> None:
        metadatas = [{"file_name": "a.txt"}, {"file_name": "b.txt", "from_time": "bad"}]
        documents = ["x", "y"]

        with patch(
            "chromy.utilities.fetch_documents",
            return_value=(["1", "2"], documents, metadatas),
        ):
            rows = browse_collection("notes", from_time="2026-01-01")

        self.assertEqual(rows, [])

    def test_browse_invalid_time_raises_value_error(self) -> None:
        with self.assertRaisesRegex(ValueError, "Invalid --from-time value"):
            browse_collection("notes", from_time="not-a-date")

        with self.assertRaisesRegex(ValueError, "Invalid --to-time value"):
            browse_collection("notes", to_time="not-a-date")

    def test_browse_sort_descending_with_missing_key_last(self) -> None:
        ids, documents, metadatas = self._corpus()
        metadatas[1].pop("from_time")

        with patch(
            "chromy.utilities.fetch_documents",
            return_value=(ids, documents, metadatas),
        ):
            rows = browse_collection("notes", sort="from_time:desc")

        self.assertEqual([row[0] for row in rows], ["3", "1", "2"])

    def test_browse_sort_ascending(self) -> None:
        ids, documents, metadatas = self._corpus()

        with patch(
            "chromy.utilities.fetch_documents",
            return_value=(ids, documents, metadatas),
        ):
            rows = browse_collection("notes", sort="from_time")

        self.assertEqual([row[0] for row in rows], ["2", "1", "3"])

    def test_browse_limit_truncates_after_sorting(self) -> None:
        ids, documents, metadatas = self._corpus()

        with patch(
            "chromy.utilities.fetch_documents",
            return_value=(ids, documents, metadatas),
        ):
            rows = browse_collection("notes", sort="from_time:desc", limit=2)

        self.assertEqual([row[0] for row in rows], ["3", "1"])

    def test_browse_combines_where_grep_and_time_filters(self) -> None:
        ids, documents, metadatas = self._corpus()

        with patch(
            "chromy.utilities.fetch_documents",
            return_value=(ids, documents, metadatas),
        ):
            rows = browse_collection(
                "notes",
                where_str="channel=dev,file_name=*.md",
                grep="KANARY-1234",
                from_time="2026-12-05",
            )

        self.assertEqual([row[0] for row in rows], ["3"])

    def test_browse_invalid_where_raises_value_error(self) -> None:
        with self.assertRaisesRegex(ValueError, "Invalid --where value"):
            browse_collection("notes", where_str="ticket")


class RunQueryGlobTests(unittest.TestCase):
    def _corpus(self) -> tuple[list[str], list[str], list[dict[str, str]]]:
        return (
            ["1", "2"],
            [
                "the detector flagged a genuine incident",
                "totally unrelated text about gardening",
            ],
            [{"file_name": "a.md"}, {"file_name": "b.txt"}],
        )

    def test_keyword_mode_filters_globs_before_ranking(self) -> None:
        ids, documents, metadatas = self._corpus()

        with (
            patch(
                "chromy.utilities.fetch_documents",
                return_value=(ids, documents, metadatas),
            ) as fetch,
            patch("chromy.utilities.query_data") as query_data,
        ):
            result = run_query(
                "notes",
                "detector incident",
                {"file_name": "*.md"},
                mode="keyword",
            )

        fetch.assert_called_once_with("notes", None)
        query_data.assert_not_called()
        self.assertEqual(result["ids"], [["1"]])

    def test_semantic_mode_filters_globs_and_queries_larger_pool(self) -> None:
        semantic = {
            "ids": [["1", "2"]],
            "documents": [
                [
                    "the detector flagged a genuine incident",
                    "totally unrelated text about gardening",
                ]
            ],
            "metadatas": [[{"file_name": "a.md"}, {"file_name": "b.txt"}]],
            "distances": [[0.1, 0.9]],
        }

        with patch("chromy.utilities.query_data", return_value=semantic) as query_data:
            result = run_query(
                "notes",
                "incident",
                {"file_name": "*.md"},
                n_results=5,
            )

        # Pool must be larger than the requested top-k.
        query_data.assert_called_once_with("notes", ["incident"], None, 100)
        self.assertEqual(result["ids"], [["1"]])
        self.assertEqual(result["metadatas"], [[{"file_name": "a.md"}]])

    def test_hybrid_mode_filters_globs_from_fused_results(self) -> None:
        ids, documents, metadatas = self._corpus()
        semantic = {
            "ids": [["2", "1"]],
            "documents": [[documents[1], documents[0]]],
            "metadatas": [[metadatas[1], metadatas[0]]],
            "distances": [[0.9, 0.8]],
        }

        with (
            patch(
                "chromy.utilities.fetch_documents",
                return_value=(ids, documents, metadatas),
            ),
            patch("chromy.utilities.query_data", return_value=semantic),
        ):
            result = run_query(
                "notes",
                "detector incident",
                {"file_name": "*.md"},
                mode="hybrid",
            )

        self.assertEqual((result["ids"] or [[]])[0], ["1"])


class ShowDocumentTests(unittest.TestCase):
    @staticmethod
    def _fetched(
        ids: list[str],
        documents: list[str],
        metadatas: list[dict[str, str]],
    ) -> tuple[list[str], list[str], list[dict[str, str]]]:
        return (ids, documents, metadatas)

    def test_resolves_by_id_first(self) -> None:
        fetched_by_id = self._fetched(["id-1"], ["by id"], [{"file_name": "a.txt"}])

        with patch(
            "chromy.utilities.fetch_documents",
            side_effect=[fetched_by_id],
        ) as fetch:
            record_id, document, metadata = show_document("notes", selector="id-1")

        fetch.assert_called_once_with("notes", ids=["id-1"])
        self.assertEqual(record_id, "id-1")
        self.assertEqual(document, "by id")
        self.assertEqual(metadata, {"file_name": "a.txt"})

    def test_resolves_by_file_name_when_id_missing(self) -> None:
        empty = self._fetched([], [], [])
        by_file = self._fetched(
            ["id-2"], ["by url"], [{"file_name": "https://example.com/t/1"}]
        )

        with patch(
            "chromy.utilities.fetch_documents",
            side_effect=[empty, by_file],
        ) as fetch:
            record_id, document, metadata = show_document(
                "notes", selector="https://example.com/t/1"
            )

        self.assertEqual(fetch.call_count, 2)
        self.assertEqual(
            fetch.call_args_list[0], call("notes", ids=["https://example.com/t/1"])
        )
        self.assertEqual(
            fetch.call_args_list[1],
            call("notes", {"file_name": "https://example.com/t/1"}),
        )
        self.assertEqual((record_id, document), ("id-2", "by url"))

    def test_selector_not_found_raises(self) -> None:
        empty = self._fetched([], [], [])

        with (
            patch(
                "chromy.utilities.fetch_documents",
                return_value=empty,
            ),
            self.assertRaises(ValueError) as ctx,
        ):
            show_document("notes", selector="nope")

        self.assertIn("No document found for 'nope'", str(ctx.exception))

    def test_ambiguous_selector_lists_matching_ids(self) -> None:
        fetched = self._fetched(
            ["id-1", "id-2"],
            ["a", "b"],
            [{"file_name": "a.txt"}, {"file_name": "a.txt"}],
        )

        with (
            patch(
                "chromy.utilities.fetch_documents",
                side_effect=[
                    self._fetched([], [], []),
                    fetched,
                ],
            ),
            self.assertRaises(ValueError) as ctx,
        ):
            show_document("notes", selector="a.txt")

        self.assertIn("matches 2 records", str(ctx.exception))
        self.assertIn("id-1, id-2", str(ctx.exception))

    def test_where_resolves_unique_record(self) -> None:
        with patch(
            "chromy.utilities.fetch_documents",
            return_value=self._fetched(["id-1"], ["a"], [{"ticket": "PROJ-123"}]),
        ) as fetch:
            record_id, document, _ = show_document("notes", where_str="ticket=PROJ-123")

        fetch.assert_called_once_with("notes", {"ticket": "PROJ-123"})
        self.assertEqual((record_id, document), ("id-1", "a"))

    def test_where_supports_globs(self) -> None:
        fetched = self._fetched(
            ["id-1", "id-2"],
            ["a", "b"],
            [{"file_name": "docs/a.md"}, {"file_name": "docs/b.md"}],
        )

        with patch(
            "chromy.utilities.fetch_documents",
            return_value=fetched,
        ) as fetch:
            record_id, _, _ = show_document("notes", where_str="file_name=docs/b.*")

        fetch.assert_called_once_with("notes", None)
        self.assertEqual(record_id, "id-2")

    def test_where_without_matches_raises(self) -> None:
        with (
            patch(
                "chromy.utilities.fetch_documents",
                return_value=self._fetched([], [], []),
            ),
            self.assertRaises(ValueError) as ctx,
        ):
            show_document("notes", where_str="ticket=PROJ-123")

        self.assertIn(
            "No document matches --where 'ticket=PROJ-123'", str(ctx.exception)
        )

    def test_where_with_multiple_matches_raises_and_lists_ids(self) -> None:
        fetched = self._fetched(
            ["id-1", "id-2"],
            ["a", "b"],
            [{"ticket": "PROJ-123"}, {"ticket": "PROJ-123"}],
        )

        with (
            patch(
                "chromy.utilities.fetch_documents",
                return_value=fetched,
            ),
            self.assertRaises(ValueError) as ctx,
        ):
            show_document("notes", where_str="ticket=PROJ-123")

        self.assertIn("matches 2 records", str(ctx.exception))
        self.assertIn("id-1, id-2", str(ctx.exception))

    def test_where_invalid_raises(self) -> None:
        with self.assertRaises(ValueError):
            show_document("notes", where_str="ticket")

    def test_selector_and_where_both_given_raises(self) -> None:
        with self.assertRaises(ValueError):
            show_document("notes", selector="id-1", where_str="ticket=PROJ-123")

    def test_neither_selector_nor_where_raises(self) -> None:
        with self.assertRaises(ValueError):
            show_document("notes")

    def test_ambiguous_selector_error_caps_listed_ids(self) -> None:
        count = 15
        fetched = self._fetched(
            [f"id-{index}" for index in range(count)],
            ["a"] * count,
            [{"file_name": "a.txt"}] * count,
        )

        with (
            patch(
                "chromy.utilities.fetch_documents",
                side_effect=[
                    self._fetched([], [], []),
                    fetched,
                ],
            ),
            self.assertRaises(ValueError) as ctx,
        ):
            show_document("notes", selector="a.txt")

        self.assertIn("matches 15 records", str(ctx.exception))
        self.assertIn("id-9", str(ctx.exception))
        self.assertNotIn("id-10", str(ctx.exception))
        self.assertIn("5 more omitted", str(ctx.exception))
