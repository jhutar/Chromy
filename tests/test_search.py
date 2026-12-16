from __future__ import annotations

import unittest

from chromy.search import (
    QueryMode,
    bm25_scores,
    reciprocal_rank_fusion,
    tokenize,
)


class TokenizeTests(unittest.TestCase):
    def test_lowercases_and_splits_words(self) -> None:
        self.assertEqual(tokenize("Hello, World! 42"), ["hello", "world", "42"])

    def test_empty_text(self) -> None:
        self.assertEqual(tokenize(""), [])


class Bm25ScoresTests(unittest.TestCase):
    def test_matching_document_scores_higher(self) -> None:
        documents = [
            "the detector flagged a genuine incident",
            "totally unrelated text about gardening",
        ]

        scores = bm25_scores(tokenize("detector genuine"), documents)

        self.assertGreater(scores[0], scores[1])
        self.assertGreater(scores[0], 0)
        self.assertEqual(scores[1], 0)

    def test_rare_term_beats_common_term(self) -> None:
        documents = [
            "the incident report",
            "the kanary report",
        ]

        scores = bm25_scores(tokenize("the kanary"), documents)

        # "the" appears in both docs; "kanary" only in the second, so the
        # document with the rare term scores higher.
        self.assertGreater(scores[1], scores[0])

    def test_no_query_tokens_scores_zero(self) -> None:
        self.assertEqual(bm25_scores([], ["doc"]), [0.0])

    def test_no_documents_returns_empty(self) -> None:
        self.assertEqual(bm25_scores(["a"], []), [])


class ReciprocalRankFusionTests(unittest.TestCase):
    def test_top_of_both_lists_ranks_first(self) -> None:
        fused = reciprocal_rank_fusion([["a", "b"], ["c", "a"]])

        self.assertEqual([record_id for record_id, _ in fused], ["a", "c", "b"])
        self.assertAlmostEqual(fused[0][1], 1 / 61 + 1 / 62)

    def test_empty_rankings(self) -> None:
        self.assertEqual(reciprocal_rank_fusion([]), [])
        self.assertEqual(reciprocal_rank_fusion([[], []]), [])


class QueryModeTests(unittest.TestCase):
    def test_values(self) -> None:
        self.assertEqual(
            [mode.value for mode in QueryMode],
            ["keyword", "semantic", "hybrid"],
        )


if __name__ == "__main__":
    unittest.main()
