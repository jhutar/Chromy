from __future__ import annotations

import os
import tempfile
import unittest
from unittest.mock import patch

from chromy.chunking import chunk_file, chunk_text


class ChunkingTests(unittest.TestCase):
    def test_chunk_text_uses_given_chunk_size(self) -> None:
        with patch("chromy.chunking.service.semchunk") as semchunk_mock:
            chunk_text("hello world", chunk_size=7)

        semchunk_mock.chunkerify.assert_called_once_with("gpt-4", 7)
        semchunk_mock.chunkerify.return_value.assert_called_once_with("hello world")

    def test_chunk_text_keeps_all_chunks_by_default(self) -> None:
        with patch("chromy.chunking.service.semchunk") as semchunk_mock:
            semchunk_mock.chunkerify.return_value.return_value = ["foo", "&"]
            result = chunk_text("hello world", chunk_size=7)

        self.assertEqual(result, ["foo", "&"])

    def test_chunk_text_drops_chunks_without_alphanumerics(self) -> None:
        with patch("chromy.chunking.service.semchunk") as semchunk_mock:
            semchunk_mock.chunkerify.return_value.return_value = [
                "foo bar",
                "&",
                "| --- | --- | --- |",
                "(x)",
            ]
            result = chunk_text(
                "hello world", chunk_size=7, drop_chunks_without_alphanumerics=True
            )

        self.assertEqual(result, ["foo bar", "(x)"])

    def test_chunk_file_drops_chunks_without_alphanumerics(self) -> None:
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as handle:
            handle.write("some contents")
            file_path = handle.name

        try:
            with patch(
                "chromy.chunking.service.chunk_text", return_value=["chunked"]
            ) as chunk_text_mock:
                result = chunk_file(
                    file_path, chunk_size=7, drop_chunks_without_alphanumerics=True
                )

            chunk_text_mock.assert_called_once_with(
                "some contents",
                7,
                drop_chunks_without_alphanumerics=True,
                shorten_long_urls=False,
            )
            self.assertEqual(result, ["chunked"])
        finally:
            os.unlink(file_path)

    def test_chunk_text_shortens_long_urls_in_markdown_link(self) -> None:
        url = "https://logs.example.com/logs/query?something=" + "a" * 120
        text = f"Logs are [here]({url}) but log in first."
        expected = f"Logs are [here]({url[:100]}...) but log in first."

        with patch("chromy.chunking.service.semchunk") as semchunk_mock:
            chunk_text(text, chunk_size=100, shorten_long_urls=True)

        semchunk_mock.chunkerify.return_value.assert_called_once_with(expected)

    def test_chunk_text_shortened_url_keeps_trailing_period(self) -> None:
        url = "https://example.com/" + "b" * 150
        text = f"See {url}."
        expected = f"See {url[:100]}...."

        with patch("chromy.chunking.service.semchunk") as semchunk_mock:
            chunk_text(text, chunk_size=100, shorten_long_urls=True)

        semchunk_mock.chunkerify.return_value.assert_called_once_with(expected)

    def test_chunk_text_leaves_hundred_char_url_alone(self) -> None:
        url = "https://example.com/" + "c" * 80
        text = f"See {url}."

        with patch("chromy.chunking.service.semchunk") as semchunk_mock:
            chunk_text(text, chunk_size=100, shorten_long_urls=True)

        semchunk_mock.chunkerify.return_value.assert_called_once_with(text)

    def test_chunk_text_leaves_short_and_bare_urls_alone(self) -> None:
        text = (
            "See https://example.com and `logs.example.com` and "
            "http://x.example.com/a?b=1 for details."
        )

        with patch("chromy.chunking.service.semchunk") as semchunk_mock:
            chunk_text(text, chunk_size=100, shorten_long_urls=True)

        semchunk_mock.chunkerify.return_value.assert_called_once_with(text)

    def test_chunk_text_does_not_shorten_urls_by_default(self) -> None:
        text = "https://example.com/" + "d" * 200

        with patch("chromy.chunking.service.semchunk") as semchunk_mock:
            chunk_text(text, chunk_size=100)

        semchunk_mock.chunkerify.return_value.assert_called_once_with(text)

    def test_chunk_file_passes_shorten_long_urls(self) -> None:
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as handle:
            handle.write("some contents")
            file_path = handle.name

        try:
            with patch(
                "chromy.chunking.service.chunk_text", return_value=["chunked"]
            ) as chunk_text_mock:
                result = chunk_file(file_path, chunk_size=7, shorten_long_urls=True)

            chunk_text_mock.assert_called_once_with(
                "some contents",
                7,
                drop_chunks_without_alphanumerics=False,
                shorten_long_urls=True,
            )
            self.assertEqual(result, ["chunked"])
        finally:
            os.unlink(file_path)

    def test_chunk_file_reads_contents_and_chunks(self) -> None:
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as handle:
            handle.write("some contents")
            file_path = handle.name

        try:
            with patch(
                "chromy.chunking.service.chunk_text", return_value=["chunked"]
            ) as chunk_text_mock:
                result = chunk_file(file_path, chunk_size=7)

            chunk_text_mock.assert_called_once_with(
                "some contents",
                7,
                drop_chunks_without_alphanumerics=False,
                shorten_long_urls=False,
            )
            self.assertEqual(result, ["chunked"])
        finally:
            os.unlink(file_path)


if __name__ == "__main__":
    unittest.main()
