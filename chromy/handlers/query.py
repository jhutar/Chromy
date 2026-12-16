from __future__ import annotations

from chromy.output import format_query_result, print_lines
from chromy.search import QueryMode
from chromy.utilities import parse_key_value_pairs, run_query


def handle_query(
    collection_name: str,
    query_text: str,
    where_str: str | None = None,
    n_results: int | None = None,
    mode: str = QueryMode.SEMANTIC.value,
    post_grep: str | None = None,
) -> int:
    """Run a query and print the formatted results."""
    where = (
        parse_key_value_pairs(where_str, "--where") if where_str is not None else None
    )
    result = run_query(collection_name, query_text, where, n_results, mode, post_grep)
    print_lines(format_query_result(result))
    return 0
