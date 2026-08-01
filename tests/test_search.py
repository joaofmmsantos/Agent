import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.embeddings.local import LocalHashingEmbedder
from app.search import build_fts_query, query_terms


def test_fts_query_is_escaped_and_drops_stopwords():
    # Bare FTS5 operators must not leak through as syntax, and "of"/"AND" are
    # stopwords that would otherwise match every document in the library.
    assert build_fts_query('cost -of "net revenue" AND (x)') == (
        '"net revenue" OR "cost" OR "x"'
    )


def test_fts_query_keeps_stopwords_when_that_is_all_there_is():
    assert build_fts_query("what is the") == '"what" OR "is" OR "the"'


def test_fts_query_is_capped_for_very_long_input():
    from app.search import MAX_QUERY_TERMS

    pasted_paragraph = " ".join(f"token{i}" for i in range(400))
    assert build_fts_query(pasted_paragraph).count(" OR ") == MAX_QUERY_TERMS - 1


def test_fts_query_handles_junk_only_input():
    assert build_fts_query("!!! ???") == ""
    assert build_fts_query("") == ""


def test_query_terms_drop_stopwords_but_keep_content():
    assert query_terms("what is the revenue of Acme") == ["revenue", "acme"]
    # An all-stopword query still yields something to highlight.
    assert query_terms("what is the") == ["what", "is", "the"]


def test_local_embedder_is_normalized_and_ranks_related_text_higher():
    embedder = LocalHashingEmbedder(dim=512)
    query = embedder.embed_query("quarterly revenue growth")
    related, unrelated = embedder.embed_documents(
        [
            "Revenue growth for the quarter exceeded expectations.",
            "The cat sat quietly on a warm windowsill.",
        ]
    )

    assert abs(sum(v * v for v in query) - 1.0) < 1e-6
    dot = lambda a, b: sum(x * y for x, y in zip(a, b))  # noqa: E731
    assert dot(query, related) > dot(query, unrelated)


def test_local_embedder_is_deterministic():
    a = LocalHashingEmbedder(dim=256).embed_query("stable input")
    b = LocalHashingEmbedder(dim=256).embed_query("stable input")
    assert a == b
