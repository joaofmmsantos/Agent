import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tests.fixtures import make_docx, make_pdf, make_pptx

MARKDOWN = b"""# Deployment Runbook

## Rolling back a release

If the canary reports elevated error rates, roll back with `deploy rollback`.
The rollback drains connections before swapping the previous image back in.

## Paging

Page the on-call engineer through the escalation channel when the error budget
is exhausted for two consecutive windows.
"""


def upload(client, name, data):
    response = client.post("/api/documents", files={"files": (name, data)})
    assert response.status_code == 201, response.text
    payload = response.json()
    assert not payload["errors"], payload["errors"]
    return payload["added"][0]


def test_status_reports_a_working_configuration(app_client):
    payload = app_client.get("/api/status").json()
    assert payload["stats"]["documents"] == 0
    assert payload["embedding"]["stale"] is False
    assert "pdf" in payload["supported_extensions"]
    assert "docx" in payload["supported_extensions"]
    assert "pptx" in payload["supported_extensions"]
    assert "md" in payload["supported_extensions"]


def test_markdown_roundtrip_ingest_search_read(app_client, wait_ready):
    doc = upload(app_client, "runbook.md", MARKDOWN)
    ready = wait_ready(app_client, doc["id"])
    assert ready["status"] == "ready", ready.get("error")
    assert ready["n_chunks"] >= 1

    hits = app_client.post("/api/search", json={"query": "roll back a release"}).json()
    assert hits["results"], "expected the runbook to match"
    top = hits["results"][0]
    assert top["document_id"] == doc["id"]
    assert "<mark>" in top["snippet_html"]

    # The offsets a hit carries must address the same text in the reader view.
    text = app_client.get(f"/api/documents/{doc['id']}/text").json()["text"]
    assert text[top["start_char"] : top["end_char"]] == top["text"]


def test_pdf_docx_pptx_are_extracted(app_client, wait_ready):
    pdf = upload(
        app_client,
        "quarterly.pdf",
        make_pdf(
            [
                ["Quarterly Report", "Revenue reached 41 million dollars."],
                ["Outlook", "We expect margin compression in the next quarter."],
            ]
        ),
    )
    docx = upload(
        app_client,
        "spec.docx",
        make_docx(
            "Widget Specification",
            [
                "The widget exposes a REST interface over HTTPS.",
                "Authentication uses short-lived bearer tokens.",
            ],
        ),
    )
    pptx = upload(
        app_client,
        "pitch.pptx",
        make_pptx(
            [
                ("Roadmap", "Ship the ingestion pipeline in the first quarter."),
                ("Hiring", "Two backend engineers and one designer."),
            ]
        ),
    )

    for doc in (pdf, docx, pptx):
        ready = wait_ready(app_client, doc["id"])
        assert ready["status"] == "ready", f"{doc['filename']}: {ready.get('error')}"
        assert ready["n_chunks"] >= 1

    assert (
        app_client.post("/api/search", json={"query": "margin compression"})
        .json()["results"][0]["document_id"]
        == pdf["id"]
    )
    assert (
        app_client.post("/api/search", json={"query": "bearer tokens"})
        .json()["results"][0]["document_id"]
        == docx["id"]
    )

    deck = app_client.post("/api/search", json={"query": "ingestion pipeline"}).json()
    assert deck["results"][0]["document_id"] == pptx["id"]
    assert deck["results"][0]["page"] == 1  # slide number survives into the hit


def test_search_can_be_scoped_to_one_document(app_client, wait_ready):
    a = upload(app_client, "runbook.md", MARKDOWN)
    b = upload(app_client, "other.md", b"# Other\n\nRolling back is also discussed here.\n")
    wait_ready(app_client, a["id"])
    wait_ready(app_client, b["id"])

    scoped = app_client.post(
        "/api/search", json={"query": "rolling back", "document_ids": [b["id"]]}
    ).json()
    assert scoped["results"]
    assert {r["document_id"] for r in scoped["results"]} == {b["id"]}


def test_group_by_document_returns_one_hit_per_document(app_client, wait_ready):
    # Long enough to produce several chunks, all of them on-topic.
    long_doc = b"\n\n".join(
        (
            f"Section {i}. The retention policy governs archived records. "
            + "Records are retained for seven years unless legal hold applies. " * 12
        ).encode()
        for i in range(12)
    )
    doc = upload(app_client, "policy.md", long_doc)
    wait_ready(app_client, doc["id"])

    ungrouped = app_client.post("/api/search", json={"query": "retention policy"}).json()
    grouped = app_client.post(
        "/api/search", json={"query": "retention policy", "group_by_document": True}
    ).json()

    assert len(ungrouped["results"]) > 1
    assert len(grouped["results"]) == 1


def test_duplicate_and_unsupported_uploads_are_rejected_clearly(app_client):
    upload(app_client, "runbook.md", MARKDOWN)

    duplicate = app_client.post(
        "/api/documents", files={"files": ("copy.md", MARKDOWN)}
    ).json()
    assert "already in the library" in duplicate["errors"][0]["error"]

    unsupported = app_client.post(
        "/api/documents", files={"files": ("photo.heic", b"\x00\x01\x02")}
    ).json()
    assert "not supported" in unsupported["errors"][0]["error"]


def test_delete_removes_document_chunks_and_file(app_client, wait_ready):
    doc = upload(app_client, "runbook.md", MARKDOWN)
    wait_ready(app_client, doc["id"])

    assert app_client.get(f"/api/documents/{doc['id']}/raw").status_code == 200
    assert app_client.delete(f"/api/documents/{doc['id']}").status_code == 200

    assert app_client.get(f"/api/documents/{doc['id']}").status_code == 404
    assert app_client.post("/api/search", json={"query": "rollback"}).json()["results"] == []
    assert app_client.get("/api/status").json()["stats"]["chunks"] == 0


def test_reindex_rebuilds_without_losing_the_document(app_client, wait_ready):
    doc = upload(app_client, "runbook.md", MARKDOWN)
    before = wait_ready(app_client, doc["id"])

    assert app_client.post(f"/api/documents/{doc['id']}/reindex").status_code == 200
    after = wait_ready(app_client, doc["id"])

    assert after["status"] == "ready"
    assert after["n_chunks"] == before["n_chunks"]
    assert app_client.post("/api/search", json={"query": "escalation channel"}).json()["results"]


def test_malformed_query_does_not_error(app_client, wait_ready):
    doc = upload(app_client, "runbook.md", MARKDOWN)
    wait_ready(app_client, doc["id"])

    for query in ['rollback OR (', '"unclosed', "AND NOT *", "-- ;"]:
        response = app_client.post("/api/search", json={"query": query})
        assert response.status_code == 200, query


def test_ask_falls_back_to_retrieval_without_an_api_key(app_client, wait_ready):
    doc = upload(app_client, "runbook.md", MARKDOWN)
    wait_ready(app_client, doc["id"])

    payload = app_client.post("/api/ask", json={"query": "how do I roll back?"}).json()
    assert payload["results"], "retrieval should still work"
    assert payload["answer"] is None
    assert "ANTHROPIC_API_KEY" in payload["answer_error"]


def test_broken_files_fail_cleanly_without_leaking_paths(app_client, wait_ready):
    broken = {
        "corrupt.pdf": b"%PDF-1.4\nnot actually a pdf\n",
        "corrupt.docx": b"PK\x03\x04 not a real docx",
        "blank.md": b"   \n\n\t\n   ",
    }
    for name, data in broken.items():
        doc = upload(app_client, name, data)
        result = wait_ready(app_client, doc["id"])
        assert result["status"] == "failed", name
        assert result["error"], name
        # The stored file lives under an opaque id; neither that nor the
        # library path should ever reach the browser.
        assert "/" not in result["error"].replace("/api", ""), result["error"]
        assert doc["id"] not in result["error"], result["error"]

    # A failed document must not leave chunks or vectors behind.
    assert app_client.get("/api/status").json()["stats"]["chunks"] == 0


def test_oversized_and_empty_uploads_are_refused(app_client):
    oversized = app_client.post(
        "/api/documents", files={"files": ("big.txt", b"x" * (65 * 1024 * 1024))}
    ).json()
    assert "larger than" in oversized["errors"][0]["error"]

    empty = app_client.post(
        "/api/documents", files={"files": ("nothing.txt", b"")}
    ).json()
    assert "empty" in empty["errors"][0]["error"]


def test_concurrent_uploads_all_index_successfully(app_client, wait_ready):
    """Documents indexing in parallel used to fail with 'database is locked'.

    The documents have to be big enough that two of them are inside their write
    transaction at the same time — with small files the pool serializes by
    accident and the bug hides.
    """
    body = "\n\n".join(
        f"Section {n}. The retention policy governs archived records and the "
        f"escalation path for incident {n}." for n in range(400)
    ).encode()
    files = [
        ("files", (f"concurrent-{i}.md", f"# Doc {i}\n\n".encode() + body))
        for i in range(8)
    ]
    response = app_client.post("/api/documents", files=files)
    assert response.status_code == 201, response.text
    added = response.json()["added"]
    assert len(added) == 8

    for doc in added:
        ready = wait_ready(app_client, doc["id"], timeout=60)
        assert ready["status"] == "ready", f"{doc['filename']}: {ready.get('error')}"

    assert app_client.get("/api/status").json()["stats"]["documents"] == 8


def test_nonsense_query_returns_nothing_rather_than_noise(app_client, wait_ready):
    doc = upload(app_client, "runbook.md", MARKDOWN)
    wait_ready(app_client, doc["id"])

    # Vector search always has a nearest neighbour; without a similarity floor
    # a typo would return the least-unrelated passage as if it were a match.
    noise = app_client.post(
        "/api/search", json={"query": "zzzqwertyuiop asdfghjkl"}
    ).json()
    assert noise["results"] == []

    # A real query still works, and an exact keyword hit is never floored out.
    assert app_client.post("/api/search", json={"query": "escalation channel"}).json()["results"]


def test_web_client_is_served(app_client):
    page = app_client.get("/")
    assert page.status_code == 200
    assert "RAG Library" in page.text
