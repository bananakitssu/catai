import json

from data.filter_corpus import classify_document, filter_corpus


def test_adult_solicitation_requires_reference_and_call_to_action():
    assert classify_document(
        "An ordinary article discussing an adult content platform for research."
    ) is None
    assert classify_document(
        "Promotional message: OnlyFans exclusive content, subscribe now."
    ) == "adult_solicitation"


def test_embedded_image_payload_is_rejected():
    assert classify_document(
        "Article text followed by data:image/png;base64," + ("A" * 100)
    ) == "embedded_data"


def test_navigation_fragments_are_rejected_only_when_multiple_signals_appear():
    assert classify_document("Privacy policy information in an article.") is None
    assert classify_document(
        "Accept all cookies. Skip to content. Privacy policy. Terms of service."
    ) == "web_navigation"


def test_control_character_corruption_is_detected():
    assert classify_document(("normal text " * 20) + ("\x01" * 20)) == "corrupted_text"


def test_filter_preserves_original_and_keeps_provenance_aligned(tmp_path):
    source = tmp_path / "corpus.txt"
    provenance = tmp_path / "corpus.txt.provenance.jsonl"
    output = tmp_path / "filtered.txt"
    output_provenance = tmp_path / "filtered.txt.provenance.jsonl"
    report_path = tmp_path / "report.json"

    source.write_text(
        "A useful educational document with enough ordinary text.\n<EOS>\n\n"
        "OnlyFans exclusive content, subscribe now.\n<EOS>\n\n"
        "A second useful document with distinct information.\n<EOS>\n\n",
        encoding="utf-8",
    )
    provenance.write_text(
        '{"dataset":"sample","id":"one"}\n'
        '{"dataset":"sample","id":"two"}\n'
        '{"dataset":"sample","id":"three"}\n',
        encoding="utf-8",
    )
    original = source.read_bytes()

    report = filter_corpus(
        source, output, provenance, output_provenance, report_path
    )

    assert source.read_bytes() == original
    assert report["documents_seen"] == 3
    assert report["documents_kept"] == 2
    assert report["rejections"] == {"adult_solicitation": 1}
    kept_metadata = [
        json.loads(line)
        for line in output_provenance.read_text(encoding="utf-8").splitlines()
    ]
    assert [row["id"] for row in kept_metadata] == ["one", "three"]
    assert "OnlyFans" not in report_path.read_text(encoding="utf-8")
