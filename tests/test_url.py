"""Source resolution — the entry point for all user input."""

from __future__ import annotations

import pytest

from craig_stt.craig.url import DirectSource, LocalSource, RecordingSource, parse_source, redact
from craig_stt.errors import SourceError
from tests.conftest import HOST, KEY, RECORDING_ID


def test_parses_a_share_url_with_its_key():
    assert parse_source(f"{HOST}/rec/{RECORDING_ID}?key={KEY}") == RecordingSource(
        base_url=HOST, recording_id=RECORDING_ID, key=KEY
    )


def test_url_key_wins_over_the_configured_default():
    source = parse_source(f"{HOST}/rec/{RECORDING_ID}?key=fromurl", default_key="fromconfig")

    assert isinstance(source, RecordingSource)
    assert source.key == "fromurl"


def test_configured_key_fills_in_when_the_url_has_none():
    source = parse_source(f"{HOST}/rec/{RECORDING_ID}", default_key="fromconfig")

    assert isinstance(source, RecordingSource)
    assert source.key == "fromconfig"


def test_trailing_slash_and_extra_query_params_are_tolerated():
    source = parse_source(f"{HOST}/rec/{RECORDING_ID}/?key={KEY}&other=1")

    assert isinstance(source, RecordingSource)
    assert source.recording_id == RECORDING_ID


def test_parses_a_direct_download_url():
    source = parse_source(f"{HOST}/dl/job0abc-XYZ_9.flac.zip")

    assert isinstance(source, DirectSource)
    assert source.filename == "job0abc-XYZ_9.flac.zip"
    assert source.base_url == HOST


def test_bare_id_needs_a_configured_base_url():
    with pytest.raises(SourceError, match="base URL"):
        parse_source(RECORDING_ID)


def test_bare_id_resolves_against_the_configured_base_url():
    source = parse_source(RECORDING_ID, default_base_url=f"{HOST}/", default_key=KEY)

    assert source == RecordingSource(base_url=HOST, recording_id=RECORDING_ID, key=KEY)


def test_local_zip_is_a_local_source(tmp_path):
    archive = tmp_path / "export.zip"
    archive.write_bytes(b"")

    assert parse_source(str(archive)) == LocalSource(path=archive)


def test_extracted_directory_is_a_local_source(tmp_path):
    assert parse_source(str(tmp_path)) == LocalSource(path=tmp_path)


def test_unsupported_local_file_is_rejected(tmp_path):
    other = tmp_path / "notes.txt"
    other.write_text("x")

    with pytest.raises(SourceError, match="unsupported local source"):
        parse_source(str(other))


@pytest.mark.parametrize("raw", ["", "   "])
def test_empty_source_is_rejected(raw):
    with pytest.raises(SourceError, match="empty source"):
        parse_source(raw)


@pytest.mark.parametrize(
    "path",
    ["/something/else", "/rec/", "/dl/", "/rec/has spaces", "/api/v1/recordings/x"],
)
def test_unrecognised_url_paths_are_rejected(path):
    with pytest.raises(SourceError, match=r"unrecognised|cannot interpret"):
        parse_source(f"{HOST}{path}")


def test_redact_strips_credentials_from_urls():
    assert redact(f"{HOST}/rec/x?key=secret&delete=other") == f"{HOST}/rec/x?key=***&delete=***"
