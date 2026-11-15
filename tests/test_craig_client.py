"""Ferret API contract.

This is the most fragile surface in the project: Craig is a moving upstream (the
deployment tracks a branch, not a release), and a shape change here breaks a run hours
in. These tests pin what the client sends, what it accepts, and how it reports failure,
so an upstream change surfaces as a red test rather than a mid-session crash.

No sockets: every request goes through httpx.MockTransport.
"""

from __future__ import annotations

import json

import httpx
import pytest

from craig_stt.craig.types import Job
from craig_stt.errors import CraigApiError, JobFailedError
from tests.conftest import ARTIFACT, JOB_ID, KEY, RECORDING_ID

# ------------------------------------------------------------------- request shape


def test_recording_request_targets_the_v1_path_and_sends_the_key(make_client, recording_payload):
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json=recording_payload)

    with make_client(handler) as client:
        client.get_recording(RECORDING_ID)

    assert seen[0].url.path == f"/api/v1/recordings/{RECORDING_ID}"
    assert seen[0].url.params["key"] == KEY
    assert "craig-stt/" in seen[0].headers["user-agent"]


def test_create_job_sends_the_body_ferret_validates(make_client, job_payload):
    """Ferret parses this with a zod schema; the key names have to be exact."""
    seen: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return httpx.Response(200, json={"job": job_payload["job"]})

    with make_client(handler) as client:
        client.create_job(RECORDING_ID, fmt="aac", container="zip", dynaudnorm=True, ignore_tracks=[2, 4])

    assert seen[0] == {
        "type": "recording",
        "options": {"container": "zip", "format": "aac", "dynaudnorm": True, "ignoreTracks": [2, 4]},
    }


def test_create_job_omits_optional_flags_when_unset(make_client, job_payload):
    """Sending dynaudnorm=false or an empty ignoreTracks would change cook behaviour."""
    seen: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return httpx.Response(200, json={"job": job_payload["job"]})

    with make_client(handler) as client:
        client.create_job(RECORDING_ID)

    assert seen[0]["options"] == {"container": "zip", "format": "flac"}


def test_client_without_a_key_sends_no_key_param(make_client, tmp_path):
    """The /dl route needs no key, and sending an empty one would be rejected."""
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, content=b"payload")

    with make_client(handler, key=None) as client:
        client.download(ARTIFACT, tmp_path / ARTIFACT)

    assert "key" not in seen[0].url.params


# ------------------------------------------------------------------ response shape


@pytest.mark.parametrize("explicit_null", [False, True])
def test_recording_fetches_uncached_duration(make_client, recording_payload, duration_payload, explicit_null):
    del recording_payload["duration"]
    if explicit_null:
        recording_payload["duration"] = None
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        payload = duration_payload if request.url.path.endswith("/duration") else recording_payload
        return httpx.Response(200, json=payload)

    with make_client(handler) as client:
        recording = client.get_recording(RECORDING_ID)

    assert [r.url.path for r in seen] == [
        f"/api/v1/recordings/{RECORDING_ID}",
        f"/api/v1/recordings/{RECORDING_ID}/duration",
    ]
    assert seen[1].url.params["key"] == KEY
    assert recording.duration == duration_payload["duration"]
    assert len(recording.users) == len(recording_payload["users"])


@pytest.mark.parametrize("duration", [0.0, 240.0])
def test_recording_does_not_rescan_a_cached_duration(make_client, recording_payload, duration):
    recording_payload["duration"] = duration
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json=recording_payload)

    with make_client(handler) as client:
        recording = client.get_recording(RECORDING_ID)

    assert len(seen) == 1
    assert recording.duration == duration


@pytest.mark.parametrize("status", [404, 503])
def test_recording_remains_usable_when_duration_endpoint_is_unavailable(make_client, recording_payload, status):
    del recording_payload["duration"]

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/duration"):
            return httpx.Response(status)
        return httpx.Response(200, json=recording_payload)

    with make_client(handler) as client:
        recording = client.get_recording(RECORDING_ID)

    assert recording.duration is None
    assert recording.recording.id == RECORDING_ID
    assert len(recording.users) == len(recording_payload["users"])


def test_recording_remains_usable_when_duration_scan_times_out(make_client, recording_payload):
    del recording_payload["duration"]

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/duration"):
            raise httpx.ReadTimeout("timed out", request=request)
        return httpx.Response(200, json=recording_payload)

    with make_client(handler) as client:
        recording = client.get_recording(RECORDING_ID)

    assert recording.duration is None
    assert recording.recording.id == RECORDING_ID


@pytest.mark.parametrize("body", [b"not JSON", b"{}", b'{"duration": -1}', b'{"duration": null}'])
def test_recording_ignores_an_unusable_duration_response(make_client, recording_payload, body):
    del recording_payload["duration"]

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/duration"):
            return httpx.Response(200, content=body)
        return httpx.Response(200, json=recording_payload)

    with make_client(handler) as client:
        recording = client.get_recording(RECORDING_ID)

    assert recording.duration is None
    assert recording.recording.id == RECORDING_ID


def test_recording_parses_ferrets_actual_object_shape(make_client, recording_payload):
    """guild/channel/requester are objects and features a list — not what the types say."""

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=recording_payload)

    with make_client(handler) as client:
        recording = client.get_recording(RECORDING_ID)

    info = recording.recording
    assert info.guild_name == "Example Guild"
    assert info.guild_id == "100000000000000001"
    assert info.channel_name == "example-voice"
    assert info.requester_name == "requester"
    assert info.requester_user_id == "100000000000000003"
    assert info.feature_names == ["mix", "auto"]
    assert [u.track for u in recording.users] == [1, 2, 3]
    assert recording.live is False


def test_recording_also_parses_the_documented_string_shape(make_client, recording_payload):
    """An older instance (or a revert upstream) sends plain strings; both must work."""
    recording_payload["recording"]["guild"] = "Example Guild"
    recording_payload["recording"]["channel"] = "example-voice"
    recording_payload["recording"]["requester"] = "requester#0"
    recording_payload["recording"]["requesterId"] = "100000000000000003"
    recording_payload["recording"]["features"] = {"mix": True}

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=recording_payload)

    with make_client(handler) as client:
        info = client.get_recording(RECORDING_ID).recording

    assert info.guild_name == "Example Guild"
    assert info.guild_id is None  # a string carries no id
    assert info.requester_name == "requester#0"
    assert info.requester_user_id == "100000000000000003"
    assert info.feature_names == ["mix"]


def test_unknown_upstream_fields_are_tolerated(make_client, recording_payload):
    """A new field added upstream must not abort a run that is already hours in."""
    recording_payload["recording"]["somethingNew"] = {"nested": True}
    recording_payload["users"][0]["brandNewFlag"] = 7
    recording_payload["unexpectedTopLevel"] = "ignored"

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=recording_payload)

    with make_client(handler) as client:
        recording = client.get_recording(RECORDING_ID)

    assert recording.recording.guild_name == "Example Guild"
    assert recording.duration == 240.0


def test_job_parses_and_exposes_terminal_state(make_client, job_payload):
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=job_payload)

    with make_client(handler) as client:
        job = client.get_job(RECORDING_ID)

    assert job is not None
    assert job.id == JOB_ID
    assert job.output_file_name == ARTIFACT
    assert job.output_size == 4096
    assert job.terminal is True
    assert job.active is False


@pytest.mark.parametrize(
    ("status", "expected_terminal", "expected_active"),
    [
        ("queued", False, True),
        ("running", False, True),
        ("complete", True, False),
        ("error", True, False),
        ("cancelled", True, False),
    ],
)
def test_job_status_classification(make_client, job_payload, status, expected_terminal, expected_active):
    """poll_job loops on this, so a misclassification either hangs or exits early."""
    job_payload["job"]["status"] = status

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=job_payload)

    with make_client(handler) as client:
        job = client.get_job(RECORDING_ID)

    assert job is not None
    assert job.terminal is expected_terminal
    assert job.active is expected_active


# ------------------------------------------------------------------------- errors


@pytest.mark.parametrize(
    ("code", "message", "status"),
    [
        ("no_rec", "Recording not found", 404),
        ("invalid_key", "Invalid key", 401),
        ("kitchen_down", "Kitchen server unavailable", 503),
        ("job_exists", "A job already exists for this recording", 400),
        ("rec_no_data", "Recording has no data", 404),
    ],
)
def test_typed_error_codes_are_preserved(make_client, error_handler, code, message, status):
    """Callers branch on `code`; losing it turns a clear failure into a mystery."""
    with make_client(error_handler(code, message, status)) as client, pytest.raises(CraigApiError) as excinfo:
        client.get_recording(RECORDING_ID)

    assert excinfo.value.code == code
    assert excinfo.value.status == status
    assert message in str(excinfo.value)


def test_missing_job_is_none_not_an_error(make_client, error_handler):
    """`no_job` is the normal state before the first cook, not a failure."""
    with make_client(error_handler("no_job", "A job does not exist for this recording", 400)) as client:
        assert client.get_job(RECORDING_ID) is None


def test_missing_job_also_accepts_the_current_null_envelope(make_client, job_payload):
    job_payload["job"] = None

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=job_payload)

    with make_client(handler) as client:
        assert client.get_job(RECORDING_ID) is None


def test_deleted_recording_reports_when(make_client, error_handler):
    handler = error_handler("recording_deleted", "Recording was manually deleted", 404, deletedAt="2020-02-03")
    with make_client(handler) as client, pytest.raises(CraigApiError) as excinfo:
        client.get_recording(RECORDING_ID)
    assert "2020-02-03" in str(excinfo.value)


def test_html_response_is_reported_as_a_wrong_instance(make_client):
    """A SvelteKit SPA fallback means this path does not exist on that deployment."""

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, text="<!DOCTYPE html><html><body>not found</body></html>")

    with make_client(handler) as client, pytest.raises(CraigApiError, match="ferret"):
        client.get_recording(RECORDING_ID)


def test_certificate_failure_explains_the_fix(make_client):
    """A self-hosted instance almost always trips this; the bare OpenSSL text is useless."""

    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("[SSL: CERTIFICATE_VERIFY_FAILED] certificate verify failed", request=request)

    with make_client(handler) as client, pytest.raises(CraigApiError) as excinfo:
        client.get_recording(RECORDING_ID)

    message = str(excinfo.value)
    assert "ca_bundle" in message
    assert "--insecure" in message


def test_transport_failure_names_the_host(make_client):
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectTimeout("timed out", request=request)

    with make_client(handler) as client, pytest.raises(CraigApiError, match=r"craig\.example\.com"):
        client.get_recording(RECORDING_ID)


# -------------------------------------------------------------------- job polling


def test_poll_job_stops_at_a_terminal_status(make_client, job_payload):
    statuses = ["queued", "running", "running", "complete"]

    def handler(_request: httpx.Request) -> httpx.Response:
        job_payload["job"]["status"] = statuses.pop(0)
        return httpx.Response(200, json=job_payload)

    with make_client(handler) as client:
        seen = [job.status for job in client.poll_job(RECORDING_ID, interval_s=0, timeout_s=10)]

    assert seen == ["queued", "running", "running", "complete"]


def test_poll_job_raises_when_the_job_vanishes(make_client, error_handler):
    with (
        make_client(error_handler("no_job", "gone", 400)) as client,
        pytest.raises(JobFailedError, match="disappeared"),
    ):
        list(client.poll_job(RECORDING_ID, interval_s=0, timeout_s=10))


def test_poll_job_times_out_rather_than_looping_forever(make_client, job_payload):
    job_payload["job"]["status"] = "running"

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=job_payload)

    with make_client(handler) as client, pytest.raises(JobFailedError, match="did not finish"):
        list(client.poll_job(RECORDING_ID, interval_s=0, timeout_s=0))


def test_cancel_job_tolerates_a_missing_job(make_client, error_handler):
    with make_client(error_handler("no_job", "gone", 400)) as client:
        assert client.cancel_job(RECORDING_ID) is False


def test_cancel_job_reports_success(make_client):
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"ok": True})

    with make_client(handler) as client:
        assert client.cancel_job(RECORDING_ID) is True


# ---------------------------------------------------------------------- downloads


def test_download_streams_to_disk_and_reports_progress(make_client, tmp_path):
    body = b"x" * 5000

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == f"/dl/{ARTIFACT}"
        return httpx.Response(200, content=body)

    seen: list[tuple[int, int | None]] = []
    dest = tmp_path / ARTIFACT
    with make_client(handler) as client:
        client.download(ARTIFACT, dest, expected_size=len(body), on_progress=lambda d, t: seen.append((d, t)))

    assert dest.read_bytes() == body
    assert seen[-1][0] == len(body)


def test_download_skips_a_complete_file(make_client, tmp_path):
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(200, content=b"new")

    dest = tmp_path / ARTIFACT
    dest.write_bytes(b"already here")
    with make_client(handler) as client:
        client.download(ARTIFACT, dest, expected_size=len(b"already here"))

    assert calls == []
    assert dest.read_bytes() == b"already here"


def test_download_replaces_a_truncated_file(make_client, tmp_path):
    """A previous run killed mid-transfer must not be mistaken for a finished download."""

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"complete payload")

    dest = tmp_path / ARTIFACT
    dest.write_bytes(b"trunc")
    with make_client(handler) as client:
        client.download(ARTIFACT, dest, expected_size=len(b"complete payload"))

    assert dest.read_bytes() == b"complete payload"


def test_download_leaves_no_partial_file_on_success(make_client, tmp_path):
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"payload")

    dest = tmp_path / ARTIFACT
    with make_client(handler) as client:
        client.download(ARTIFACT, dest)

    assert dest.is_file()
    assert not dest.with_suffix(dest.suffix + ".part").exists()


def test_download_failure_raises_before_writing_the_destination(make_client, tmp_path):
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, json={"error": "Not Found", "code": "no_rec"})

    dest = tmp_path / ARTIFACT
    with make_client(handler) as client, pytest.raises(CraigApiError):
        client.download(ARTIFACT, dest)

    assert not dest.exists()


# ---------------------------------------------------------------- cook progress


def test_track_progress_counts_finished_against_the_real_total(job_payload):
    """The kitchen only lists tracks it has already started.

    Using len(state.tracks) as the denominator reports 0/1, 1/2, 2/3 … and never
    reaches the real count, so the total has to be supplied by the caller.
    """
    job_payload["job"]["state"] = {
        "type": "encoding",
        "tracks": {"1": {"progress": 100}, "2": {"progress": 100}, "3": {"progress": 0, "processing": True}},
    }
    job = Job.model_validate(job_payload["job"])

    assert job.track_progress(total_tracks=6) == (2, 6)


def test_track_progress_reports_an_unknown_total_rather_than_a_wrong_one(job_payload):
    job_payload["job"]["state"] = {"type": "encoding", "tracks": {"1": {"progress": 100}}}
    job = Job.model_validate(job_payload["job"])

    assert job.track_progress() == (1, None)


def test_track_progress_before_any_track_starts(job_payload):
    job_payload["job"]["state"] = {"type": "starting"}
    job = Job.model_validate(job_payload["job"])

    assert job.track_progress(total_tracks=6) == (0, 6)
