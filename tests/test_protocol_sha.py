"""protocol_sha ignores derived counts and nothing else (story 128.38)."""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

import protocol_sha as ps

SPAN = b"<!--fact:conformance_cases_total-->"
END = b"<!--/fact-->"
REAL = ps.PROTOCOL.read_bytes()


def _synced(value: bytes) -> bytes:
    head, rest = REAL.split(SPAN, 1)
    return head + SPAN + value + END + rest.split(END, 1)[1]


def test_a_fact_sync_keeps_the_sha() -> None:
    a, b = _synced(b"1112"), _synced(b"1,191")
    # The defect: the plain file hash moves on a sync.
    assert hashlib.sha256(a).hexdigest() != hashlib.sha256(b).hexdigest()
    assert ps.protocol_sha(a) == ps.protocol_sha(b) == ps.protocol_sha(REAL)


@pytest.mark.parametrize("old, new", [
    (b"10,000 bootstrap resamples", b"1,000 bootstrap resamples"),
    (b"The 5pp margin", b"The 4pp margin"),
    (SPAN, b"<!--fact:keywords-->"),
])
def test_any_other_edit_moves_the_sha(old: bytes, new: bytes) -> None:
    changed = REAL.replace(old, new, 1)
    if changed == REAL:
        pytest.fail(f"{old!r} is not in the protocol: the test proves nothing")
    assert ps.protocol_sha(changed) != ps.protocol_sha(REAL)


@pytest.mark.parametrize("text", [
    SPAN + b"the margin is now 1pp" + END,
    SPAN + b"12",
    b"12" + END,
    SPAN + END,
])
def test_a_span_that_could_hide_text_is_refused(text: bytes) -> None:
    with pytest.raises(ps.ProtocolError):
        ps.protocol_sha(text)


def test_the_scorecard_states_the_current_sha() -> None:
    assert ps.main(["--check"]) == 0


def test_check_fails_on_an_unrecorded_protocol_edit(tmp_path: Path) -> None:
    edited = tmp_path / "protocol.md"
    edited.write_bytes(REAL + b"\nA late change.\n")
    assert ps.main(["--check", "--protocol", str(edited)]) == 1


def test_check_needs_exactly_one_stated_sha(tmp_path: Path) -> None:
    card = tmp_path / "card.md"
    card.write_text("no sha here\n", encoding="utf-8")
    assert ps.main(["--check", "--scorecard", str(card)]) == 2
