#!/usr/bin/env python3
"""protocol_sha: the identity of the Epic 128 evaluation protocol (story 128.38).

`protocol_sha` goes into the BENCH-128 manifest header and every scorecard row. It
must move when the protocol changes and only then. docs/training-reset-128.md also
carries counts that toke's verify_project_facts.py --sync rewrites in place:

    <!--fact:conformance_cases_total-->1112<!--/fact-->

so a plain sha256 of the file moves whenever toke gains a test. protocol_sha is the
sha256 of the file with the value of every such span removed. The span markers and
their keys stay in, so adding, removing or renaming a span is still a change.

Only a whole number may sit in a span. Anything else, and any marker without its
partner, is an error (exit 2), because text inside a span would be outside the sha.

Usage:
    python3 scripts/protocol_sha.py                 print the protocol_sha
    python3 scripts/protocol_sha.py --check         also compare it with the one
                                                    docs/lane-scorecard.md states
Exit: 0 ok, 1 the scorecard states another sha, 2 the input cannot be hashed.
"""
from __future__ import annotations

import argparse
import hashlib
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
PROTOCOL = REPO / "docs" / "training-reset-128.md"
SCORECARD = REPO / "docs" / "lane-scorecard.md"

# Same span grammar as FACT_SPAN in toke/scripts/verify_project_facts.py.
OPEN = rb"<!--\s*fact:[a-z0-9_]+(?:\|,)?\s*-->"
CLOSE = rb"<!--\s*/fact\s*-->"
SPAN = re.compile(rb"(" + OPEN + rb")(\d[\d,]*)(" + CLOSE + rb")")
MARKER = re.compile(rb"<!--\s*/?fact\b")
STATED = re.compile(r"`protocol_sha\s+([0-9a-f]{64})`")


class ProtocolError(Exception):
    """The protocol text, or the sha stated for it, cannot be read exactly."""


def protocol_sha(data: bytes) -> str:
    """sha256 of the protocol text with every derived-fact value removed."""
    normal, spans = SPAN.subn(rb"\1\3", data)
    markers = len(MARKER.findall(data))
    if markers != 2 * spans:
        raise ProtocolError(
            f"{markers} fact markers but {spans} well-formed spans: a span is unclosed, "
            "or holds something other than a whole number")
    return hashlib.sha256(normal).hexdigest()


def stated_sha(scorecard: str) -> str:
    """The one protocol_sha the scorecard's header states."""
    found = STATED.findall(scorecard)
    if len(found) != 1:
        raise ProtocolError(
            f"the scorecard must state `protocol_sha <64 hex>` exactly once, found {len(found)}")
    return str(found[0])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Print or check the protocol_sha.")
    ap.add_argument("--check", action="store_true",
                    help="fail unless the scorecard states this sha")
    ap.add_argument("--protocol", type=Path, default=PROTOCOL)
    ap.add_argument("--scorecard", type=Path, default=SCORECARD)
    args = ap.parse_args(argv)
    try:
        sha = protocol_sha(args.protocol.read_bytes())
        if args.check:
            stated = stated_sha(args.scorecard.read_text(encoding="utf-8"))
            if stated != sha:
                print(f"protocol_sha: FAIL - {args.protocol.name} is {sha}, "
                      f"{args.scorecard.name} states {stated}. If the protocol changed on "
                      "purpose, add its amendment-log row, then restate the sha.",
                      file=sys.stderr)
                return 1
    except (OSError, ProtocolError) as exc:
        print(f"protocol_sha: ERROR - {exc}", file=sys.stderr)
        return 2
    print(sha)
    return 0


if __name__ == "__main__":
    sys.exit(main())
