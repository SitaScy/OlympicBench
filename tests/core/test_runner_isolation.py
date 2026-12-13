"""Verify the isolated runner's time, metadata, environment and wire boundaries."""

from __future__ import annotations

import os
import socket
import struct
import tempfile
from pathlib import Path

import pytest

from olympics.core.registry import make_event
from olympics.core.runner import _reply, run_attempt_isolated


def test_parent_measures_elapsed_time_and_worker_cannot_read_seed(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("OLYMPICS_SEED_SALT", "test-only-salt")
    monkeypatch.setenv("OLYMPICS_EVAL_SEEDS", "101")
    monkeypatch.setenv("OLYMPICS_VERIFIER_OUT", "private-directory")
    # Keep the test policy readable for the unprivileged worker under root CI.
    with tempfile.TemporaryDirectory(dir="/tmp" if os.name == "posix" else None) as directory:
        Path(directory).chmod(0o755)
        policy = Path(directory) / "policy.py"
        policy.write_text(
            """
import os
import time
from olympics.sdk import AthletePolicy, G1StandingHelper

assert not any(key.startswith("OLYMPICS_") for key in os.environ)
assert not hasattr(os, "geteuid") or os.geteuid() != 0
time.perf_counter = lambda: 0.0

class SubmittedPolicy(AthletePolicy):
    def reset(self, meta):
        assert "seed" not in meta
        self.stand = G1StandingHelper(meta).stand_action

    def act(self, obs):
        time.sleep(0.04)
        return self.stand
"""
        )
        policy.chmod(0o644)
        event = make_event("sprint_100m")
        _, result = run_attempt_isolated(event, f"{policy}:SubmittedPolicy", seed=101)
        assert result.seed == 101
        assert event._effective_seed != 101
        assert not result.integrity_ok
        assert event.guard.report.step_timeouts == 6
        assert any("per-step time limit" in msg for msg in result.integrity_errors)


@pytest.mark.parametrize(
    ("packet", "expected"),
    [
        (struct.pack("!I", 0xFFFFFFFF), ValueError),
        (struct.pack("!I", 1) + b"?", ValueError),
        (struct.pack("!I", 4096) + b"A", TimeoutError),
    ],
)
def test_reject_malformed_or_incomplete_worker_frames(packet: bytes, expected: type[Exception]):
    parent, worker = socket.socketpair()
    with parent, worker:
        worker.sendall(packet)
        with pytest.raises(expected):
            _reply(parent, b"A", 0.05)
