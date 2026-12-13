"""Evaluation runner supporting both in-process and subprocess-isolated policy execution."""

from __future__ import annotations

import concurrent.futures
import importlib
import importlib.util
import os
import pickle
import re
import signal
import socket
import struct
import subprocess
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import Any

import numpy as np

from olympics.core.base_event import AttemptResult, BaseOlympicEvent, EventResult
from olympics.core.recorder import ReplayRecorder
from olympics.core.registry import make_event
from olympics.core.scoring import aggregate_event_attempts
from olympics.core.sensor_wrapper import SensorConfig
from olympics.sdk.policy_api import AthletePolicy


def load_policy_from_spec(spec: str) -> AthletePolicy:
    """Load an `AthletePolicy` from `module.path:ClassName` or `/path/to/file.py:ClassName`."""
    if ":" not in spec:
        raise ValueError(f"Policy spec must be '<module_or_file>:<ClassName>', got: {spec}")
    target, attr = spec.rsplit(":", 1)
    if target.endswith(".py") or Path(target).exists():
        path = Path(target).resolve()
        mod_spec = importlib.util.spec_from_file_location(path.stem, str(path))
        if mod_spec is None or mod_spec.loader is None:
            raise ImportError(f"Could not load policy file: {path}")
        mod = importlib.util.module_from_spec(mod_spec)
        mod_spec.loader.exec_module(mod)
    else:
        mod = importlib.import_module(target)
    cls_or_fn = getattr(mod, attr)
    policy = cls_or_fn() if callable(cls_or_fn) else cls_or_fn
    if not isinstance(policy, AthletePolicy):
        raise TypeError(f"Loaded object {spec} is not an AthletePolicy instance")
    return policy


_MAX_REPLY = 4096


def _send(sock: socket.socket, data: bytes) -> None:
    sock.sendall(struct.pack("!I", len(data)) + data)


def _receive(sock: socket.socket, timeout: float, limit: int) -> bytes:
    # One deadline includes a partial frame, not just the first available byte.
    deadline = time.monotonic() + timeout

    def read_exactly(n: int) -> bytes:
        parts = bytearray()
        while len(parts) < n:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("Incomplete policy message")
            sock.settimeout(remaining)
            chunk = sock.recv(n - len(parts))
            if not chunk:
                raise EOFError("Policy connection closed")
            parts.extend(chunk)
        return bytes(parts)

    (size,) = struct.unpack("!I", read_exactly(4))
    if size > limit:
        raise ValueError("Oversized policy message")
    return read_exactly(size)


def _policy_worker_loop(policy_spec: str, sock: socket.socket) -> None:
    """Only the worker unpickles data, exclusively from the trusted verifier."""
    try:
        policy = load_policy_from_spec(policy_spec)
        _send(sock, b"N" + str(policy.name).encode()[:256])
        while True:
            # A camera observation can exceed the OS socket buffer.
            cmd, payload = pickle.loads(_receive(sock, 300.0, 128 * 1024 * 1024))
            if cmd == "reset":
                policy.reset(payload)
                _send(sock, b"R")
            elif cmd == "act":
                act = np.asarray(policy.act(payload), dtype=np.float64)
                _send(sock, b"A" + act.tobytes())
    except EOFError:
        pass
    except Exception as exc:  # noqa: BLE001
        _send(sock, b"E" + f"{type(exc).__name__}: {exc}".encode()[: _MAX_REPLY - 1])
    finally:
        sock.close()


def _reply(sock: socket.socket, tag: bytes, timeout: float) -> bytes:
    packet = _receive(sock, timeout, _MAX_REPLY)
    if packet[:1] == b"E":
        raise RuntimeError(packet[1:].decode(errors="replace"))
    if packet[:1] != tag:
        raise ValueError("Invalid policy response")
    return packet[1:]


def _start_worker(policy_spec: str, child: socket.socket) -> subprocess.Popen:
    # Supply a new environment at exec, before Python starts. Clearing os.environ
    # after spawn leaves the original secrets visible via /proc/self/environ.
    env = {
        k: os.environ[k]
        for k in ("PATH", "SYSTEMROOT", "MUJOCO_GL", "PYOPENGL_PLATFORM")
        if k in os.environ
    }
    env.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    options: dict[str, Any] = {}
    if os.name == "posix":
        options.update(pass_fds=(child.fileno(),), start_new_session=True, stdin=subprocess.DEVNULL)
        if os.geteuid() == 0:
            options.update(user=65534, group=65534, extra_groups=())
        socket_expr = "socket.socket(fileno=int(sys.argv[3]))"
    else:  # Windows passes a duplicated socket after creating the process.
        options["stdin"] = subprocess.PIPE
        socket_expr = "socket.fromshare(sys.stdin.buffer.read())"
    bootstrap = (
        "import socket, sys; sys.path.insert(0, sys.argv[1]); "
        "from olympics.core.runner import _policy_worker_loop; "
        f"_policy_worker_loop(sys.argv[2], {socket_expr})"
    )
    proc = subprocess.Popen(
        [
            sys.executable,
            "-I",
            "-B",
            "-c",
            bootstrap,
            str(Path(__file__).resolve().parents[2]),
            policy_spec,
            str(child.fileno()),
        ],
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        **options,
    )
    if os.name != "posix":
        assert proc.stdin is not None
        proc.stdin.write(child.share(proc.pid))
        proc.stdin.close()
    return proc


@contextmanager
def _worker_socket(policy_spec: str) -> Iterator[socket.socket]:
    parent, child = socket.socketpair()
    with parent:
        with child:
            proc = _start_worker(policy_spec, child)
        try:
            yield parent
        finally:
            with suppress(ProcessLookupError):
                if os.name == "posix":
                    os.killpg(proc.pid, signal.SIGKILL)
                else:
                    proc.kill()
            proc.wait()


def run_attempt(
    event: BaseOlympicEvent,
    policy: AthletePolicy,
    seed: int | None = None,
    recorder: ReplayRecorder | None = None,
) -> AttemptResult:
    """Run a single deterministic attempt in-process."""
    try:
        obs, meta = event.reset(seed=seed)
        policy.reset(meta)

        if recorder is not None:
            recorder.start(event)
            recorder.capture(event)

        done = False
        while not done:
            t0 = time.perf_counter()
            action = policy.act(obs)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            obs, done, _ = event.step(action, policy_elapsed_ms=dt_ms)
            if recorder is not None:
                recorder.capture(event)

        return event.finalize()
    finally:
        event.close()


def run_attempt_isolated(
    event: BaseOlympicEvent,
    policy_spec: str,
    seed: int | None = None,
    recorder: ReplayRecorder | None = None,
    step_timeout_s: float = 2.0,
) -> tuple[str, AttemptResult]:
    """Run a single attempt with the policy isolated in a separate process."""
    with _worker_socket(policy_spec) as sock:
        try:
            name = _reply(sock, b"N", 45.0).decode(errors="replace")
            policy_name = re.sub(r"[^A-Za-z0-9._ -]", "_", name)[:128]
            obs, meta = event.reset(seed=seed)
            # Keep the seed in the verifier's attempt record only.
            public_meta = {key: value for key, value in meta.items() if key != "seed"}
            sock.settimeout(10.0)
            _send(sock, pickle.dumps(("reset", public_meta), protocol=5))
            _reply(sock, b"R", 10.0)

            if recorder is not None:
                recorder.start(event)
                recorder.capture(event)

            done = False
            while not done:
                try:
                    payload = pickle.dumps(("act", obs), protocol=5)
                    sock.settimeout(step_timeout_s)
                    start = time.perf_counter()
                    _send(sock, payload)
                    remaining = step_timeout_s - (time.perf_counter() - start)
                    reply = _reply(sock, b"A", remaining)
                    dt_ms = (time.perf_counter() - start) * 1000.0
                    # No pickle or object dtype in the worker-to-verifier direction.
                    action = np.frombuffer(reply, dtype=np.float64)
                except (OSError, EOFError, RuntimeError, ValueError) as exc:
                    event.guard.report.ok = False
                    event.guard.report.errors.append(f"Policy runtime error: {exc}")
                    break
                obs, done, _ = event.step(action, policy_elapsed_ms=dt_ms)
                if recorder is not None:
                    recorder.capture(event)
            return policy_name, event.finalize()
        finally:
            event.close()


def evaluate_event(
    event_id: str,
    policy: AthletePolicy | str,
    seeds: tuple[int, ...] | list[int] | None = None,
    isolated: bool = False,
    video_dir: str | Path | None = None,
    max_workers: int = 1,
    sensor_mode: str | SensorConfig | None = None,
) -> EventResult:
    """Evaluate a policy across all configured seeds for an event.

    When `isolated=True` and `video_dir is None` with multiple seeds, executes up to
    `max_workers` independent subprocesses, preserving per-seed ordering.
    The default is one worker to fit the two-CPU Harbor environment.
    """
    event = make_event(event_id, sensor_config=sensor_mode)
    run_seeds = tuple(seeds) if seeds is not None else event.META.eval_seeds
    policy_name = (
        policy if isinstance(policy, str) else getattr(policy, "name", policy.__class__.__name__)
    )

    if isolated and video_dir is None and len(run_seeds) > 1 and max_workers > 1:
        if not isinstance(policy, str):
            raise ValueError(
                "isolated=True requires a policy spec string '<module_or_file>:<Class>'"
            )
        workers = min(max_workers, len(run_seeds))

        def _eval_one(seed: int) -> tuple[str, AttemptResult]:
            ev_local = make_event(event_id, sensor_config=sensor_mode)
            return run_attempt_isolated(ev_local, policy, seed=seed, recorder=None)

        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            paired = list(pool.map(_eval_one, run_seeds))
        policy_name = paired[-1][0]
        attempts = [res for _, res in paired]
        return aggregate_event_attempts(event.META, policy_name, attempts)

    attempts: list[AttemptResult] = []
    for idx, seed in enumerate(run_seeds):
        rec: ReplayRecorder | None = None
        if video_dir is not None and idx == 0:
            cams = event.get_cameras()
            rec = ReplayRecorder(camera_name=cams[0] if cams else None)

        if isolated:
            if not isinstance(policy, str):
                raise ValueError(
                    "isolated=True requires a policy spec string '<module_or_file>:<Class>'"
                )
            policy_name, res = run_attempt_isolated(event, policy, seed=seed, recorder=rec)
        else:
            pol_obj = load_policy_from_spec(policy) if isinstance(policy, str) else policy
            policy_name = getattr(pol_obj, "name", pol_obj.__class__.__name__)
            res = run_attempt(event, pol_obj, seed=seed, recorder=rec)

        if rec is not None and video_dir is not None:
            rec.save(Path(video_dir) / f"{event_id}_{policy_name}_seed{seed}.mp4")
            rec.close()
        attempts.append(res)

    return aggregate_event_attempts(event.META, policy_name, attempts)
