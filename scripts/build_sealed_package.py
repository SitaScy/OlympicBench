"""Build the agent-visible sealed copy of the `olympics` package for one event.

The sealed copy holds `olympics.core`, `olympics.sdk`, and the target event only: no baselines,
no tests, no other events. Held-out ``eval_seeds`` tuples in ``core/base_event.py`` and the
event's ``event.py`` are rewritten to ``(0,)``, so the agent sees only the nominal seed. The G1
assets are copied next to it so the package runs standalone:

    <out>/src/olympics/...           put <out>/src on PYTHONPATH
    <out>/assets/menagerie/unitree_g1/

    python scripts/build_sealed_package.py --event sprint_100m --out /tmp/sealed_sprint
    PYTHONPATH=/tmp/sealed_sprint/src python public_eval.py policy.py
"""

from __future__ import annotations

import argparse
import re
import shutil
import sys
import zipfile
from collections.abc import Iterator, Sequence
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
_EVAL_SEEDS = re.compile(r"(eval_seeds(?:\s*:\s*tuple\[int,\s*\.\.\.\])?\s*=\s*)\([^)]*\)")


def _sealed_modules(event_id: str) -> Iterator[tuple[Path, bytes]]:
    """Only include runtime modules, never auxiliary files or nested baseline trees."""
    src = REPO_ROOT / "src" / "olympics"
    if not event_id.isidentifier() or not (src / "events" / event_id / "event.py").is_file():
        raise ValueError(f"unknown event {event_id!r}")
    modules = [src / "__init__.py", src / "events" / "__init__.py"]
    for directory in (src / "core", src / "sdk", src / "events" / event_id):
        modules.extend(directory.glob("*.py"))
    for module in sorted(modules):
        text = module.read_text(encoding="utf-8")
        if module.name in {"base_event.py", "event.py"}:
            text = _EVAL_SEEDS.sub(r"\1(0,)", text)
        yield module.relative_to(src.parent), text.encode("utf-8")


def build_sealed_package(event_id: str, dest_root: Path) -> Path:
    """Write the sealed package under dest_root and return its Python import root."""
    # Refuse to merge into a possibly stale or unsealed package.
    src = dest_root / "src"
    (src / "olympics").mkdir(parents=True)
    for name, payload in _sealed_modules(event_id):
        dest = src / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(payload)
    shutil.copytree(
        REPO_ROOT / "assets" / "menagerie" / "unitree_g1",
        dest_root / "assets" / "menagerie" / "unitree_g1",
    )
    return src


def write_sealed_archive(event_id: str, output: Path) -> None:
    """Snapshot the current source without per-host timestamps or compression drift."""
    with zipfile.ZipFile(output, "w") as archive:
        for name, payload in _sealed_modules(event_id):
            info = zipfile.ZipInfo(name.as_posix())
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            archive.writestr(info, payload)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--event", required=True, help="event id, e.g. sprint_100m")
    ap.add_argument("--out", type=Path, required=True, help="destination directory")
    args = ap.parse_args(argv)
    print(build_sealed_package(args.event, args.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
