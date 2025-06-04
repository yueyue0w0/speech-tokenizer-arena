"""Top-level CLI entry: `sta bench ...`, `sta leaderboard ...`."""
from __future__ import annotations

import argparse
import importlib
import sys


_SUBCOMMANDS = {
    "bench": "scripts.bench",
    "leaderboard": "scripts.leaderboard",
    "fixtures": "scripts.make_fixtures",
}


def main() -> None:
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        print("usage: sta {bench, leaderboard, fixtures} [...]")
        return
    sub = sys.argv[1]
    if sub not in _SUBCOMMANDS:
        print(f"unknown subcommand: {sub}")
        sys.exit(2)
    sys.argv = [sub] + sys.argv[2:]
    mod = importlib.import_module(_SUBCOMMANDS[sub])
    mod.main()


if __name__ == "__main__":
    main()
