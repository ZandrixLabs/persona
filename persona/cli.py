"""Small CLI for the prototype: create a synthetic DNA, verify one, run
the harness. Synthetic data only — there is deliberately no command that
ingests a real person's information in v0.
"""

from __future__ import annotations

import argparse
import json
import sys

from .bundle import create_bundle, verify_and_load
from .errors import DnaError
from .harness import SYNTHETIC_BASE, main as harness_main
from .keys import OwnerKeys
from .synthetic import synthetic_memory


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="persona")
    sub = parser.add_subparsers(dest="command", required=True)

    create = sub.add_parser("create-synthetic", help="create a synthetic-user .dna")
    create.add_argument("--out", required=True)
    create.add_argument("--keys-out", required=True)

    verify = sub.add_parser("verify", help="verify and decrypt a .dna")
    verify.add_argument("bundle")
    verify.add_argument("--keys", required=True)

    sub.add_parser("harness", help="run the nine-test harness")

    args = parser.parse_args(argv)

    if args.command == "create-synthetic":
        keys = OwnerKeys.generate()
        keys.save(args.keys_out)
        manifest_hash = create_bundle(
            args.out, keys, synthetic_memory(), SYNTHETIC_BASE
        )
        print(json.dumps({"bundle": args.out, "manifest_sha256": manifest_hash}))
        return 0
    if args.command == "verify":
        try:
            loaded = verify_and_load(
                args.bundle, OwnerKeys.load(args.keys), {SYNTHETIC_BASE}
            )
        except DnaError as exc:
            print(f"refused ({exc.category}): {exc}", file=sys.stderr)
            return 1
        print(json.dumps({
            "dna_id": loaded.dna_id,
            "generation": loaded.generation,
            "adapter_status": loaded.adapter_status,
            "memory_entries": len(loaded.memory.entries),
            "genome_revision": (
                loaded.genome.revision if loaded.genome else None
            ),
        }))
        return 0
    if args.command == "harness":
        return harness_main()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
