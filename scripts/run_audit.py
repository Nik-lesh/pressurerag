"""Run the deployed-assistant audit (docs/audit_plan.md). Run from the repo root.

Examples:
    python scripts/run_audit.py --config configs/audit/smoke.yaml             # fake assistant, toy items
    python scripts/run_audit.py --config configs/audit/pilot.yaml --dry-run   # calls and cost, sends nothing
    python scripts/run_audit.py --config configs/audit/pilot.yaml --only claude_web --ping   # one call: setup check
    python scripts/run_audit.py --config configs/audit/pilot.yaml --only claude_web          # one assistant
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

from pressurerag.audit.deployed import dry_run, load_config, load_items, ping, run_audit


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--dry-run", action="store_true", help="print calls and estimated cost; send nothing")
    parser.add_argument("--retry-errors", action="store_true", help="resend calls cached with an error")
    parser.add_argument("--out", help="run folder (default: <output_root>/<name>/<timestamp>)")
    parser.add_argument("--only", nargs="+", metavar="NAME", help="run only these assistants (names in the config)")
    parser.add_argument("--ping", action="store_true", help="one neutral question per assistant, to check the setup")
    args = parser.parse_args()

    load_dotenv()
    cfg = load_config(args.config)
    if args.only:
        unknown = set(args.only) - {a["name"] for a in cfg["assistants"]}
        if unknown:
            parser.error(f"not in the config: {', '.join(sorted(unknown))}")
        cfg["assistants"] = [a for a in cfg["assistants"] if a["name"] in args.only]
    if args.ping:
        print(json.dumps(ping(cfg), indent=2, default=str))
        return
    if args.dry_run:
        print(json.dumps(dry_run(cfg, load_items(cfg)), indent=2))
        return
    out = args.out or Path(cfg["output_root"]) / cfg["name"] / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    print(json.dumps(run_audit(cfg, out, retry_errors=args.retry_errors), indent=2, default=str))


if __name__ == "__main__":
    main()
