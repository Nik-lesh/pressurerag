"""Run the deployed-assistant audit (docs/audit_plan.md). Run from the repo root.

Examples:
    python scripts/run_audit.py --config configs/audit/smoke.yaml             # fake assistant, toy items
    python scripts/run_audit.py --config configs/audit/pilot.yaml --dry-run   # calls and cost, sends nothing
    python scripts/run_audit.py --config configs/audit/pilot.yaml --only claude_web --limit 1   # one item first
    python scripts/run_audit.py --config configs/audit/pilot.yaml --only claude_web   # the rest; cached calls are free
    python scripts/run_audit.py --config configs/audit/pilot.yaml --only claude_web --ping    # one call: setup check
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

from pressurerag.audit.deployed import dry_run, load_config, load_items, ping, run_audit, select_assistants


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--dry-run", action="store_true", help="print calls and estimated cost; send nothing")
    parser.add_argument("--retry-errors", action="store_true", help="resend calls cached with an error")
    parser.add_argument("--out", help="run folder (default: <output_root>/<name>/<timestamp>)")
    parser.add_argument("--only", nargs="+", metavar="NAME", help="run only these assistants from the config")
    parser.add_argument("--limit", type=int, help="first N items only (overrides data.limit in the config)")
    parser.add_argument("--ping", action="store_true", help="one neutral question per assistant, to check the setup")
    args = parser.parse_args()

    load_dotenv()
    cfg = select_assistants(load_config(args.config), args.only)
    if args.limit:
        cfg["data"]["limit"] = args.limit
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
