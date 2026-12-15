import argparse
import os
from pathlib import Path

DEFAULT_CASE = "netease_c50_m32_b00"


def arguments():
    parser = argparse.ArgumentParser(
        prog="elicitation",
        description="Coordinated preference elicitation",
        epilog="Run from the checkout or set ELICITATION_DATA to the data directory.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    def command(name, help):
        sub = commands.add_parser(name, help=help, description=help)
        sub.add_argument(
            "--output", type=Path, help="New directory for results (default: runs/<command>)"
        )
        return sub

    commands.add_parser("verify", help="Check input and result digests")
    command(
        "panels", "Optimize reviewer counts and pricing, then replay professional rankings"
    ).add_argument(
        "--smoke",
        action="store_true",
        help="Compare count programs with exhaustive assignments on small instances",
    )
    command("certificates", "Check all saved exact allocation and pricing certificates")
    command("assignments", "Check four-reviewer staffing on MultiPref and Community Alignment")
    cases = command(
        "network", "Run six assignment policies on responder networks"
    ).add_mutually_exclusive_group()
    cases.add_argument(
        "--case", default=DEFAULT_CASE, help=f"Network identifier (default: {DEFAULT_CASE})"
    )
    cases.add_argument("--all", action="store_true", help="Run every network in the registry")
    command("audit-networks", "Verify capacity and cost over all assignment states")
    policy = command("policy", "Choose the least expensive feasible rule from saved candidates")
    policy.add_argument("--case", default=DEFAULT_CASE)
    policy.add_argument("--start", type=int, choices=(1, 2), default=1)
    policy.add_argument("--fees", choices=("unit", "hash"), default="unit")
    policy.add_argument("--budget", type=int, required=True)
    command("learning", "Fit linear and logistic heads on professional rankings")
    command("alignment", "Evaluate saved predictions against human preference targets")
    command("tables", "Recompute the six numerical tables as CSV")
    train = command(
        "train", "Fit one adapter with external model weights and prepared inputs on CUDA"
    )
    train.add_argument(
        "--model", type=Path, required=True, help="Local Qwen2.5-0.5B-Instruct directory"
    )
    train.add_argument(
        "--inputs",
        type=Path,
        required=True,
        help="Prepared tokens and reference features matching data/alignment/inputs.json",
    )
    train.add_argument(
        "--method", required=True, help="Assignment rule in data/alignment/designs"
    )
    train.add_argument("--seed", type=int, required=True, choices=(1, 2))
    return parser.parse_args()


def main():
    args = arguments()
    if not __debug__:
        raise SystemExit("Run with Python assertions enabled.")
    os.environ.update(OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")
    if args.command != "verify":
        out = (args.output or Path("runs") / args.command).resolve()
        os.environ["ELICITATION_OUTPUT"] = str(out)
    from .paths import DATA, OUTPUT, PANELS, ROOT, verify_data, write

    if args.command == "verify":
        verify_data()
        return
    if any(
        OUTPUT.is_relative_to(p)
        for p in (DATA, ROOT / "elicitation", ROOT / "tests", ROOT / ".git")
    ):
        raise SystemExit("Choose a directory outside source files, inputs and version control.")
    if OUTPUT.exists():
        raise SystemExit(f"Choose a new --output directory. Already exists: {OUTPUT}")
    OUTPUT.mkdir(parents=True)
    if args.command == "panels":
        from .panels.workflow import run

        run(smoke=args.smoke)
    elif args.command == "certificates":
        from .panels.checks import main as check

        check(PANELS)
    elif args.command == "assignments":
        from .designs.replay import run

        run()
    elif args.command == "network":
        from .networks.replay import run

        run(args.case, args.all)
    elif args.command == "audit-networks":
        from .networks.audit import main as audit

        audit()
    elif args.command == "policy":
        from .networks.policy import menu

        fee = "unit" if args.fees == "unit" else "fixed_hash_fee"
        result = menu(args.case, args.start + 2, fee, args.budget)
        write(OUTPUT / "policy.json", result)
        print(result["status"], result["chosen"])
    elif args.command == "learning":
        from .learning.workflow import run

        run()
    elif args.command == "alignment":
        from .alignment.evaluation import run

        run()
    elif args.command == "tables":
        from .tables.workflow import run

        run()
    elif args.command == "train":
        from .alignment.training import train

        train(args)
    print(f"Results: {OUTPUT}")


if __name__ == "__main__":
    main()
