"""Command line: regime-beta fetch | fit | bootstrap | evaluate | report | verify | prereg | all.

SPEC 9.8.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from regime_beta.config import (
    DEFAULT_CONFIG,
    PANEL_META_FILE,
    Config,
    ConfigError,
    load_config,
    parse_model_id,
)

COMMANDS = {
    "fetch": "download and cache prices and factors, run the quality gates, build the panel",
    "fit": "fit every candidate (K, scale link) on train and full sample, certify, select",
    "bootstrap": "parametric bootstrap of the analysis model",
    "evaluate": "forecasts, tests, beta paths, contrasts and diagnostics",
    "report": "figures and tables from the artifacts",
    "verify": "recompute the artifact checksums and report any difference",
    "prereg": "create, check or update the pre-registration lock, or record the data vintage",
    "all": "fetch, fit, bootstrap, evaluate, report and write checksums in one go",
    "extend": "exploratory, not pre-registered: backtests, networks, propagators, TD, Wasserstein",
    "health": "health check of the environment, every procedure, the artifacts and the gateway",
}


def _model_arg(value: str) -> str:
    try:
        parse_model_id(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="regime-beta",
        description="Regime-switching Fama-French five-factor betas for US sector ETFs (Stage 1).",
    )
    sub = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")
    for name, help_text in COMMANDS.items():
        cmd = sub.add_parser(name, help=help_text, description=help_text)
        cmd.add_argument(
            "--config",
            default=str(DEFAULT_CONFIG),
            help="experiment config (default: %(default)s)",
        )
        if name in ("fetch", "all"):
            cmd.add_argument(
                "--refresh",
                action="store_true",
                help="download again instead of reusing the newest cached raw files",
            )
        if name == "prereg":
            mode = cmd.add_mutually_exclusive_group(required=True)
            mode.add_argument("--init", action="store_true", help="create prereg.lock")
            mode.add_argument("--check", action="store_true", help="compare files with the lock")
            mode.add_argument("--update", action="store_true", help="rewrite after an amendment")
            mode.add_argument(
                "--record-data",
                action="store_true",
                help="record the raw-data vintage of the fetched panel (once, before any fit)",
            )
        if name in ("fit", "all"):
            cmd.add_argument(
                "--models",
                type=_model_arg,
                nargs="+",
                metavar="MODEL",
                help="model ids such as k3_shared (default: every candidate)",
            )
    return parser


def run_prereg(args: argparse.Namespace, cfg: Config) -> int:
    from regime_beta import prereg

    try:
        if args.init:
            prereg.init()
            print("prereg.lock created; commit it with the prereg tag")
        elif args.update:
            prereg.update()
            print("prereg.lock updated after the new amendment")
        elif args.record_data:
            state = prereg.record_data(cfg.processed_dir / PANEL_META_FILE)
            for role, digest in state.data_vintage.items():
                print(f"prereg: recorded {role} {digest[:16]}")
            print("prereg.lock now holds the data vintage; commit it before the first fit")
        else:
            problems = prereg.check()
            for problem in problems:
                print(f"prereg: {problem}")
            if not problems:
                print("prereg: SPEC sections 1 to 8 and the experiment configs match prereg.lock")
            return 1 if problems else 0
    except prereg.PreregError as exc:
        print(f"prereg error: {exc}", file=sys.stderr)
        return 1
    return 0


def data_lock_problems(cfg: Config) -> list[str]:
    """Reasons not to fit this experiment's panel under prereg.lock (SPEC 9.9). Experiments the
    lock does not list (smoke, temporary test configs) are not checked."""
    from regime_beta import prereg

    try:
        if not prereg.is_locked_experiment(cfg.name):
            return []
        return prereg.check_data(cfg.processed_dir / PANEL_META_FILE)
    except prereg.PreregError as exc:
        return [str(exc)]


def pinned_raw_files(cfg: Config) -> dict[str, str] | None:
    """Raw-file digests that fetch must reuse for a locked experiment (SPEC 3.5), {} when it
    may choose, or None (after printing why) when the lock cannot be read."""
    from regime_beta import prereg

    try:
        if not prereg.is_locked_experiment(cfg.name):
            return {}
        return prereg.pinned_vintage()
    except prereg.PreregError as exc:
        print(f"prereg error: {exc}", file=sys.stderr)
        return None


def run_command(cfg: Config, args: argparse.Namespace) -> int:
    if args.command == "prereg":
        return run_prereg(args, cfg)

    from regime_beta.experiment import run

    if args.command in ("fetch", "all"):
        pinned = pinned_raw_files(cfg)
        if pinned is None:
            return 1
        if pinned and args.refresh:
            print(
                "prereg: the data vintage is recorded in prereg.lock; a new download needs an "
                "amendment in SPEC section 15 and `regime-beta prereg --update` first",
                file=sys.stderr,
            )
            return 1
        try:
            run.fetch(cfg, refresh=args.refresh, pinned=pinned)
        except NotImplementedError:
            raise
        except (RuntimeError, OSError, ValueError) as exc:  # gates, downloads, missing files
            message = f"fetch failed: {exc}"
            print(message.encode("ascii", errors="replace").decode("ascii"), file=sys.stderr)
            return 1
    if args.command in ("fit", "all"):
        unknown = sorted(set(args.models or ()) - set(cfg.model_ids()))
        if unknown:
            print(f"not candidate models of this experiment: {', '.join(unknown)}", file=sys.stderr)
            return 2
        problems = data_lock_problems(cfg)
        for problem in problems:
            print(f"prereg: {problem}", file=sys.stderr)
        if problems:
            return 1
        run.fit(cfg, models=args.models)
    if args.command in ("bootstrap", "all"):
        run.bootstrap(cfg)
    if args.command in ("evaluate", "all"):
        run.evaluate(cfg)
    if args.command in ("report", "all"):
        from regime_beta.report.figures import make_figures
        from regime_beta.report.tables import make_tables

        make_figures(cfg)
        make_tables(cfg)
    if args.command == "all":
        from regime_beta.experiment.artifacts import write_checksums

        write_checksums(cfg.results_dir)
    if args.command == "extend":
        from regime_beta.experiment.extend import extend

        extend(cfg)
    if args.command == "health":
        from regime_beta.experiment.extend import health_step

        _, frame = health_step(cfg)
        return 1 if (frame["status"] == "FAIL").any() else 0
    if args.command == "verify":
        changed = run.verify(cfg)
        for path in changed:
            print(f"changed: {path}")
        return 1 if changed else 0
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        cfg = load_config(args.config)
    except (ConfigError, FileNotFoundError) as exc:
        print(f"config error: {exc}", file=sys.stderr)
        return 2
    try:
        return run_command(cfg, args)
    except NotImplementedError as exc:
        print(f"not implemented yet: {exc}; see docs/PLAN.md", file=sys.stderr)
        return 3


if __name__ == "__main__":
    raise SystemExit(main())
