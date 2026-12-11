"""Refine indexed orientation and effective strain from sparse detector counts."""

from __future__ import annotations

import argparse
import shlex
import sys
import time

from anri import utils
from anri.io import params, provenance
from anri.refine.stages import _INPUTS, refine


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse stage options from the same signature used by notebooks."""
    p = argparse.ArgumentParser(prog="python -m anri.refine", description=__doc__)
    commands = p.add_subparsers(dest="command", required=True)
    run = commands.add_parser("refine", aliases=["run"], help="refine one indexed map")
    run.add_argument("populations", help="index populations stage HDF5")
    run.add_argument("sparse", help="sparse pixel file read by the index histogram")
    run.add_argument("--out", help="output HDF5 path")
    run.add_argument("--params", help="TOML parameter file with a [refine] table")
    run.add_argument("--n-cpu", type=int, default=2, help="number of JAX CPU devices (default 2)")
    run.add_argument("--check", action="store_true", help="size the catalogue and return before reading any cells")
    params.add_options(run, refine, skip=_INPUTS)
    show = commands.add_parser("show", help="print the provenance chain")
    show.add_argument("file")
    show.add_argument("--log", action="store_true", help="include the recorded logs")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Run the command or display a stage's provenance."""
    argv = sys.argv[1:] if argv is None else argv
    args = parse_args(argv)
    if args.command == "show":
        print(provenance.show(args.file, log=args.log))
        return
    utils.setup(args.n_cpu)
    begin = time.perf_counter()

    def log(msg: str) -> None:
        print(f"[{time.perf_counter() - begin:7.1f} s] {msg}", flush=True)

    tables, source = params.read(args.params, log=log) if args.params else ({}, None)
    unknown = set(tables) - {"refine", *params.SHARED, *params.EXPERIMENT}
    if unknown:
        raise SystemExit(f"{args.params}: unknown refinement parameter tables {sorted(unknown)}")
    kw, sources = params.resolve(refine, vars(args), params.stage_table(tables, "refine", refine), _INPUTS)
    refine(
        args.populations,
        args.sparse,
        args.out,
        **kw,
        check=args.check,
        log=log,
        command="python -m anri.refine " + shlex.join(argv),
        origin={"sources": sources, "text": source},
    )


if __name__ == "__main__":
    main()
