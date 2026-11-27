"""Train MotionAdapter, run FootAnchor, view predictions, or evaluate on EMDB-2."""

import argparse
from importlib import import_module

from . import __version__


COMMANDS = {
    "train": ".training",
    "demo": ".online",
    "run-emdb2": ".evaluation.run_emdb2",
    "view": ".viewer.app",
    "evaluate": ".evaluation.evaluate_emdb2",
    "export-weights": ".export",
}


def main(argv=None):
    parser = argparse.ArgumentParser(prog="footanchor", description=__doc__)
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("command", choices=COMMANDS, nargs="?", help="run a command with --help to see its options")
    parser.add_argument("options", nargs=argparse.REMAINDER, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 0
    command = import_module(COMMANDS[args.command], __package__)
    return command.main(args.options, prog=f"footanchor {args.command}")
