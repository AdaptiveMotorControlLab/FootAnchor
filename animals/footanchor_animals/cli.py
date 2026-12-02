"""Prepare DigiDogs inputs and evaluate FootAnchor on dogs."""

import argparse
from importlib import import_module

from . import __version__

COMMANDS = {
    "frames": ".prepare.frames",
    "ground-truth": ".prepare.ground_truth",
    "prima": ".prepare.prima",
    "digidogs-model": ".prepare.digidogs_model",
    "camera": ".prepare.camera",
    "evaluate": ".evaluate",
}


def main(argv=None):
    parser = argparse.ArgumentParser(prog="footanchor-animals", description=__doc__)
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("command", choices=COMMANDS, nargs="?", help="run a command with --help to see its options")
    parser.add_argument("options", nargs=argparse.REMAINDER, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 0
    command = import_module(COMMANDS[args.command], __package__)
    return command.main(args.options, prog=f"footanchor-animals {args.command}")
