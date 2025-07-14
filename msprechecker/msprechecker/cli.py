import argparse

from .commands import (
    setup_precheck_parser,
    setup_dump_parser,
    setup_compare_parser
)


def main():
    main_parser = argparse.ArgumentParser()
    subparsers = main_parser.add_subparsers(dest="command", title="Available Commands", metavar="")

    prechecker_parser = setup_precheck_parser(subparsers)
    dump_parser = setup_dump_parser(subparsers)
    compare_parser = setup_compare_parser(subparsers)

    args = main_parser.parse_args()

    if not args.command:
        main_parser.print_help()
        return 1

    args.func(args)
