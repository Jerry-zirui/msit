import json

from msguard.security import open_s

from ..comparators import DefaultComparator, ConfigComparator
from ..reporters import FlatReporter, TreeReporter


def load_dumped_files(file_paths):
    path_to_data = {}
    for path in file_paths:
        try:
            with open_s(path) as f:
                path_to_data[path] = json.load(f)
        except Exception as e:
            print(e)
    return path_to_data


def compare_handler(args):
    if len(args.dumped_path) < 2:
        print("You need two or more files to compare")
        return

    path_to_data = load_dumped_files(args.dumped_path)
    diffs = {}
    diffs['env'] = DefaultComparator().compare(path_to_data, "env")
    diffs['sys'] = DefaultComparator().compare(path_to_data, "sys")
    diffs['ascend'] = ConfigComparator().compare(path_to_data, "ascend")
    diffs['conf'] = ConfigComparator().compare(path_to_data, "conf")

    FlatReporter().report(diffs, 'env')
    FlatReporter().report(diffs, 'sys')
    TreeReporter().report(diffs, 'ascend')
    TreeReporter().report(diffs, 'conf')


def setup_compare_parser(subparsers):
    compare_parser = subparsers.add_parser("compare", help="Compare")
    compare_parser.add_argument("dumped_path", nargs="+")

    compare_parser.set_defaults(func=compare_handler)

    return compare_parser
