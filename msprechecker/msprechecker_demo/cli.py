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

    # if args.command == "dump":
    #     args.model_config_path = os.path.join(args.weight_dir, "config.json") if args.weight_dir else ""
    #     config = Config(args.user_config_path, args.mindie_env_path, args.mies_config_path, args.model_config_path, args.rank_table_path)
    #     dump_info = {}
    #     dump_info['env'] = EnvCollector(args.filter).collect()
    #     dump_info['sys'] = SysCollector().collect()
    #     dump_info['conf'] = ConfigCollector(config).collect()
    #     dump_info['ascend'] = AscendCollector().collect()
    #     dump_info['network'] = NetWorkCollector(config).collect()

    #     import json
    #     with open(args.output_path, "w") as f:
    #         json.dump(dump_info, f, indent=4)

    # if args.command == "precheck":
    #     args.model_config_path = os.path.join(args.weight_dir, "config.json") if args.weight_dir else ""
    #     config = Config(args.user_config_path, args.mindie_env_path, args.mies_config_path, args.model_config_path, args.rank_table_path)

    #     from .a import foo

    #     foo(config.user_config, "msprechecker/presets/A2/arm/config_check_dsr1_pd.yaml")
    #     print()
    #     foo(config.mindie_env, "msprechecker/presets/A2/arm/env_check_dsr1_pd.yaml")
    #     print()

    # import json
    # import shutil
    
    # if args.command == 'compare':
    #     if len(args.dumped_path) < 2:
    #         print("You need two or more files to compare")
    #         compare_parser.print_help()
    #         return 1

    #     path_to_data = {}
    #     for path in args.dumped_path:
    #         with open(path) as f:
    #             path_to_data[path] = json.load(f)

    #     env_to_path = {k: {path: v} for path, data in path_to_data.items() for k, v in data.get('env', {}).items()}
    #     for k in sorted(env_to_path):
    #         v = env_to_path[k]
    #         if len(v) < len(args.dumped_path) or any(x != v.values[0] for x in v.values()):
    #             print("--", k)
    #             for path in args.dumped_path:
    #                 value = v.get(path, "Not Set")
    #                 print(f"  - {path}: {value}")

    #     from collections import defaultdict

    #     env_to_path = defaultdict(dict)
    #     for path, data in path_to_data.items():
    #         for k, v in data.get('env', {}).items():
    #             env_to_path[k][path] = v

    #     for k in sorted(env_to_path):
    #         v = env_to_path[k]
    #         if len(v) < len(args.dumped_path) or any(x != list(v.values())[0] for x in v.values()):
    #             print("--", k)
    #             for path in args.dumped_path:
    #                 value = v.get(path, "Not Set")
    #                 print(f"  - {path}: {value}")

    #     sys_to_path = defaultdict(dict)
    #     for path, data in path_to_data.items():
    #         for k, v in data.get('sys', {}).items():
    #             sys_to_path[k][path] = v

    #     for k in sorted(sys_to_path):
    #         v = sys_to_path[k]
    #         if len(v) < len(args.dumped_path) or any(x != list(v.values())[0] for x in v.values()):
    #             print("--", k)
    #             for path in args.dumped_path:
    #                 value = v.get(path, "Not Set")
    #                 print(f"  - {path}: {value}")

    #     ascend_to_path = defaultdict(dict)
    #     for path, data in path_to_data.items():
    #         for k, v in data.get('sys', {}).items():
    #             ascend_to_path[k][path] = v

    #     for k in sorted(ascend_to_path):
    #         v = ascend_to_path[k]
    #         if len(v) < len(args.dumped_path) or any(x != list(v.values())[0] for x in v.values()):
    #             print("--", k)
    #             for path in args.dumped_path:
    #                 value = v.get(path, "Not Set")
    #                 print(f"  - {path}: {value}")

    #     def traverse_optimized(data, visited_path, file_path, path=()):
    #         """Optimized traversal function that avoids unnecessary recursive calls."""
    #         stack = [(data, path)]
            
    #         while stack:
    #             current_data, current_path = stack.pop()
                
    #             if isinstance(current_data, dict):
    #                 for k, v in current_data.items():
    #                     new_path = current_path + (k,)
    #                     if k == "npuDeviceIds":
    #                         visited_path[new_path][file_path] = v
    #                     else:
    #                         stack.append((v, new_path))
    #             elif isinstance(current_data, list):
    #                 for i, v in enumerate(reversed(current_data)):
    #                     new_path = current_path + (i,)
    #                     stack.append((v, new_path))
    #             else:
    #                 visited_path[current_path][file_path] = current_data

    #     def unflatten_optimized(flat_dict):
    #         """Optimized unflatten function that builds the structure in one pass."""
    #         root = {}
            
    #         for path, value in flat_dict.items():
    #             node = root
    #             for i, part in enumerate(path[:-1]):
    #                 next_part = path[i + 1]
    #                 if isinstance(next_part, int):
    #                     if part not in node:
    #                         node[part] = [{}]
    #                     while len(node[part]) <= next_part:
    #                         node[part].append({})
    #                 else:
    #                     if part not in node:
    #                         node[part] = {}
    #                 node = node[part]
    #             node[path[-1]] = value

    #         return root

    #     # Main processing
    #     def process_data_optimized(path_to_data, dumped_path):
    #         """Optimized version of the entire processing pipeline."""
    #         flatten_data_to_path = defaultdict(dict)
            
    #         # Process all paths in one go
    #         for path, data in path_to_data.items():
    #             conf_data = data.get('conf', {})
    #             traverse_optimized(conf_data, flatten_data_to_path, path, ())
            
    #         # Filter results more efficiently
    #         results = {}
    #         iter_values = iter(flatten_data_to_path.values())
    #         first_value = next(iter_values, None)

    #         if first_value is not None:
    #             for k, v in flatten_data_to_path.items():
    #                 if len(v) < len(dumped_path) or any(x != next(iter(v.values())) for x in v.values()):
    #                     for path in args.dumped_path:
    #                         value = v.get(path, "Not Set")
    #                         results.setdefault(k, {})
    #                         results[k][path] = value
            
    #         return unflatten_optimized(results)

    #     # results = {
    #     #     k: v for k, v in flatten_data_to_path.items()
    #     #     if len(v) < len(args.dumped_path) or any(x != next(iter(v.values())) for x in v.values())
    #     # }
    #     # json_dict = unflatten(results)
    #     results = process_data_optimized(path_to_data, args.dumped_path)
    #     print(json.dumps(results, indent=2))
