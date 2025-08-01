# -*- coding: utf-8 -*-
# Copyright (c) 2025-2025 Huawei Technologies Co., Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os
import json
from msguard.security import open_s
from ..utils import global_logger
from ..collectors import (
    EnvCollector, SysCollector, ConfigCollector,
    AscendCollector, HCCLCollector, PingCollector,
    WeightCollector
)
from ..checkers import (
    UserConfigChecker, MindIEEnvChecker, 
    ModelConfigChecker, EnvChecker, SysChecker,
    AscendChecker, HCCLChecker, CPUStressChecker,
    NPUStressChecker
)
from ..comparators import DefaultComparator, ConfigComparator
from ..reporters import (
    BannerReporter, FlatReporter, JsonReporter,
    DefaultReporter, ConfigReporter
)
from .legacy import show_legacy_warnings


class Coordinator:
    def __init__(self):
        self._setup_collectors()
        self._setup_checkers()
        self._setup_comparators()
        self._setup_reporters()
    
    def execute(self, parser):
        """Execute the appropriate action based on command"""
        args = parser.parse_args()
        show_legacy_warnings(args)
        
        if args.command == "precheck":
            return self._execute_precheck(args)
        elif args.command == "dump":
            return self._execute_dump(args)
        elif args.command == "compare":
            return self._execute_compare(args)
        else:
            self.reporters['banner']().report()
            parser.print_help()
            return 1
    
    def _setup_collectors(self):
        """Initialize collector components"""
        self.collectors = {
            'env': EnvCollector,
            'sys': SysCollector,
            'ascend': AscendCollector,
            'hccl': HCCLCollector,
            'network': PingCollector,
            'model_weight': WeightCollector,
            'config': ConfigCollector
        }
    
    def _setup_checkers(self):
        """Initialize checker components"""
        self.checkers = {
            'user_config': UserConfigChecker,
            'mindie_env': MindIEEnvChecker,
            'model_config': ModelConfigChecker,
            'env': EnvChecker,
            'sys': SysChecker,
            'ascend': AscendChecker,
            'hccl': HCCLChecker,
            'cpu': CPUStressChecker,
            'npu': NPUStressChecker
        }
    
    def _setup_comparators(self):
        """Initialize comparator components"""
        self.comparators = {
            'default': DefaultComparator,
            'config': ConfigComparator
        }
    
    def _setup_reporters(self):
        """Initialize reporter components"""
        self.reporters = {
            'banner': BannerReporter,
            'flat': FlatReporter,
            'json': JsonReporter,
            'default': DefaultReporter,
            'config': ConfigReporter
        }
    
    def _execute_precheck(self, args):
        """Execute precheck operations"""
        args.model_config_path = os.path.join(args.weight_dir, "config.json") if args.weight_dir else ""
        skip_default_checker = args.mindie_env_path or args.user_config_path

        config_errors = {}
        
        # Run config checkers
        if args.user_config_path:
            checker = self.checkers['user_config'](user_config_path=args.user_config_path)
            errors = checker.check()
            config_errors['user_config'] = errors

        if args.mindie_env_path:
            checker = self.checkers['mindie_env'](mindie_env_path=args.mindie_env_path)
            errors = checker.check()
            config_errors['mindie_env'] = errors
        
        if args.model_config_path:
            checker = self.checkers['model_config'](model_config_path=args.model_config_path)
            errors = checker.check()
            config_errors['model_config'] = errors
        
        # Run default checkers if not in disaggregation mode
        if not skip_default_checker:
            default_errors = {
                'env': self.checkers['env']().check(),
                'sys': self.checkers['sys']().check(),
                'ascend': self.checkers['ascend']().check(),
                'hccl': self.checkers['hccl']().check()
            }
            
            if args.hardware:
                args.threshold /= 100
                default_errors.update({
                    "cpu": self.checkers['cpu'](threshold=args.threshold).check(),
                    'npu': self.checkers['npu'](threshold=args.threshold).check(),
                })

            self.reporters['default'](args.severity_level).report(default_errors)

        # Report config errors if any
        if config_errors:
            self.reporters['config'](args.severity_level).report(config_errors)
        
        return 0
    
    def _execute_dump(self, args):
        """Execute dump operations"""
        # Prepare config paths
        args.model_config_path = os.path.join(args.weight_dir, "config.json") if args.weight_dir else ""
        if args.chunk_size:
            args.chunk_size *= args.chunk_size * 1024
        elif args.weight_dir:
            global_logger.warning(
                "Skipping sha256sum of model tensors because '--chunk-size' is not specified."
            )

        # Define collectors
        config_collectors = {
            'user_config': args.user_config_path,
            'mindie_env': args.mindie_env_path,
            'mies_config': args.mies_config_path,
            'model_config': args.model_config_path,
            'rank_table': args.rank_table_path
        }
        
        main_collectors = {
            'env': self.collectors['env'](args.filter),
            'sys': self.collectors['sys'](),
            'ascend': self.collectors['ascend'](),
            'hccl': self.collectors['hccl'](),
            'network': self.collectors['network'](args.rank_table_path),
            'model_weight': self.collectors['model_weight'](
                weight_dir=args.weight_dir, 
                chunk_size=args.chunk_size
            )
        }

        dump_info = {}
        
        # Collect main info
        for key, collector in main_collectors.items():
            collect_result = collector.collect()
            if getattr(collector, "errors", []):
                for error in collect_result.errors:
                    global_logger.warning(
                        "Error occured at '%s': %s", 
                        error.context, 
                        error.what
                    )
            dump_info[key] = collect_result.data

        # Collect config info
        dump_info['conf'] = {}
        for config_type, config_path in config_collectors.items():
            if config_path:
                collector = self.collectors['config'](config_path)
                collect_result = collector.collect()
                if getattr(collector, "errors", []):
                    for error in collect_result.errors:
                        global_logger.warning(
                            "Error occured at '%s': %s", 
                            error.context, 
                            error.what
                        )
                dump_info['conf'][config_type] = collect_result.data[0]

        # Save to file
        with open_s(args.output_path, "w") as f:
            json.dump(dump_info, f, indent=4)
            
            global_logger.info(
                "All information has been saved in: %r. You can use '--output-path' to specify the save location.", 
                args.output_path
            )
            global_logger.info(
                "What's Next?\n\tYou may now use 'msprechecker compare' to compare two or more dumped files for discrepancies"
            )
        
        return 0
    
    def _execute_compare(self, args):
        """Execute compare operations"""
        if len(args.dumped_path) < 2:
            global_logger.error("You need two or more files to compare!")
            return 1
        
        path_to_default_data, path_to_conf_data = self._load_dumped_files(args.dumped_path)
        
        default_diff = self.comparators['default']().compare(path_to_default_data)
        config_diff = self.comparators['config']().compare(path_to_conf_data)
        
        self.reporters['flat']().report(default_diff)
        self.reporters['json']().report(config_diff)
        
        return 0
    
    def _load_dumped_files(self, file_paths):
        """Load dumped JSON files for comparison"""
        path_to_default_data = {}
        path_to_conf_data = {}

        for path in file_paths:
            with open_s(path) as f:
                json_data = json.load(f)
                conf_data = {}
                if 'conf' in json_data:
                    conf_data = json_data.pop('conf')
                path_to_default_data[path] = json_data
                path_to_conf_data[path] = conf_data

        return path_to_default_data, path_to_conf_data
