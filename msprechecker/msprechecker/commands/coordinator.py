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
from abc import ABC, abstractmethod
from typing import Dict, Type
from msguard.security import open_s
from ..utils import global_logger, ConfigErrorHandler
from ..collectors import (
    EnvCollector, SysCollector, ConfigCollector,
    AscendCollector, HCCLCollector, PingCollector,
    WeightCollector, CPUStressCollector, NPUStressCollector
)
from ..checkers import (
    UserConfigChecker, MindIEEnvChecker, 
    ModelConfigChecker, EnvChecker, SysChecker,
    AscendChecker, HCCLChecker, StressChecker
)
from ..comparators import DefaultComparator, ConfigComparator
from ..reporters import Reporter
from .legacy import show_legacy_warnings
from .banner import BannerPresenter
from ..presets import RuleManager


class CollectorFactory:
    """Collector工厂类"""
    _registry = {}

    @classmethod
    def register(cls, collector_cls):
        def decorator(checker_cls):
            cls._registry[collector_cls] = checker_cls
            return checker_cls
        return decorator

    @staticmethod
    def get_collectors(args) -> list:
        """根据参数返回需要的collectors"""
        collectors = [
            EnvCollector(),
            SysCollector(),
            HCCLCollector(),
            AscendCollector()
        ]
        
        if args.user_config_path:
            collectors.append(ConfigCollector(config_path=args.user_config_path))
        
        if args.mindie_env_path:
            collectors.append(ConfigCollector(config_path=args.mindie_env_path))
        
        if args.rank_table_path:
            collectors.extend([
                ConfigCollector(config_path=args.rank_table_path),
                PingCollector(rank_table_file=args.rank_table_path)
            ])
        
        if args.weight_dir:
            config_path = os.path.join(args.weight_dir, 'config.json')
            collectors.append(ConfigCollector(config_path=config_path))
        
        if args.hardware:
            collectors.extend([
                CPUStressCollector(),
                NPUStressCollector()
            ])
        
        if getattr(args, 'chunk_size', None) and args.weight_dir:
            collectors.append(WeightCollector(weight_dir=args.weight_dir, chunk_size=args.chunk_size))

        return collectors


class CheckerFactory:
    """Checker工厂类"""
    COLLECTOR_CHECKER_MAPPING = {
        EnvCollector: EnvChecker,
        SysCollector: SysChecker,
        HCCLCollector: HCCLChecker,
        AscendCollector: AscendChecker,
        CPUStressCollector: StressChecker,
        NPUStressCollector: StressChecker,
        ConfigCollector: None  # 特殊处理
    }

    @classmethod
    def register(cls, collector_cls):
        def decorator(checker_cls):
            cls.COLLECTOR_CHECKER_MAPPING[collector_cls] = checker_cls
            return checker_cls
        return decorator

    @classmethod
    def create_checker(cls, collector_class, rule_manager, collect_data, args):
        """根据collector类型创建对应的checker"""
        if collector_class == ConfigCollector:
            return cls._create_config_checker(collect_data, rule_manager, args)
        
        checker_class = cls.COLLECTOR_CHECKER_MAPPING.get(collector_class)
        if checker_class:
            return checker_class(rule_manager=rule_manager)
        return None
    
    @staticmethod
    def _create_config_checker(collect_data, rule_manager, args):
        """处理ConfigCollector的特殊情况"""
        _, file_lines, key_mapping, context_hierarchy = collect_data
        error_handler = ConfigErrorHandler(
            args.severity_level, 
            file_lines, 
            key_mapping, 
            context_hierarchy
        )
        
        config_path = collect_data[0].get('config_path', '')
        if args.user_config_path and args.user_config_path in config_path:
            return UserConfigChecker(error_handler=error_handler, rule_manager=rule_manager)
        elif args.mindie_env_path and args.mindie_env_path in config_path:
            return MindIEEnvChecker(error_handler=error_handler, rule_manager=rule_manager)
        elif args.weight_dir and args.weight_dir in config_path:
            return ModelConfigChecker(error_handler=error_handler, rule_manager=rule_manager)
        return None


class CommandStrategy(ABC):
    """抽象基类，定义命令执行策略接口"""
    @abstractmethod
    def execute(self, args) -> int:
        pass


class PrecheckStrategy(CommandStrategy):
    def __init__(self, collector_factory: CollectorFactory, checker_factory: CheckerFactory):  # 直接依赖工厂
        self.collector_factory = collector_factory
        self.checker_factory = checker_factory

    def execute(self, args) -> int:
        self._validate_arguments(args)

        rule_manager = RuleManager(args.custom_config_path)
        reporter = Reporter()
        
        # 使用Collector工厂创建并执行收集器
        collectors = self.collector_factory.get_collectors(args)
        for collector in collectors:
            collect_result = collector.collect()
            if not collect_result.error_handler.empty():
                reporter.report(collect_result.error_handler)
                continue
                
            # 使用Checker工厂创建检查器
            checker = self.checker_factory.create_checker(
                collector.__class__, 
                rule_manager,
                collect_result.data,
                args
            )
            if checker:
                reporter.report(checker.check(collect_result.data))
        
        return 0
    
    def _validate_arguments(self, args):
        """验证参数组合的有效性"""
        if args.threshold and not args.hardware:
            global_logger.warning("Hardware stress threshold specified without hardware testing flag. "
                                "Threshold values will be ignored. To test hardware performance, "
                                "please include the '--hardware' flag.")
        
        if args.checkers == "model" and not args.weight_dir:
            global_logger.warning("Model checker selected but no weight directory provided. "
                                "Model configuration checks will be skipped. "
                                "Specify '--weight-dir' to enable model configuration validation.")
        
        if args.checkers == "hccl" and not args.rank_table_path:
            global_logger.warning("HCCL checker selected but no rank table path provided. "
                                "HCCL configuration checks will be limited. "
                                "Specify '--rank-table-path' for comprehensive HCCL validation.")


class DumpStrategy(CommandStrategy):
    """转储命令策略实现"""
    def execute(self, args) -> int:
        # 实现dump逻辑
        return 0


class CompareStrategy(CommandStrategy):
    """比较命令策略实现"""
    def execute(self, args) -> int:
        # 实现compare逻辑
        return 0


class Coordinator:
    def __init__(
        self,
        collector_factory: CollectorFactory = None,
        checker_factory: CheckerFactory = None,
        command_strategies: Dict[str, CommandStrategy] = None,
    ):
        self.collector_factory = collector_factory or CollectorFactory
        self.checker_factory = checker_factory or CheckerFactory
        self._command_strategies = command_strategies or {
            "precheck": PrecheckStrategy(self.collector_factory, self.checker_factory),  # 传入工厂
            "dump": DumpStrategy(),
            "compare": CompareStrategy(),
        }
    
    def execute(self, parser):
        """Execute the appropriate action based on command"""
        args = parser.parse_args()
        show_legacy_warnings(args)
        
        strategy = self._command_strategies.get(args.command)
        if strategy:
            return strategy.execute(args)
        else:
            # 显示帮助信息
            banner_presenter = BannerPresenter()
            banner_presenter.print_banner()
            parser.print_help()
            return 1
