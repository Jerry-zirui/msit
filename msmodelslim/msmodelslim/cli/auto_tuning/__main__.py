# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
import os
from pathlib import Path

from ascend_utils.common.security.path import get_valid_read_path
from msmodelslim.app import EvaluationDatasetType, DeviceType
from msmodelslim.app.model import ModelFactory
from msmodelslim.app.quant_service import ModelslimV0QuantizationService
from msmodelslim.app.auto_tuning import AutoTuningApplication, TemplateFiller, TuningStrategyFactory
from msmodelslim.infra.dataset_loader import FileDatasetLoader
from msmodelslim.infra.evaluation_service import PrecisionToolEvaluationService
from msmodelslim.infra.practice_manager import PracticeManager
from msmodelslim.infra.template_manager import TemplateManager


def get_practice_dir():
    cur_dir = os.path.dirname(os.path.abspath(__file__))
    practice_lab_dir = os.path.abspath(os.path.join(cur_dir, '../../practice_lab'))
    practice_lab_dir = get_valid_read_path(practice_lab_dir, is_dir=True)
    return Path(practice_lab_dir)


def get_template_dir():
    cur_dir = os.path.dirname(os.path.abspath(__file__))
    template_dir = os.path.abspath(os.path.join(cur_dir, '../../tuning_lab'))
    template_dir = get_valid_read_path(template_dir, is_dir=True)
    return Path(template_dir)


def get_dataset_dir():
    cur_dir = os.path.dirname(os.path.abspath(__file__))
    calib_lab_dir = os.path.abspath(os.path.join(cur_dir, '../../calib_lab'))
    calib_lab_dir = get_valid_read_path(calib_lab_dir, is_dir=True)
    return Path(calib_lab_dir)


def main(args):
    config_dir = get_practice_dir()
    practice_manager = PracticeManager(official_config_dir=config_dir,
                                       custom_config_dir=args.customer_practice)

    template_dir = get_template_dir()
    template_manager = TemplateManager(template_dir)

    dataset_dir = get_dataset_dir()
    dataset_loader = FileDatasetLoader(dataset_dir)
    quant_service = ModelslimV0QuantizationService(dataset_loader)

    evaluation_service = PrecisionToolEvaluationService()

    task_filler = TemplateFiller(strategy_factory=TuningStrategyFactory.create)

    model_factory = ModelFactory.create

    app = AutoTuningApplication(practice_manager=practice_manager, template_manager=template_manager,
                                evaluation_service=evaluation_service, quantization_service=quant_service,
                                task_filler=task_filler, model_factory=model_factory)
    
    app.tune(
        template_name=args.template_name,
        model_name=args.model_name,
        model_path=args.model_path,
        demand=args.demand,
        save_dir=args.save_dir,
        device=args.device,
        trust_remote_code=args.trust_remote_code)
