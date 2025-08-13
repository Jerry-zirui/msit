# Copyright Huawei Technologies Co., Ltd. 2025. All rights reserved.
import functools
import os
from pathlib import Path

from ascend_utils.common.security import yaml_safe_load
from ascend_utils.common.security.path import get_valid_read_path
from msmodelslim.app.base import BaseModel
from msmodelslim.model import ModelFactory
from msmodelslim.app.quant_service import load_plugins
from msmodelslim.app.naive_quantization import NaiveQuantizationApplication
from msmodelslim.infra.dataset_loader import FileDatasetLoader
from msmodelslim.infra.practice_manager import PracticeManager


def get_practice_dir():
    cur_dir = os.path.dirname(os.path.abspath(__file__))
    practice_lab_dir = os.path.abspath(os.path.join(cur_dir, '../../practice_lab'))
    practice_lab_dir = get_valid_read_path(practice_lab_dir, is_dir=True)
    return Path(practice_lab_dir)


def get_dataset_dir():
    cur_dir = os.path.dirname(os.path.abspath(__file__))
    calib_lab_dir = os.path.abspath(os.path.join(cur_dir, '../../calib_lab'))
    calib_lab_dir = get_valid_read_path(calib_lab_dir, is_dir=True)
    return Path(calib_lab_dir)


def main(args):
    load_plugins()
    config_dir = get_practice_dir()
    practice_manager = PracticeManager(official_config_dir=config_dir)
    dataset_dir = get_dataset_dir()
    dataset_loader = FileDatasetLoader(dataset_dir)
    model_factory = functools.partial(ModelFactory.create, interface=BaseModel)

    app = NaiveQuantizationApplication(
        dataset_loader=dataset_loader,
        practice_manager=practice_manager,
        model_factory=model_factory)
    app.quant(
        model_type=args.model_type,
        model_path=args.model_path,
        save_path=args.save_path,
        device=args.device,
        quant_type=args.quant_type,
        config_path=args.config_path,
    )


def multimodal_quant_main(args):
    """多模态量化主函数"""
    from msmodelslim.app.naive_quantization.multimodal_sd_application import MultimodalQuantizationApplication
    
    # 加载校准配置
    calib_config = {}
    if args.config_path:
        import yaml
        with open(args.config_path, 'r', encoding='utf-8') as f:
            calib_config = yaml_safe_load(f)
    
    # 创建多模态量化应用
    app = MultimodalQuantizationApplication(
        dataset_loader=None,  # 将在量化时动态设置
        practice_manager=PracticeManager(official_config_dir=get_practice_dir()),
        model_factory=functools.partial(ModelFactory.create, interface=BaseModel)
    )
    
    # 执行量化
    app.quant(
        model_type=args.model_type,
        pipeline_path=args.model_path,
        save_path=args.save_path,
        device=args.device,
        quant_type=args.quant_type,
        config_path=args.config_path,
        trust_remote_code=args.trust_remote_code,
        calib_config=calib_config
    )