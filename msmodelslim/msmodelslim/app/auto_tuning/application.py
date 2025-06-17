# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
import os
from pathlib import Path
from typing import Callable, Optional, Type, Dict

from msmodelslim.app.base import EvaluationDatasetType
from msmodelslim.app.model.base import BaseModelAdapter
from msmodelslim.app.quant_service.base import BaseQuantizationService
from msmodelslim.tools import logger as msmodelslim_logger
from .interface import EvaluationServiceInterface, PracticeManagerInterface, TemplateManagerInterface
from .template_filler import TemplateFiller
from ..base.const import DeviceType

MAX_ITERATION = 50


class AutoTuningApplication:
    logger = msmodelslim_logger.get_logger()

    def __init__(self,
                 practice_manager: PracticeManagerInterface,
                 template_manager: TemplateManagerInterface,
                 evaluation_service: EvaluationServiceInterface,
                 quantization_service: BaseQuantizationService,
                 task_filler: TemplateFiller,
                 model_factory: Callable[[str], Type[BaseModelAdapter]]):
        self.practice_manager = practice_manager
        self.template_manager = template_manager
        self.quantization_service = quantization_service
        self.evaluation_service = evaluation_service
        self.task_filler = task_filler
        self.model_factory = model_factory

    def tune(self,
            template_name: str,
            model_name: str,
            model_path: Path,

            demand: Dict[EvaluationDatasetType, float],
            save_dir: Optional[Path] = None,
            device: DeviceType = DeviceType.NPU,
            trust_remote_code: bool = False) -> None:
        """
        Run the auto tuning application.
        Args:
            template_name: str, the name of the strategy template
            model_name: str, the name of the model
            model_path: str, the path of the model
            demand: Dict[str, float], the accuracy demand of the model
            save_dir: Optional[Path], the directory to save the model, if not provided, the model will not be saved
            device: str, the device to run the model, only 'npu' and 'cpu' are supported
            trust_remote_code: bool, whether to trust the remote code
        """
        if not isinstance(template_name, str):
            raise ValueError(f"template_name must be a string, but got {type(template_name)}")
        if not isinstance(model_name, str):
            raise ValueError(f"model_name must be a string, but got {type(model_name)}")
        if not isinstance(model_path, Path):
            raise ValueError(f"model_path must be a Path, but got {type(model_path)}")
        if not isinstance(demand, dict):
            raise ValueError(f"demand must be a dict, but got {type(demand)}")
        for d in demand:
            if not isinstance(d, EvaluationDatasetType):
                raise ValueError(f"demand key must be a EvaluationDatasetType, but got {type(d)}")
            if not isinstance(demand[d], float):
                raise ValueError(f"demand value must be a float, but got {type(demand[d])}")
        if save_dir is not None and not isinstance(save_dir, Path):
            raise ValueError(f"save_dir must be a Path, but got {type(save_dir)}")
        if not isinstance(device, DeviceType):
            raise ValueError(f"device must be a DeviceType")
        if not isinstance(trust_remote_code, bool):
            raise ValueError(f"trust_remote_code must be a bool")
        
        self.logger.info(f'auto tuning with following parameters:')
        self.logger.info(f"template_name: {template_name}")
        self.logger.info(f"model_name: {model_name}")
        self.logger.info(f"model_path: {model_path}")
        self.logger.info(f"demand: {demand}")
        self.logger.info(f"save_dir: {save_dir}")
        self.logger.info(f"device: {device}")
        self.logger.info(f"trust_remote_code: {trust_remote_code}")

        self._tune(template_name, model_name, model_path, demand, save_dir, device, trust_remote_code)

    def _tune(self,
             template_name: str,
             model_name: str,
             model_path: Path,

             demand: Dict[EvaluationDatasetType, float],
             save_dir: Optional[Path] = None,
             device: DeviceType = DeviceType.NPU,
             trust_remote_code: bool = False) -> None:
        self.logger.info(f"===========SET TUNING STRATEGY===========")
        template = self.template_manager.get_template_by_name(template_name)
        self.task_filler.init_strategies(template)
        self.logger.info(f"Init strategies success")

        # evaluate float model
        self.logger.info(f"===========EVALUATE FLOAT MODEL===========")
        model = self.model_factory(model_name)(model_name=model_name, ori_path=model_path, device=device,
                                               trust_remote_code=trust_remote_code)
        float_result = self.evaluation_service.evaluate(model, list(demand.keys()))
        self.logger.info(f"Evaluate float result: {float_result}")

        # create task generator
        task_generator = self.task_filler.generator(model, float_result, demand)

        task = task_generator.send(None)
        for count in range(MAX_ITERATION):
            try:
                self.logger.info(f"===========TRY {count}===========")
                self.logger.debug(f"Task: {task}")
                # initialize model
                model = self.model_factory(model_name)(model_name=model_name, ori_path=model_path, device=device,
                                                       trust_remote_code=trust_remote_code)

                # quantize model
                save_path = save_dir and os.path.join(save_dir, f"{count}_{model.model_name}_{task.metadata.config_id}")
                self.quantization_service.quantize(model, task, save_path=save_path)

                # evaluate model
                result = self.evaluation_service.evaluate(model, list(demand.keys()))
                self.logger.info(f"Evaluate result: {result}")

                # save task
                task.metadata.score = sum(result.values())
                self.practice_manager.save_task(model.model_type, task)
                self.logger.info(f"Save task {task.metadata.config_id} success")

                # release resources
                model.release()

                task = task_generator.send(result)
            except StopIteration:
                self.logger.info(f"===========SUCCESS===========")
                break
        else:
            self.logger.info(f"===========EXCEED MAX TUNING ITERATION: {MAX_ITERATION}===========")
