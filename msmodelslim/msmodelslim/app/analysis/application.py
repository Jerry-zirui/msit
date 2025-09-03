# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
from pathlib import Path
from typing import List, Callable, Type, Optional, Dict, Any

from msmodelslim.utils.exception import SchemaValidateError
from msmodelslim.utils.exception_decorator import exception_catcher
from msmodelslim.utils.logger import logger_setter, get_logger
from msmodelslim.infra.dataset_loader import FileDatasetLoader
from ..base import BaseModel, DeviceType
from ..analysis_service import BaseAnalysisService, LayerSelectorAnalysisService

logger = get_logger('msmodelslim.app.analysis.application')


@logger_setter(logger)
class LayerAnalysisApplication:
    """Application for analyzing model layer sensitivity"""
    
    def __init__(self,
                 analysis_service: BaseAnalysisService,
                 model_factory: Callable[[str], Type[BaseModel]],
                 dataset_dir: Optional[Path] = None):
        self.analysis_service = analysis_service
        self.model_factory = model_factory
        self.dataset_dir = dataset_dir
    
    @exception_catcher(logger=logger)
    def analyze(self,
                model_type: str,
                model_path: Path,
                patterns: List[str],
                device: DeviceType = DeviceType.NPU,
                metrics: str = 'std',
                calib_dataset: str = 'boolq.jsonl',
                topk: int = 15,
                trust_remote_code: bool = False):
        """
        Run layer analysis on a model
        
        Args:
            model_type: Type of the model (e.g., 'Qwen2.5-7B-Instruct')
            model_path: Path to the model
            patterns: List of layer name patterns to analyze (e.g., ['*linear*', 'attention.*'])
            device: Device to run analysis on
            metrics: Analysis metrics ('quantile' 、 'std'、 'kurtosis')
            calib_dataset: Dataset path for calibration
            topk: Number of top layers to output for disable_names
            trust_remote_code: Whether to trust remote code
        """
        # Validate inputs
        if not isinstance(model_type, str):
            raise SchemaValidateError(f"model_type must be a string, but got {type(model_type)}")
        if not isinstance(model_path, Path):
            raise SchemaValidateError(f"model_path must be a Path, but got {type(model_path)}")
        if not isinstance(patterns, list):
            raise SchemaValidateError(f"patterns must be a list, but got {type(patterns)}")
        if not isinstance(device, DeviceType):
            raise SchemaValidateError(f"device must be a DeviceType")
        if not isinstance(metrics, str):
            raise SchemaValidateError(f"metrics must be a string, but got {type(metrics)}")
        # Validate metrics value
        valid_metrics = ['std', 'quantile', 'kurtosis']
        if metrics not in valid_metrics:
            raise SchemaValidateError(f"metrics must be one of {valid_metrics}, but got '{metrics}'",
                                      action=f"Please choose one of {valid_metrics}")
        if not isinstance(calib_dataset, str):
            raise SchemaValidateError(f"calib_dataset must be a string, but got {type(calib_dataset)}")
        # Validate file format - only support .json and .jsonl
        if not (calib_dataset.endswith('.json') or calib_dataset.endswith('.jsonl')):
            raise SchemaValidateError(f'Unsupported file format: {calib_dataset}. Only .json and .jsonl formats are supported',
                                      action='Please provide a file with .json or .jsonl extension')
        if not isinstance(topk, int) or topk <= 0:
            raise SchemaValidateError(f"disable_level must be a integer greater than 0, but got {topk}")
        if not isinstance(trust_remote_code, bool):
            raise SchemaValidateError(f"trust_remote_code must be a bool")
        
        # Log parameters
        self.logger.info(f'Layer analysis with following parameters:')
        self.logger.info(f"model_type: {model_type}")
        self.logger.info(f"model_path: {model_path}")
        self.logger.info(f"patterns: {patterns}")
        self.logger.info(f"device: {device}")
        self.logger.info(f"metrics: {metrics}")
        self.logger.info(f"calib_dataset: {calib_dataset}")
        self.logger.info(f"topk: {topk}")
        self.logger.info(f"trust_remote_code: {trust_remote_code}")
        
        return self._analyze(model_type, model_path, patterns, device, metrics, calib_dataset, topk, trust_remote_code)
    
    def _analyze(self,
                 model_type: str,
                 model_path: Path,
                 patterns: List[str],
                 device: DeviceType,
                 metrics: str,
                 calib_dataset: str,
                 topk: int,
                 trust_remote_code: bool):
        """Internal analysis implementation"""
        
        # Load model
        self.logger.info(f"===========LOAD MODEL===========")
        model = self.model_factory(model_type)(
            model_type=model_type,
            ori_path=model_path,
            device=device,
            trust_remote_code=trust_remote_code
        )
        self.logger.info(f"Load model {model_type} from {model_path} to {device} success.")
        
        # Run analysis
        self.logger.info(f"===========RUN ANALYSIS===========")
        
        # Create analysis config from parameters
        analysis_config = {
            'metrics': metrics,
            'calib_dataset': calib_dataset,
            'method_params': {}
        }
        
        result = self.analysis_service.analyze(
            model=model,
            patterns=patterns,
            analysis_config=analysis_config
        )
        
        # export results using service-specific formatter
        self.analysis_service.export_results(result, topk)
        
        self.logger.info(f"===========ANALYSIS COMPLETE===========")
        return result
    

    @classmethod
    def create_with_dataset_dir(cls, dataset_dir: Path, **kwargs):
        """Create application with specific dataset directory"""
        # Create dataset loader
        dataset_loader = FileDatasetLoader(dataset_dir)
        
        # Create analysis service
        analysis_service = LayerSelectorAnalysisService(dataset_loader)
        
        return cls(analysis_service=analysis_service, dataset_dir=dataset_dir, **kwargs) 