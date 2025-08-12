# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
from pathlib import Path
from typing import Optional

from msmodelslim.app.analysis import LayerAnalysisApplication
from msmodelslim.model import ModelFactory
from msmodelslim.app.base import BaseModel
from msmodelslim.utils.logger import get_logger

logger = get_logger('msmodelslim.cli.analysis')


def get_dataset_dir():
    """Get the default dataset directory"""
    # Use the lab_calib directory as the default dataset location
    from msmodelslim import __file__ as msmodelslim_init
    msmodelslim_dir = Path(msmodelslim_init).parent
    lab_calib_dir = msmodelslim_dir / "lab_calib"
    return Path(lab_calib_dir)


def main(args):
    """Main function for layer analysis CLI"""
    try:
        # Get dataset directory
        dataset_dir = get_dataset_dir()
        logger.debug(f"Using dataset directory: {dataset_dir}")
        
        # Create model factory function
        def model_factory(model_type: str):
            return ModelFactory.create(model_type, BaseModel)
        
        # Create application with dataset directory
        app = LayerAnalysisApplication.create_with_dataset_dir(
            dataset_dir=dataset_dir,
            model_factory=model_factory
        )
        
        # Get metrics, calib_dataset and topk from args
        metrics = getattr(args, 'metrics', 'std')
        calib_dataset = getattr(args, 'calib_dataset', 'boolq.jsonl')
        topk = getattr(args, 'topk', 15)
        
        logger.info(f"Analysis metrics: {metrics}")
        logger.info(f"Calibration dataset: {calib_dataset}")
        logger.info(f"Top K layers to output: {topk}")
        
        # Get model type from args or use default
        model_type = getattr(args, 'model_type', 'default')
        if not model_type:
            model_type = 'default'
            logger.warning("No model_type specified, using 'default'")
        
        # Run analysis
        result = app.analyze(
            model_type=model_type,
            model_path=args.model_path,
            patterns=args.pattern,
            device=args.device,
            metrics=metrics,
            calib_dataset=calib_dataset,
            topk=topk,
            trust_remote_code=args.trust_remote_code
        )
        
        logger.info("Layer analysis completed successfully")
        return result
        
    except Exception as e:
        logger.error(f"Layer analysis failed: {str(e)}")
        raise 