# Copyright Huawei Technologies Co., Ltd. 2025. All rights reserved.
from pathlib import Path
from typing import List

from msmodelslim.app.quant_service.dataset_interface import DatasetLoaderInterface
from msmodelslim.utils.exception import InvalidDatasetError, SchemaValidateError
from msmodelslim.utils.security import get_valid_read_path
from msmodelslim.utils.security.model import SafeGenerator


class FileDatasetLoader(DatasetLoaderInterface):
    def __init__(self, dataset_dir: Path):
        self.dir = dataset_dir

    def get_dataset_by_name(self, dataset_id: str) -> List[str]:
        if not isinstance(dataset_id, str):
            raise SchemaValidateError(f'dataset_id must be a str',
                                      action='Please make sure the dataset_id is a string')
        
        # Check if dataset_id is an absolute path or relative path
        dataset_path = Path(dataset_id)
        if dataset_path.is_absolute() or dataset_path.exists():
            # If it's an absolute path or the path exists, use it directly
            dataset_path = dataset_path
        else:
            # If it's not a path, combine with self.dir
            dataset_path = self.dir / dataset_id
        
        # Determine file type and validate path
        if dataset_id.endswith('.json'):
            get_valid_read_path(str(dataset_path), "json")
        else:
            get_valid_read_path(str(dataset_path), "jsonl")
        
        try:
            # Load based on file extension
            if dataset_id.endswith('.json'):
                return SafeGenerator.load_json(dataset_path)
            else:
                return SafeGenerator.load_jsonl(dataset_path)
        except Exception as e:
            raise InvalidDatasetError(f'Failed to load dataset {dataset_id}',
                                      action='Please check the dataset path and format') from e
