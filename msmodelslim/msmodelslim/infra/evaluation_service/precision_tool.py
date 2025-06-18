# Copyright Huawei Technologies Co., Ltd. 2025. All rights reserved.
from msmodelslim.app import EvaluationDatasetType
from msmodelslim.app.auto_tuning import EvaluationServiceInterface
from msmodelslim.app.model import BaseModelAdapter
from precision_tool.precision_tool import PrecisionTest

DATASETS_MAP = {
    EvaluationDatasetType.BOOLQ: 'boolq',
    EvaluationDatasetType.CEVAL: 'ceval_0_shot',
}


class PrecisionToolEvaluationService(EvaluationServiceInterface):
    def evaluate(self,
                 model: BaseModelAdapter,
                 datasets: list[EvaluationDatasetType]) -> dict[EvaluationDatasetType, float]:
        result = {}
        for dataset in datasets:
            if dataset not in DATASETS_MAP:
                raise ValueError(f"Unsupported dataset: {dataset}")
            precision_test = PrecisionTest(model.model, model.tokenizer, DATASETS_MAP[dataset], 1, "npu")
            result[dataset] = precision_test.test()
        return result
