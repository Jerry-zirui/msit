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

import numpy as np

from msit.utils.dependencies import dependent


class CmdConst:
    """
    Class for command line const
    """
    MSIT = "msit"
    DESCRIPTION = """
    msit (MindStudio Inference Tools), [Powered by MindStudio].
    Providing one-site debugging and optimization toolkits for inference on Ascend devices.
    For any issue, refer FAQ first. Gitee repo: Ascend/msit, wiki.
    """
    L2COMMAND = "L2command"
    L3COMMAND = "L3command"

    CMD_LEVEL_2 = 1
    CMD_LEVEL_3 = 2
    PROBE = "probe"
    DUMP = "dump"
    COMPARE = "compare"
    OPCHECK = "opcheck"

    SURGEON = "surgeon"
    LIST = "list"
    EVALUATE = "evaluate"
    OPTIMIZE = "optimize"
    EXTRACT = "extract"
    CONCAT = "concat"

    HELP_PROBE = "A module for diagnosing inference accuracy issues, including data dump, compare, operator check, etc."
    HELP_PROBE_DUMP = "Inference dump tools for Ascend devices."
    HELP_PROBE_COMPARE = "Accuracy compare tools for msit dump task."
    HELP_PROBE_OPCHECK = "Operator check tools for msit dump task"

    HELP_SURGEON = "Graph scan and modification Tool."
    HELP_SURGEON_LIST = "List all knowledge bases that currently support auto-tuning."
    HELP_SURGEON_EVALUATE = "Search for onnx models that can be optimized by a specified knowledge base."
    HELP_SURGEON_OPTIMIZE = "Use the specified knowledge base to optimize the specified onnx."
    HELP_SURGEON_EXTRACT = "Cutting model subgraphs."
    HELP_SURGEON_CONCAT = "Connecting to the model."


class PathConst:
    """
    Class for file or dir path const
    """
    MAX_PATH_LENGTH = 4096
    MAX_LAST_NAME_LENGTH = 255
    MAX_DIR_DEPTH = 32
    VALID_PATH_PATTERN = r"^[a-zA-Z0-9_.:/-]+$"
    FILE = "file"
    DIR = "dir"

    MODE_READ = ["r", "rb"]
    MODE_WRITE = ["w", "wb", "a", "ab", "a+"]
    MODE_EXEC = ["e"]
    MODE = MODE_READ + MODE_WRITE + MODE_EXEC
    BINARY_MODE = "b"
    SIZE_20M = 20_971_520  # 20 * 1024 * 1024
    SIZE_500M = 524_288_000  # 500 * 1024 * 1024
    SIZE_10G = 10_737_418_240  # 10 * 1024 * 1024 * 1024
    SIZE_30G = 32_212_254_720  # 30 * 1024 * 1024 * 1024
    SIZE_50G = 53_687_091_200  # 50 * 1024 * 1024 * 1024

    INTERPRETER_PYTHON = "python"
    INTERPRETER_BASH = "bash"
    INTERPRETER = (INTERPRETER_PYTHON, INTERPRETER_BASH)
    SUFFIX_PY = ".py"
    SUFFIX_SH = ".sh"
    SUFFIX_ONLINE_SCRIPT = (SUFFIX_PY, SUFFIX_SH)
    SUFFIX_PB = ".pb"
    SUFFIX_ONNX = ".onnx"
    SUFFIX_OM = ".om"
    SUFFIX_OFFLINE_MODEL = (SUFFIX_PB, SUFFIX_ONNX, SUFFIX_OM)
    SUFFIX_TXT = ".txt"
    SUFFIX_CONVERT_MODEL = (SUFFIX_OM, SUFFIX_TXT)
    SUFFIX_NPY = ".npy"
    SUFFIX_BIN = ".bin"
    SUFFIX_YAML = ".yaml"
    SUFFIX_JSON = ".json"
    SUFFIX_FSF = (SUFFIX_JSON, ".cfg")
    SUFFIX_CSV = ".csv"

    CPUEXECUTE = "CPUExecutionProvider"

    AUTHORITY_DIR = 0o750
    AUTHORITY_FILE = 0o640

    SUBDIR_MODEL = "model"
    SUBDIR_STEP = "step"
    SUBDIR_RANK = "rank"
    SUBDIR_INPUT = "input"
    SUBDIR_TENSOR = "tensor"
    INDEX = "index"


class MsgConst:
    """
    Class for log messages const
    """
    INVALID_ARGU = "[ERROR] invalid argument."
    INVALID_DATA_TYPE = "[ERROR] invalid data type."
    REQUIRED_ARGU_MISSING = "[ERROR] Required argument missing."
    RISK_ALERT = "[ERROR] Risk alert."
    NO_PERMISSION = "[ERROR] No permission."
    IO_FAILURE = "[ERROR] I/O failure."
    PATH_NOT_FOUND = "[ERROR] Path not found."
    VALUE_NOT_FOUND = "[ERROR] Value not found."
    PARSING_FAILED = "[ERROR] Parsing failed."
    CANN_FAILED = "[ERROR] CANN enabling failed."
    ATTRIBUTE_ERROR = "[ERROR] Attribute not found."
    CALL_FAILED = "[ERROR] Call failed."
    TILDE_NUM_PATTERN = r"^\d+(~\d+)*$"
    DSR_PATTERN = r"^[\d ~-]+$"
    OP_ID_PATTERN = r"^\d+(_\d+)*$"
    DSR_ERROR = 'The format of the dynamic shape range is not ["1~3~2", 1, "1-3"].'
    LOAD_ERROR = "Failed to load the path {} using <{}>."
    SAVE_ERROR = "Failed to save {} to {} using <{}>. Please check permissions or disk space."
    INT_BORDER = [0, 1e6]
    MAX_RECURSION_DEPTH = 5

    ENVVAR_LOCAL_WORLD_SIZE = "LOCAL_WORLD_SIZE"
    ENVVAR_LOCAL_RANK = "LOCAL_RANK"


class CompConst:
    """
    Class for component name const
    """
    ONNX_ACTUATOR_COMP = "OnnxActuatorComp"
    ONNX_DUMPER_COMP = "OnnxDumperComp"
    ONNX_WRITER_COMP = "OnnxWriterComp"

    SAVED_MODEL_ACTUATOR_COMP_NPU = "SavedModelActuatorCompNPU"
    SAVED_MODEL_SET_GE_COMP_NPU = "SavedModelSetGECompNPU"
    SAVED_MODEL_WRITER_COMP_NPU = "SavedModelWriterCompNPU"


def get_tf_type2dtype_map():
    pons = dependent.get_tensorflow()
    if None not in pons:
        tf, _ = pons
        return {
            tf.float16: np.float16, 
            tf.float32: np.float32, 
            tf.float64: np.float64, 
            tf.int8: np.int8, 
            tf.int16: np.int16, 
            tf.int32: np.int32, 
            tf.int64: np.int64,
        }
    else:
        return {}


class DumpConst:
    """
    Class for dump const
    """
    DEVICE = "device"
    CPU = "cpu"
    NPU = "npu"
    ALL_DEVICE = [CPU, NPU]

    REPLACE = 0
    PRE_HOOK = 1
    POST_HOOK = 2
    ALL_ACTION = [REPLACE, PRE_HOOK, POST_HOOK]

    BASE_TYPE2DTYPE_MAP = {
        "tensor(int)": np.int32, 
        "tensor(int8)": np.int8, 
        "tensor(int16)": np.int16, 
        "tensor(int32)": np.int32, 
        "tensor(int64)": np.int64, 
        "tensor(uint8)": np.uint8, 
        "tensor(uint16)": np.uint16, 
        "tensor(uint32)": np.uint32, 
        "tensor(uint64)": np.uint64, 
        "tensor(float)": np.float32, 
        "tensor(float16)": np.float16, 
        "tensor(double)": np.double, 
        "tensor(bool)": np.bool_, 
        "tensor(complex64)": np.complex64, 
        "tensor(complex128)": np.complex_
    }
    TYPE2DTYPE_MAP = {**BASE_TYPE2DTYPE_MAP, **get_tf_type2dtype_map()}

    NEW_ = "new_"
    MAX_PROTOBUF_2G = 2_147_483_648  # 2 * 1024 * 1024 * 1024

    NAME = "name"
    SHAPE = "shape"
    TYPE = "type"
    DTYPE = "dtype"
    MAX = "Max"
    MIN = "Min"
    MEAN = "Mean"
    NORM = "Norm"
    MD5 = "md5"

    INPUT_ARGS = "input_args"
    OUTPUT_ARGS = "output_args"
    INPUT = "input"
    OUTPUT = "output"
    INPUT_ALL = [INPUT, "all"]
    OUTPUT_ALL = [OUTPUT, "all"]
    ALL_DUMP_MODE = [INPUT, OUTPUT, "all"]
    SIZE_1M = 1_048_576 # 1024 * 1024

    TASK = "task"
    STATISTICS = "statistics"
    TENSOR = "tensor"
    OVERFLOW_CHECK = "overflow_check"
    ALL_DUMP_TASK = [STATISTICS, TENSOR, OVERFLOW_CHECK]
    FRAMEWORK = "framework"
    FRAMEWORK_ONNX = "onnx"
    RANK = "rank"
    STEP = "step"
    LEVEL = "level"
    LEVEL_MODULE = "module"
    LEVEL_LAYER = "layer"
    LEVEL_API = "api"
    LEVEL_KERNEL = "kernel"
    ALL_DUMP_LEVEL = [LEVEL_MODULE, LEVEL_LAYER, LEVEL_API, LEVEL_KERNEL]
    LOG_LEVEL = "log_level"
    SEED = "seed"
    EXEC = "exec"
    DUMP_PATH = "dump_path"
    LIST = "list"
    DUMP_MODE = "dump_mode"
    DUMP_EXTRA = "dump_extra"
    ALL_DUMP_EXTRA = ["model", "desc", "tiling", "child_op", "cpu_profiling", "onnx"]
    DUMP_TIME = "dump_time"
    ALL_DUMP_TIME = ["0", "1", "2", "3", 0, 1, 2, 3]
    OP_ID = "op_id"
    DUMP_LAST_LOGITS = "dump_last_logits"
    DUMP_WEIGHT = "dump_weight"
    DUMP_GE_GRAPH = "dump_ge_graph"
    ALL_DUMP_GE_GRAPH = ["1", "2", "3", 1, 2, 3]
    DUMP_GRAPH_LEVEL = "dump_graph_level"
    ALL_DUMP_GRAPH_LEVEL = ["1", "2", "3", "4", 1, 2, 3, 4]
    FUSION_SWITCH_FILE = "fusion_switch_file"
    INPUT_JSON = "input_json"
    INPUT_PATH = "input_path"
    INPUT_SHAPE = "input_shape"
    DYM_SHAPE_RANGE = "dym_shape_range"

    DUMP_DATA_DIR = "dump_data_dir"
    DATA = "data"
    DUMP_JSON = "dump.json"
    STACK_JSON = "stack.json"
    SUPPORT_OPS = "support_ops.yaml"
    ONNX_DTYPE = {1: np.float32, 2: np.float64}

    ENVVAR_DUMP_GE_GRAPH = "DUMP_GE_GRAPH"
    ENVVAR_DUMP_GRAPH_LEVEL = "DUMP_GRAPH_LEVEL"
    ENVVAR_DUMP_GRAPH_PATH = "DUMP_GRAPH_PATH"
    ENVVAR_ASCEND_TOOLKIT_HOME = "ASCEND_TOOLKIT_HOME"
    ENVVAR_ASCEND_WORK_PATH = "ASCEND_WORK_PATH"
    ENVVAR_ATB_HOME_PATH = "ATB_HOME_PATH"

    ENVVAR_MSIT_OUTPUT_DIR = "ATB_OUTPUT_DIR"
    ENVVAR_MSIT_SAVE_TENSOR = "ATB_SAVE_TENSOR"
    ENVVAR_MSIT_SAVE_TENSOR_IN_BEFORE_OUT_AFTER = "ATB_SAVE_TENSOR_IN_BEFORE_OUT_AFTER"
    ENVVAR_MSIT_SAVE_TENSOR_TIME = "ATB_SAVE_TENSOR_TIME"
    ENVVAR_MSIT_SAVE_TENSOR_IDS = "ATB_SAVE_TENSOR_IDS"
    ENVVAR_MSIT_SAVE_TENSOR_RUNNER = "ATB_SAVE_TENSOR_RUNNER"

    ATC_BIN_PATH = "compiler/bin/atc"
    OLD_ATC_BIN_PATH = "atc/bin/atc"

    ATC_MODE_OM2JSON = "1"
    ATC_MODE_GETXT2JSON = "5"

    DEFAULT_ASCEND_TOOLKIT_HOME = "/usr/local/Ascend/ascend-toolkit/latest"
    WITHOUT_CALL_STACK = "The call stack retrieval failed."
