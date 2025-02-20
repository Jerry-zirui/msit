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

from glob import glob
from re import match
from argparse import Action
from itertools import product

from msit.utils.path import MsitPath
from msit.utils.log import _LOG_LEVEL
from msit.utils.exceptions import MsitException
from msit.utils.toolkits import is_dir, is_file
from msit.utils.constants import PathConst, MsgConst, DumpConst


def check_int_border(*args):
    for num in args:
        if not (MsgConst.INT_BORDER[0] <= num <= MsgConst.INT_BORDER[1]):
            raise MsitException(
                MsgConst.INVALID_ARGU,
                f"The integer range is limited to {MsgConst.INT_BORDER}, currently: {num}."
            )


def parse_tilde(element):
    split_ele = element.split("~")
    if len(split_ele) == 2 or len(split_ele) == 3:
        start = int(split_ele[0])
        end = int(split_ele[1])
        check_int_border(start, end)
        if start > end:
            raise MsitException(MsgConst.INVALID_ARGU, \
                                f"The left value must be smaller than the right, currently: {start} v.s. {end}.")
        step = int(split_ele[2]) if len(split_ele) == 3 else 1
        ranges = [i for i in range(start, end + 1, step)]
    else:
        raise MsitException(MsgConst.INVALID_ARGU, "The tilde must split into two or three parts.")
    return ranges


def parse_dym_shape_range(shapes):
    shapes_list = []
    for shape in shapes.split(","):
        if "~" in shape:
            ranges = parse_tilde(shape)
        elif "-" in shape:
            ranges = list(map(int, shape.split("-")))
            if len(ranges) != 2:
                raise MsitException(MsgConst.INVALID_ARGU, MsgConst.DSR_ERROR)
        else:
            ranges = [int(shape)]
        shapes_list.append(ranges)
    return [list(s) for s in list(product(*shapes_list))]


def valid_exec(values: list):
    if not values:
        return values
    first_keyword = values[0]
    if is_dir(first_keyword):
        _ = MsitPath(first_keyword, PathConst.DIR, "r", PathConst.SIZE_50G).check()
    elif first_keyword == PathConst.INTERPRETER_BASH:
        try:
            if not values[1].endswith(PathConst.SUFFIX_SH):
                raise MsitException(MsgConst.INVALID_ARGU, \
                                    "The interpreter must start with bash when the script ends with .sh.")
        except Exception as e:
            raise MsitException(MsgConst.PARSING_FAILED) from e
    elif first_keyword == PathConst.INTERPRETER_PYTHON:
        try:
            if not values[1].endswith(PathConst.SUFFIX_PY):
                raise MsitException(MsgConst.INVALID_ARGU, \
                                    "The interpreter must start with python when the script ends with .py.")
        except Exception as e:
            raise MsitException(MsgConst.PARSING_FAILED) from e
    elif is_file(first_keyword):
        if not first_keyword.endswith(PathConst.SUFFIX_OFFLINE_MODEL + PathConst.SUFFIX_ONLINE_SCRIPT):
            raise MsitException(MsgConst.INVALID_ARGU, \
                                "A single readable or executable file must end with "
                                f"{PathConst.SUFFIX_OFFLINE_MODEL + PathConst.SUFFIX_ONLINE_SCRIPT}.")
        _ = MsitPath(first_keyword, PathConst.FILE, "r", PathConst.SIZE_50G).check()
    else:
        raise MsitException(MsgConst.INVALID_ARGU, f'Please check the "exec" or `--exec (-e)`, curruntly: {values}.')
    return values


class CheckExec(Action):
    def __call__(self, parser, namespace, values, option_string=None):
        values = valid_exec(values)
        setattr(namespace, self.dest, values)


def valid_dump_path(value: str):
    return MsitPath(value, PathConst.DIR, "w").check()


class CheckDumpPath(Action):
    def __call__(self, parser, namespace, values, option_string=None):
        values = valid_dump_path(values)
        setattr(namespace, self.dest, values)


def valid_dump_task(value: str):
    if value not in DumpConst.ALL_DUMP_TASK:
        raise MsitException(
            MsgConst.INVALID_ARGU, \
            f'"task" or `--dump-task (-task)` must be one of {DumpConst.ALL_DUMP_TASK}, curruntly: {value}.'
        )
    return value


class CheckDumpTask(Action):
    def __call__(self, parser, namespace, values, option_string=None):
        values = valid_dump_task(values)
        setattr(namespace, self.dest, values)


def valid_dump_level(values: list):
    for value in values:
        if value not in DumpConst.ALL_DUMP_LEVEL:
            raise MsitException(
                MsgConst.INVALID_ARGU, \
                f'"level" or `--dump-level (-level)` must be one of {DumpConst.ALL_DUMP_LEVEL}, curruntly: {value}.'
            )
    return values


class CheckDumpLevel(Action):
    def __call__(self, parser, namespace, values, option_string=None):
        values = valid_dump_level(values)
        setattr(namespace, self.dest, values)


def valid_dump_mode(value: str):
    if value not in DumpConst.ALL_DUMP_MODE:
        raise MsitException(
            MsgConst.INVALID_ARGU, \
            f'"dump_mode" or `--dump-mode (-mode)` must be one of {DumpConst.ALL_DUMP_MODE}, curruntly: {value}.'
        )
    return value


class CheckDumpMode(Action):
    def __call__(self, parser, namespace, values, option_string=None):
        values = valid_dump_mode(values)
        setattr(namespace, self.dest, values)


def valid_log_level(value: str):
    log_level = [level.lower() for level in _LOG_LEVEL]
    if value not in log_level:
        raise MsitException(
            MsgConst.INVALID_ARGU, \
            f'"log_level" or `--log-level (-logl)` must be one of {log_level}, curruntly: {value}.'
        )
    return value


class CheckLogLevel(Action):
    def __call__(self, parser, namespace, values, option_string=None):
        values = valid_log_level(values)
        setattr(namespace, self.dest, values)


def valid_seed(value):
    if not value:
        return value
    if isinstance(value, int) and value >= 0 and value <= 2**32 - 1:
        return value
    else:
        raise MsitException(
            MsgConst.INVALID_ARGU, f"Seed value must be an integer between 0 and 2^32-1, curruntly: {value}."
        )


class CheckSeed(Action):
    def __call__(self, parser, namespace, values, option_string=None):
        values = valid_seed(values)
        setattr(namespace, self.dest, values)


def valid_rank_or_step(values: list):
    res = []
    for element in values:
        if isinstance(element, str) and not match(MsgConst.TILDE_NUM_PATTERN, element):
            raise MsitException(MsgConst.INVALID_ARGU, \
                                'The rank or step only accepts numbers or a range like "123~456", "123~456~2".')
        if isinstance(element, str) and "~" in element:
            res.extend(parse_tilde(element))
        else:
            check_int_border(int(element))
            res.append(int(element))
    res = list(set(res))
    res.sort()
    return res


class CheckRankorStep(Action):
    def __call__(self, parser, namespace, values, option_string=None):
        values = valid_rank_or_step(values)
        setattr(namespace, self.dest, values)


def valid_dump_extra(values: list):
    for vv in values:
        if vv not in DumpConst.ALL_DUMP_EXTRA:
            raise MsitException(
                MsgConst.INVALID_ARGU, \
                f'"dump_extra" or `--dump-extra (-extra)` must be one of {DumpConst.ALL_DUMP_EXTRA}, curruntly: {vv}.'
            )
    return values


class CheckDumpExtra(Action):
    def __call__(self, parser, namespace, values, option_string=None):
        values = valid_dump_extra(values)
        setattr(namespace, self.dest, values)


def valid_dump_time(value: str):
    if value not in DumpConst.ALL_DUMP_TIME:
        raise MsitException(
            MsgConst.INVALID_ARGU, \
            f'"dump_time" or `--dump-time (-time)` must be one of {DumpConst.ALL_DUMP_TIME}, curruntly: {value}.'
        )
    return value


class CheckDumpTime(Action):
    def __call__(self, parser, namespace, values, option_string=None):
        values = valid_dump_time(values)
        setattr(namespace, self.dest, values)


def valid_dump_last_logits(value):
    if not isinstance(value, bool):
        raise MsitException(
            MsgConst.INVALID_DATA_TYPE, '"dump_last_logits" or `--dump-last-logits (-llogits)` must be a boolean.'
        )
    return value


def valid_dump_weight(value):
    if not isinstance(value, bool):
        raise MsitException(
            MsgConst.INVALID_DATA_TYPE, '"dump_weight" or `--dump-weight (-weight)` must be a boolean.'
        )
    return value


def valid_dump_ge_graph(value: str):
    if value not in DumpConst.ALL_DUMP_GE_GRAPH:
        raise MsitException(
            MsgConst.INVALID_ARGU, \
            '"dump_ge_graph" or `--dump-ge-graph (--geg)` must be one of '
            f"{DumpConst.ALL_DUMP_GE_GRAPH}, curruntly: {value}."
        )
    return value


class CheckDumpGeGraph(Action):
    def __call__(self, parser, namespace, values, option_string=None):
        values = valid_dump_ge_graph(values)
        setattr(namespace, self.dest, values)


def valid_dump_graph_level(value: str):
    if value not in DumpConst.ALL_DUMP_GRAPH_LEVEL:
        raise MsitException(
            MsgConst.INVALID_ARGU, \
            '"dump_graph_level" or `--dump-graph-level (-gegl)` must be one of '
            f"{DumpConst.ALL_DUMP_GRAPH_LEVEL}, curruntly: {value}."
        )
    return value


class CheckDumpGraphLevel(Action):
    def __call__(self, parser, namespace, values, option_string=None):
        values = valid_dump_graph_level(values)
        setattr(namespace, self.dest, values)


def valid_fusion_switch_file(value):
    if value:
        return MsitPath(value, PathConst.FILE, "r", PathConst.SIZE_500M, PathConst.SUFFIX_FSF).check()
    else:
        return ""


class CheckFusionSwitchFile(Action):
    def __call__(self, parser, namespace, values, option_string=None):
        values = valid_fusion_switch_file(values)
        setattr(namespace, self.dest, values)


def valid_device(value: str):
    if not value:
        return value
    if value not in DumpConst.ALL_DEVICE:
        raise MsitException(
            MsgConst.INVALID_ARGU, \
            f'"device" or `--device (-d)` must be one of {DumpConst.ALL_DEVICE}, curruntly: {value}.'
        )
    return value


class CheckDevice(Action):
    def __call__(self, parser, namespace, values, option_string=None):
        values = valid_device(values)
        setattr(namespace, self.dest, values)


def valid_input_path(values: list):
    if len(values) == 1:
        if is_dir(values[0]):
            values = glob(f"{values[0]}/*{PathConst.SUFFIX_NPY}") + glob(f"{values[0]}/*{PathConst.SUFFIX_BIN}")
    elif len(values) > 1:
        for file in values:
            if not file.endswith((PathConst.SUFFIX_BIN, PathConst.SUFFIX_NPY)):
                raise MsitException(MsgConst.INVALID_ARGU, 
                                    f"Input path can only accept .npy or .bin files, currently: {file}.")
            _ = MsitPath(file, PathConst.FILE, "r", PathConst.SIZE_10G).check()
    return values


class CheckInputPath(Action):
    def __call__(self, parser, namespace, values, option_string=None):
        values = valid_input_path(values)
        setattr(namespace, self.dest, values)


def valid_input_shape(values: list):
    if len(values) > 0:
        input_shape = {}
        for name_shape in values:
            if ":" not in name_shape:
                raise MsitException(
                    MsgConst.INVALID_ARGU, \
                    "Input shape must be connected with a colon between the name and the shape, "
                    f"currently: {name_shape}."
                )
            split_name_shape = name_shape.split(":")
            if len(split_name_shape) != 2:
                raise MsitException(MsgConst.INVALID_ARGU, \
                                    'The format for input shape should be like "input0:1,224,224,3".')
            name, shape = split_name_shape
            try:
                input_shape[name] = list(map(int, shape.split(",")))
            except Exception as e:
                raise MsitException(MsgConst.INVALID_ARGU, \
                                    'The correct format for input shape should be "input0:1,224,224,3".') from e
    else:
        input_shape = values
    return input_shape


class CheckInputShape(Action):
    def __call__(self, parser, namespace, values, option_string=None):
        values = valid_input_shape(values)
        setattr(namespace, self.dest, values)


def valid_dym_shape_range(values: list):
    shapes_dict = {}
    for name_shapes in values:
        if ":" not in name_shapes:
            raise MsitException(
                MsgConst.INVALID_ARGU, 
                f"No colon in the dynamic shape range, currently: {name_shapes}. Correct example: input1:1,4,7."
            )
        if len(name_shapes.split(":")) != 2:
            raise MsitException(MsgConst.INVALID_ARGU, MsgConst.DSR_ERROR)
        name, shapes = name_shapes.split(":")
        if match(MsgConst.DSR_PATTERN, shapes):
            shapes_dict[name] = parse_dym_shape_range(shapes)
        else:
            raise MsitException(MsgConst.INVALID_ARGU, MsgConst.DSR_ERROR)
    return shapes_dict


class CheckDymShapeRange(Action):
    def __call__(self, parser, namespace, values, option_string=None):
        values = valid_dym_shape_range(values)
        setattr(namespace, self.dest, values)


def valid_onnx_fusion_switch(value):
    if not isinstance(value, bool):
        raise MsitException(
            MsgConst.INVALID_DATA_TYPE, \
            f'"off_onnx_fusion" or `--off-onnx-fusion (-oof)` must be a boolean, currently: {value}.'
        )
    return value
