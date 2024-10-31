# Copyright (c) 2023-2023 Huawei Technologies Co., Ltd.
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

class Const:
    DESCRIPTION = """
    msit (MindStudio Inference Tools), <Powered by MindStudio>.
    Providing one-site debugging and optimization toolkits for inference on Ascend devices.
    For any issue, refer FAQ first. Gitee repo: Ascend/msit, wiki.
    """

    SPACE = " "

    help = ["-h", "--help"]
    DUMP = "dump"
    COMPARE = "compare"
    OPCHECK = "opcheck"

    SUBCOMMANDS = {DUMP: "Dump tools for Ascend devices.", 
                   COMPARE: "Accuracy compare tools for msit dump task", 
                   OPCHECK: "Operator check tools for msit dump task"}

    ll = "ll"
    l = "l"

class MsgConst:
    """
    Class for log messages const
    """
    LOG_LEVEL = ["DEBUG", "INFO", "WARNING", "ERROR"]
    class LogLevel:
        class DEBUG:
            value = 0
        class INFO:
            value = 1
        class WARNING:
            value = 2
        class ERROR:
            value = 3
    SPECIAL_CHAR = ["\n", "\r", "\u007F", "\b", "\f", "\t", "\u000B", "%08", "%0a", "%0b", "%0c", "%0d", "%7f", "./", \
                    "../", "//", "\\", "&"]
    INVALID_ARGU = "[ERROR] invalid argument."
    REQUIRED_ARGU_MISSING = "[ERROR] Required argument missing."

