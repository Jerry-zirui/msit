import re
import os
from typing import Union

from .checker import Checker, CheckResult, rule, EnumInstance

ABS_PATH_LINUX = r"[^_A-Za-z0-9/.-]" # linux绝对路径
ABS_PATH_WIN = r"[^_:\\A-Za-z0-9/.-]" # windows绝对路径
NORMAL_STR = r"[^_A-Za-z0-9\"'><=\[\])(,}{: /.~-]" # 常规字符串
NORMAL_STR = r"[\&\%\$\*\^\#\@\\\n\f\r\b\t\v\u007F]"
PATH_WHITE_LIST_REGEX_WIN = re.compile(r"[^_:\\A-Za-z0-9/.-]")
PATH_WHITE_LIST_REGEX = re.compile(r"[^_A-Za-z0-9/.-]")
PATH_WHITE_LIST_REGEX = re.compile(r"[^_A-Za-z0-9/.-]")
STR_WHITE_LIST_REGEX = re.compile(r"[^_A-Za-z0-9\"'><=\[\])(,}{: /.~-]")

NORMAL_LINUX = [
        "rm", "mv", ">" , "mkfs", "dd",
        "chown", "chmod",
        "shutdown", "reboot",
        "curl", "wget",
    ]

MAGIC_NUMBERS = {
    'zip archive': b"PK\x03\x04",
    "ATB data": b"$Version",
    "gzip compressed": b'\x1f\x8b\x08\x00',
}

class StringChecker(Checker):

    def __init__(self, instance=EnumInstance.NO_INSTANCE):
        super().__init__(instance)

    def check(self, value, will_raise=False):
        self._satinize_params(will_raise)
        return super().check(value, will_raise)

    # 判断是否为字符串
    @rule("is not str")
    def is_str(self) -> Union["StringChecker", CheckResult]:
        return isinstance(self.instance, str)

    @rule()
    def is_file_name_too_long(self) -> Union["StringChecker", CheckResult]:
        err_msg = "File name too long"
        ret = len(self.instance) > 4095 or any(map(lambda s: len(s) > 255, self.instance.split(self._get_sep())))
        return CheckResult(not ret, err_msg)
    
    def _satinize_params(self, strict=False):
        if not isinstance(self.instance, (str, bytes)):
            try:
                self.instance = str(self.instance)
            except Exception:
                if strict:
                    raise
                return CheckResult(False, "Failed to convert to a `str`")
            
    def _get_sep(self):
        return os.path.sep.encode() if isinstance(self.instance, bytes) else os.path.sep