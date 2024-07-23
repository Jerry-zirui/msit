from enum import Enum, auto, unique
import os
from typing import Union

from .checker import Checker, CheckResult, rule, EnumInstance


@unique
class FileType(Enum):
    DIRECTORY = auto()
    CHARACTER = auto()
    BLOCK = auto()
    FILE = auto()
    FIFO = auto()
    SYMLINK = auto()
    SOCKET = auto()


class FileStatus(object):
    def __init__(self, file_name: str) -> None:
        file_status = os.lstat(file_name)
        self._file_name = file_name
        self._status_mode = file_status.st_mode
        self._file_uid = file_status.st_uid
        self._file_gid = file_status.st_gid
        self._file_size = file_status.st_size
        self._file_extension = os.path.splitext(file_name)[1]

    @property
    def file_name(self) -> int:
        return self._file_name

    @property
    def size(self) -> int:
        return self._file_size

    @property
    def perm_bits(self) -> int:
        return os.st.S_IMODE(self._status_mode)

    @property
    def uid(self) -> int:
        return self._file_uid

    @property
    def gid(self) -> int:
        return self._file_gid

    @property
    def extension(self) -> str:
        return self._file_extension

    @property
    def ftype(self):
        match os.st.S_IFMT(self._status_mode):
            case os.st.S_IFDIR:
                return FileType.DIRECTORY
            case os.st.S_IFCHR:
                return FileType.CHARACTER
            case os.st.S_IFBLK:
                return FileType.BLOCK
            case os.st.S_IFREG:
                return FileType.FILE
            case os.st.S_IFIFO:
                return FileType.FIFO
            case os.st.S_IFLNK:
                return FileType.SYMLINK
            case os.st.S_IFSOCK:
                return FileType.SOCKET
            case _:
                return NotImplemented


class PathChecker(Checker):
    def __init__(self, instance=EnumInstance.NO_INSTANCE, converter=None):
        self.instance: FileStatus = None
        # converter = converter or self.path_converter  # to家旺，后面可以使用这个进行转换
        super().__init__(instance, converter)

    def path_converter(self, path):
        self.f_state = False
        try:
            self.f_status = FileStatus(path)
            self.f_state = True
            return self.f_status, True, ""
        except (PermissionError, FileNotFoundError, OSError) as e:
            return path, False, e.strerror + ': ' + e.filename
        except TypeError as e:
            return path, False, f'TypeError: {path}'
        except Exception as e:
            return path, False, str(e)

    def get_value(self):
        ins = self.get_instance()
        return ins.file_name if isinstance(ins, FileStatus) else ins

    def check(self, value, will_raise=False) -> Union["PathChecker", CheckResult]:
        self.f_state = False

        try:
            self.f_status = FileStatus(value)
        except PermissionError as e:
            if will_raise:
                raise
            return CheckResult(self.f_state, msg=e.strerror + ': ' + e.filename)
        except FileNotFoundError as e:
            if will_raise:
                raise
            return CheckResult(self.f_state, msg=e.strerror + ': ' + e.filename)
        except OSError as e:
            if will_raise:
                raise
            return CheckResult(self.f_state, msg=e.strerror + ': ' + e.filename)
        except TypeError as e:
            if will_raise:
                raise
            return CheckResult(self.f_state, msg=f'TypeError: {value}')
        else:
            self.f_state = True

        return super().check(value, will_raise)

    @rule("not exists")
    def exists(self) -> Union["PathChecker", CheckResult]:
        return self.f_state, f"No such file or directory: {self.instance}"

    @rule("not a file")
    def is_file(self) -> Union["PathChecker", CheckResult]:
        return CheckResult(self.f_state and self.f_status.ftype is FileType.FILE, f"Not a file: {self.instance}")

    @rule("not a directory")
    def is_dir(self) -> Union["PathChecker", CheckResult]:
        return CheckResult(
            self.f_state and self.f_status.ftype is FileType.DIRECTORY, f"Not a directory: {self.instance}"
        )

    @rule("not a softlink")
    def is_softlink(self) -> Union["PathChecker", CheckResult]:
        return (
            CheckResult(self.f_status.ftype is FileType.SYMLINK, f"Not a soft link: {self.instance}")
            if self.f_state
            else CheckResult(self.f_state, f"Not a file: {self.instance}")
        )

    @rule("not a symbolic link")
    def is_symlink(self) -> Union["PathChecker", CheckResult]:
        return (
            CheckResult(self.f_status.ftype is FileType.SYMLINK, f"Not a symbolic link: {self.instance}")
            if self.f_state
            else CheckResult(self.f_state, f"Not a file: {self.instance}")
        )

    @rule("uid not matched")
    def is_uid_matched(self, uid: int) -> Union["PathChecker", CheckResult]:
        return (
            CheckResult(os.getuid() == 0 or self.f_status.uid == uid, f"User ID not matched: {self.instance}")
            if self.f_state
            else CheckResult(self.f_state, f"Not a file: {self.instance}")
        )

    @rule("gid not matched")
    def is_gid_matched(self, gid: int) -> Union["PathChecker", CheckResult]:
        return (
            CheckResult(os.getgid() == 0 or self.f_status.gid == gid, f"Group ID not matched: {self.instance}")
            if self.f_state
            else CheckResult(self.f_state, f"Not a file: {self.instance}")
        )

    @rule("readable to others")
    def is_not_readable_to_others(self):
        return CheckResult(not bool(self.f_status._status_mode & os.st.S_IROTH), "File is readable to others")

    @rule("writable to others")
    def is_not_writable_to_others(self):
        return CheckResult(not bool(self.f_status._status_mode & os.st.S_IWOTH), "File is writable to others")

    @rule("executable to others")
    def is_not_executable_to_others(self):
        return CheckResult(not bool(self.f_status._status_mode & os.st.S_IXOTH), "File is executable to others")

    @rule("permission higher than expected")
    def check_perm(self, perm_bits: int) -> Union["PathChecker", CheckResult]:
        if 0o777 < perm_bits or perm_bits < 0:
            msg = "Permission bits should be in range from 0 to 777"
            raise ValueError(f"{msg}")

        part_mapping = ["others", "groups", "users"]
        perm_mapping = ["executing", "writing", "reading"]

        for count in range(9):
            mask = 1 << count

            if (self.f_status.perm_bits & mask) and not (perm_bits & mask):
                err_msg = (
                    f"{part_mapping[count // 3]} should not have {perm_mapping[count % 3]} permissions: {self.instance}"
                )
                return CheckResult(False, err_msg)

        return CheckResult(True)

    @rule("file size larger than expected")
    def check_size(self, expected_size: int) -> Union["PathChecker", CheckResult]:
        err_msg = f"File size larger than expected: {self.instance}"
        return CheckResult(self.f_status.size < expected_size, err_msg)

    @rule("wrong file suffix")
    def check_extensions(self, extensions) -> Union["PathChecker", CheckResult]:
        err_msg = f"Wrong file suffix: {self.instance}"
        return CheckResult(self.f_status.extension == extensions, err_msg)
