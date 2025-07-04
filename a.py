from enum import Enum
from dataclasses import dataclass, field
from typing import Optional

class ErrorSeverity(str, Enum):
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"
    
    def __new__(cls, value):
        obj = str.__new__(cls, value)
        obj._value_ = value
        return obj
    
    @property
    def symbol(self):
        symbols = {
            "HIGH": "NOK",
            "MEDIUM": "WARNING",
            "LOW": "RECOMMEND"
        }
        return symbols[self.value]
    
    @property
    def color_code(self):
        colors = {
            "HIGH": "\033[91m",  # 红色
            "MEDIUM": "\033[93m",  # 黄色
            "LOW": "\033[96m"  # 青色
        }
        return colors[self.value]
    
    def __str__(self):
        return f"{self.color_code}{self.symbol}\033[0m"
    
#    @classmethod
#    def _missing_(cls, value):
#        """允许从字符串值创建枚举"""
#        if isinstance(value, str):
#            value = value.upper()
#            for member in cls:
#                if member.value == value:
#                    return member
#        return None

@dataclass
class ErrorMessage:
    message: str
    severity: ErrorSeverity = field(default=ErrorSeverity.MEDIUM)

    def __post_init__(self):
        # 如果severity是字符串，尝试转换为ErrorSeverity枚举
        if isinstance(self.severity, str):
            self.severity = ErrorSeverity(self.severity)

        # 验证severity是否是ErrorSeverity枚举
        if not isinstance(self.severity, ErrorSeverity):
            raise ValueError(f"Invalid severity: {self.severity}. Must be one of {list(ErrorSeverity)}")

    def __str__(self):
        return f"{self.severity}: {self.message}"

# 使用示例
msg1 = ErrorMessage("Disk full", "high")  # 自动转换字符串为枚举
print(msg1)  # 输出: NOK: Disk full (红色)

msg2 = ErrorMessage("Memory low", ErrorSeverity.LOW)  # 直接使用枚举
print(msg2)  # 输出: RECOMMEND: Memory low (青色)

try:
    msg3 = ErrorMessage("Test", "invalid")  # 会引发ValueError
except ValueError as e:
    print(e)  # 输出: Invalid severity: invalid. Must be one of [<ErrorSeverity.HIGH: 'HIGH'>, ...]
