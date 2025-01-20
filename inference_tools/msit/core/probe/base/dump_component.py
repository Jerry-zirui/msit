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

from abc import ABC, abstractmethod

from msit.common.constants import MsgConst
from msit.common.exceptions import MsitException
from msit.base.component.manager import ProducerComp, ConsumerComp


class LoadStrategy(ABC):
    @abstractmethod
    def load(self, cfg, *args, **kwargs):
        pass


class DefaultLoadStrategy(LoadStrategy):
    def load(self, cfg, *args, **kwargs):
        raise MsitException(MsgConst.REQUIRED_ARGU_MISSING, "Load strategy is not defined.")


class LoaderComp(ProducerComp):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.load_strategy: LoadStrategy = DefaultLoadStrategy()

    def load_data(self, *args, **kwargs):
        pass


class ActuateStrategy(ABC):
    @abstractmethod
    def actuate(self, cfg, *args, **kwargs):
        pass


class DefaultActuateStrategy(ABC):
    def actuate(self, cfg, *args, **kwargs):
        raise MsitException(MsgConst.REQUIRED_ARGU_MISSING, "Actuate strategy is not defined.")


class ActuatorComp(ProducerComp, ConsumerComp):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.actuate_strategy: ActuateStrategy = DefaultActuateStrategy()

    def load_data(self, *args, **kwargs):
        pass

    def consume(self, packages):
        pass


class DumpStrategy(ABC):
    @abstractmethod
    def register_hook(self, cfg, *args, **kwargs):
        pass

    @abstractmethod
    def capture_data(self, *args, **kwargs):
        pass

    def release_hook(self):
        pass

    @abstractmethod
    def dump(self, cfg, *args, **kwargs):
        pass


class DefaultDumpStrategy(DumpStrategy):
    def dump(self, cfg, *args, **kwargs):
        raise MsitException(MsgConst.REQUIRED_ARGU_MISSING, "Dump strategy is not defined.")
    
    def register_hook(self, cfg, *args, **kwargs):
        pass

    def capture_data(self, *args, **kwargs):
        pass


class DumperComp(ProducerComp, ConsumerComp):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.dump_strategy: DumpStrategy = DefaultDumpStrategy()

    def load_data(self, *args, **kwargs):
        pass

    def consume(self, packages):
        pass


class ConvertStrategy(ABC):       
    @abstractmethod
    def convert(self, cfg, *args, **kwargs):
        pass


class DefaultConvertStrategy(ConvertStrategy):
    def convert(self, cfg, *args, **kwargs):
        raise MsitException(MsgConst.REQUIRED_ARGU_MISSING, "Convert strategy is not defined.")


class ConvertorComp(ProducerComp, ConsumerComp):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.convert_strategy: ConvertStrategy = DefaultConvertStrategy()

    def load_data(self, *args, **kwargs):
        pass

    def consume(self, packages):
        pass


class WriteStrategy(ABC):       
    @abstractmethod
    def write(self, cfg, *args, **kwargs):
        pass


class DefaultWriteStrategy(WriteStrategy):
    def write(self, cfg, *args, **kwargs):
        raise MsitException(MsgConst.REQUIRED_ARGU_MISSING, "Write strategy is not defined.")


class WriterComp(ConsumerComp):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.write_strategy: WriteStrategy = DefaultWriteStrategy()

    def consume(self, packages):
        pass
