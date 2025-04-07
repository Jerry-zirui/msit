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

from msit.base import BaseComponent, Scheduler
from msit.utils.toolkits import register


class Service:
    """
    A registry class for managing services with a class-level mapping.

    This class provides classmethods to register and retrieve services by name.
    It maintains a registry of services in a class-level dictionary.
    """

    _services_map = {}

    @classmethod
    def register(cls, name):
        """
        Register a service class with the given name.

        Args:
            name (str): The name under which to register the service.

        Returns:
            Type[cls]: The service class that was registered (Automatically register during invocation).

        Example:
            >>> @Service.register('my_service')
            >>> class MyService:
            ...     pass
            # MyService is now registered under 'my_service'
        """
        return register(name, cls._services_map)

    @classmethod
    def get(cls, name):
        """
        Retrieve a service class by its registered name.

        Args:
            name (str): The name of the service to retrieve.

        Returns:
            Optional[Type[cls]]: The service class if found, None if no service is registered under the given name.

        Example:
            >>> # Register a service
            >>> @Service.register('payment_service')
            >>> class PaymentService:
                    pass

            >>> # Later retrieve it
            >>> service_class = Service.get('payment_service')
            >>> assert service_class is PaymentService

            >>> # Non-existent service returns None
            >>> missing = Service.get('nonexistent')
            >>> print(missing)
            None
        """
        return cls._services_map.get(name)


class BaseService(ABC):
    def __init__(self):
        self.comps = []

    @abstractmethod
    def construct(self):
        pass

    def start(self, *args, **kwargs):
        """
        Service startup workflow:
        1. Configure services (init_start).
        2. Build components (construct).
        3. Filter/prioritize components (ignore_actuator), then schedule execution.
        4. Schedule execution and cleanup.
        5. Post-processing (finalize_start).
        """
        self.init_start()
        self.construct()
        for attr in self.__dict__.values():
            if isinstance(attr, BaseComponent):
                self.comps.append(attr)
                self.ignore_actuator(attr)
        self.comps.sort(key=lambda x: x.priority)
        scheduler = Scheduler()
        scheduler.add(self.comps)
        scheduler.remove(self.comps)
        self.comps.clear()
        self.finalize_start()

    def init_start(self):
        """
        Initialize service-specific configurations before component construction.
        """
        pass

    def ignore_actuator(self, attr):
        """
        Remove unused executors from the component list (if applicable).
        """
        pass

    def finalize_start(self):
        pass
