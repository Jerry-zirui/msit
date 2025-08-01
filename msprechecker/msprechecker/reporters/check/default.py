# -*- coding: utf-8 -*-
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

from ..base import BaseReporter
from ...checkers import CheckErrorContainer
from ...collectors import CollectErrorContainer


class DefaultReporter(BaseReporter):
    def _print_check_error(self, errors):
        errors = self._filter_by_severity(errors, self.severity_level)
        if not errors:
            self._print_all_checks_passed()
            return

        for error in errors:
            self._print_single_check_error(error)

    def _print_all_checks_passed(self):
        self.logger.error(
            f'{self.COLOR_GREEN}All checks passed for current severity: {self.severity_level} {self.COLOR_RESET}'
        )

    def _print_single_check_error(self, error):
        self.logger.error(f"\033[96m-- {error.path}\033[0m {error.severity}")
        self.logger.error(
            f"    - \033[1;91m{error.actual}\033[0m "
            f"\033[1;97m->\033[0m "
            f"\033[1;92m{error.expected}\033[0m "
            f"\033[38;5;247m<-- {error.reason}\033[0m"
        )

    def _generate_env_script(self, errors):
        script_template = self._get_env_script_template()
        activate_cmds = [self._get_activate_cmd(error) for error in errors]
        deactivate_cmds = [self._get_deactivate_cmd(error) for error in errors]

        return script_template.format(
            deactivate='\n    '.join(deactivate_cmds),
            activate='\n    '.join(activate_cmds)
        )

    def _get_env_script_template(self):
        return '''#!/bin/bash
# --------------------------------------------------
# 环境变量管理脚本 (直接 source 执行)
# 使用方式:
#   source msprechecker_env.sh    # 应用预期配置
#   source msprechecker_env.sh 0  # 还原为原始状态
# --------------------------------------------------

if [ "$1" = "0" ]; then
    {deactivate}
else
    {activate}
fi
'''

    def _get_activate_cmd(self, error):
        if error.expected is None:
            return f"unset {error.path}  # {error.reason}"
        return f'export {error.path}="{error.expected}"  # {error.reason}'

    def _get_deactivate_cmd(self, error):
        if error.actual == 'missing':
            return f"unset {error.path}"
        return f'export {error.path}="{error.actual}"'

    def report(self, errors_dict):
        for check_type, errors in errors_dict.items():
            self.print_title(f"{check_type} check report".upper(), '=')

            if not errors:
                self.logger.error('\033[92mAll checks passed\033[0m')
                continue

            self._handle_errors_by_type(errors, check_type)

    def _handle_errors_by_type(self, errors, check_type):
        if isinstance(errors[0], CheckErrorContainer):
            self._print_check_error(errors)
        elif isinstance(errors[0], CollectErrorContainer):
            self._print_collect_error(errors)
        else:
            raise TypeError(
                f"Expected 'errors' to be List of CheckErrorContainer or CollectErrorContainer. "
                f"Got List of {type(errors[0]).__name__} instead"
            )

        if check_type == 'env':
            self._write_env_script(errors)

    def _write_env_script(self, errors):
        script_content = self._generate_env_script(errors)
        with open('./msprechecker_env.sh', 'w') as f:
            f.write(script_content)
        self.logger.info(
            "\n# To apply the environment changes, use\n#\n"
            "#    $ source ./msprechecker_env.sh\n#\n"
            "# To restore the previous environment changes, use\n#\n"
            "#    $ source ./msprechecker_env.sh 0"
        )
