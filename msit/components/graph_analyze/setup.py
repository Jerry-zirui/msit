# -*- coding: utf-8 -*-
# Copyright (c) 2024-2024 Huawei Technologies Co., Ltd.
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

from configparser import ConfigParser
from setuptools import setup, find_packages
from components.utils.file_open_check import ms_open
from components.utils.constants import TENSOR_MAX_SIZE


config = ConfigParser()
config.read('../config/config.ini')

with ms_open('requirements.txt', max_size=TENSOR_MAX_SIZE, encoding='utf-8') as f:
    required = f.read().splitlines()


setup(
    name='msit-graph-analyze',
    version='7.0.0rc1219',
    description='Model graph analysis tool',
    url=config.get('URL', 'msit_url'),
    packages=find_packages(),
    package_data={
        '': ['LICENSE', 'README.md', '*.txt', 'install.bat', 'install.sh', '*.cpp', '*.h']
    },
    license='Apache-2.0',
    keywords='graph analysis tool',
    install_requires=required,
    classifiers=[
        'Development Status :: 3 - Alpha',
        'Intended Audience :: Developers',
        'License :: OSI Approved :: Apache Software License',
        'Programming Language :: Python :: 3',
        'Programming Language :: Python :: 3.7',
        'Programming Language :: Python :: 3.8',
        'Programming Language :: Python :: 3.9',
        'Topic :: Scientific/Engineering',
        'Topic :: Software Development'
    ],
    python_requires='>=3.7',
    entry_points={
        "console_scripts": ["msit=msit_graph.__main__:main"],
    },
)
