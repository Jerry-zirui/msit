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

from msit.lib.msit_c import acl
from msit.utils.constants import MsgConst
from msit.utils.exceptions import MsitException
from msit.utils.log import logger


class ACLConst:
    ACL_SUCCESS = 0

    ACL_MEMCPY_HOST_TO_DEVICE = 1
    ACL_MEMCPY_DEVICE_TO_HOST = 2


class ACLDeviceManager:
    _instance = None

    def __new__(cls, *args, **kwargs):
        if not cls._instance:
            cls._instance = super(ACLDeviceManager, cls).__new__(cls)
        return cls._instance

    def __init__(self):
        self.acl_device_manager_map = {}

    def get_acl_resource_manager(self, device_id):
        if device_id not in self.acl_device_manager_map:
            self.acl_device_manager_map[device_id] = ACLResourceManager(device_id)
        return self.acl_device_manager_map[device_id]


class ACLResourceManager:
    def __init__(self, device_id=0):
        self.ptr_context = None
        self.is_acl_initialized = False
        self.is_set_dump = False
        self.device_id = device_id

    def initialize(self):
        if self.is_acl_initialized:
            return
        ret = acl.init()
        if ret != ACLConst.ACL_SUCCESS:
            raise MsitException(MsgConst.CALL_FAILED, f"Acl init failed! ErrorCode = {ret}.")
        logger.info("Acl init success!")

        ret = acl.rt_set_device(self.device_id)
        if ret != ACLConst.ACL_SUCCESS:
            raise MsitException(MsgConst.CALL_FAILED, f"Acl set device:{self.device_id} failed! ErrorCode = {ret}.")
        logger.info(f"Set device:{self.device_id} success!")

        self.ptr_context, ret = acl.rt_create_context(self.device_id)
        if ret != ACLConst.ACL_SUCCESS:
            raise MsitException(MsgConst.CALL_FAILED, f"Acl create context failed! ErrorCode = {ret}.")
        logger.info("Create new context success!")
        self.is_acl_initialized = True

    def set_dump(self, dump_cfg_path, message_call_back):
        if not self.is_acl_initialized or self.is_set_dump:
            return

        ret = acl.init_dump()
        if ret != ACLConst.ACL_SUCCESS:
            raise MsitException(MsgConst.CALL_FAILED, f"Acl init dump failed! ErrorCode = {ret}.")

        ret = acl.dump_reg_callback(message_call_back, 0)
        if ret != ACLConst.ACL_SUCCESS:
            raise MsitException(MsgConst.CALL_FAILED, f"Acl dump reg callback failed! ErrorCode = {ret}.")

        ret = acl.set_dump(dump_cfg_path)
        if ret != ACLConst.ACL_SUCCESS:
            raise MsitException(MsgConst.CALL_FAILED, f"Acl set dump failed! ErrorCode = {ret}.")
        self.is_set_dump = True

    def finalize_dump(self):
        if self.is_set_dump:
            acl.dump_unreg_callback()
            ret = acl.finalize_dump()
            if ret != ACLConst.ACL_SUCCESS:
                logger.error(f"Finalize dump failed! ErrorCode = {ret}.")
            self.is_set_dump = False

    def destroy_resource(self):
        self.finalize_dump()
        if not self.is_acl_initialized:
            return

        if self.ptr_context is not None:
            ret = acl.rt_destroy_context(self.ptr_context)
            if ret != ACLConst.ACL_SUCCESS:
                logger.error(f"Destroy context failed! ErrorCode = {ret}.")

        ret = acl.rt_reset_device(self.device_id)
        if ret != ACLConst.ACL_SUCCESS:
            logger.error(f"Reset deivce failed! DeviceId = {self.device_id}, ErrorCode = {ret}.")
        else:
            logger.info(f"End to reset device:{self.device_id}.")

        ret = acl.finalize()
        if ret != ACLConst.ACL_SUCCESS:
            logger.error(f"Finalize failed! ErrorCode = {ret}.")
        else:
            logger.info("End to finalize.")
        self.is_acl_initialized = False


acl_device_manager = ACLDeviceManager()
