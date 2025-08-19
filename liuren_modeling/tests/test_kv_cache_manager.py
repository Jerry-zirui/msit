# test_kv_cache_manager.py
import unittest
from kv_cache_manager import KVCacheManager  # 根据实际文件调整导入
from typing import Dict, List


class TestKVCacheManager(unittest.TestCase):

    def setUp(self) -> None:
        # 统一使用默认 BLOCK_SIZE = 128
        self.num_blocks = 100                 # 适当放大块数，避免空间不足
        self.mgr = KVCacheManager(self.num_blocks)

    # ---------------- 正常分配 ----------------
    def test_allocate_simple(self):
        """单次分配即可成功"""
        res = self.mgr.allocate_slots(1, {0: 100})
        self.assertIsInstance(res, dict)
        self.assertEqual(len(res[0]), 1)      # 需要 1 个 block
        self.assertEqual(self.mgr.stats()["free_blocks"], self.num_blocks - 1)

    def test_allocate_multi_request(self):
        """多 request 同时分配"""
        res1 = self.mgr.allocate_slots(2, {0: 100, 1: 100})
        res2 = self.mgr.allocate_slots(3, {0: 100, 1: 100, 2: 100})
        self.assertEqual(self.mgr.stats()["free_blocks"], self.num_blocks - 5)

    def test_allocate_multi_layer(self):
        """多 layer 同时分配"""
        res = self.mgr.allocate_slots(2, {0: 100, 1: 200})
        self.assertIsInstance(res, dict)
        # layer 0 -> ceil(100/128)=1, layer 1 -> ceil(200/128)=2
        self.assertEqual(len(res[0]), 1)
        self.assertEqual(len(res[1]), 2)
        self.assertEqual(self.mgr.stats()["free_blocks"], self.num_blocks - 3)

    def test_allocate_partial_remaining(self):
        """已有 block 剩余空间足够，无需再申请"""
        # 先分配 100 个 token
        self.mgr.allocate_slots(3, {0: 100})
        # 再追加 20 个
        res = self.mgr.allocate_slots(3, {0: 20})
        self.assertIsInstance(res, dict)
        self.assertEqual(len(res[0]), 0)      # 没有新 block
        self.assertEqual(self.mgr.used_slots_in_request_layer(3, 0), 120)
        self.assertEqual(self.mgr.stats()["free_blocks"], self.num_blocks - 1)

    # ---------------- 内存不足 ----------------
    def test_allocate_out_of_space(self):
        """总块数不足"""
        # 一次性申请所有块
        need_tokens = self.num_blocks * 128
        self.mgr.allocate_slots(4, {0: need_tokens})
        # 再尝试分配，应返回 False
        res = self.mgr.allocate_slots(5, {0: 1})
        self.assertIs(res, False)

    def test_allocate_fail_state_no_change(self):
        self.mgr.allocate_slots(4, {0: 1})
        old_state = self.mgr.stats()
        res = self.mgr.allocate_slots(5, {0: 100000000})
        self.assertIs(res, False)
        new_state = self.mgr.stats()
        self.assertEqual(old_state, new_state)

    # ---------------- 异常输入 ----------------
    def test_allocate_negative(self):
        """负数或 0 应抛 ValueError"""
        with self.assertRaises(ValueError):
            self.mgr.allocate_slots(6, {0: 0})
        with self.assertRaises(ValueError):
            self.mgr.allocate_slots(6, {0: -5})

    # ---------------- 释放 ----------------
    def test_free_layer(self):
        """按 layer 释放"""
        self.mgr.allocate_slots(7, {0: 200, 1: 128})
        self.assertEqual(self.mgr.stats()["free_blocks"], self.num_blocks - 3)
        self.mgr.free(7, layer_id=0)
        # layer 0 占了 2 块，已还
        self.assertEqual(self.mgr.stats()["free_blocks"], self.num_blocks - 1)
        # layer 1 仍存在
        self.assertEqual(self.mgr.used_slots_in_request_layer(7, 1), 128)

    def test_free_whole_request(self):
        """释放整个 request"""
        self.mgr.allocate_slots(8, {0: 200, 1: 128})
        self.mgr.free(8)  # layer_id=None
        self.assertEqual(self.mgr.stats()["free_blocks"], self.num_blocks)

    # ---------------- 调试接口 ----------------
    def test_stats(self):
        """stats 返回值正确"""
        self.assertEqual(self.mgr.stats()["total_blocks"], self.num_blocks)
        self.assertEqual(self.mgr.stats()["free_blocks"], self.num_blocks)
        self.mgr.allocate_slots(9, {0: 256})
        self.assertEqual(self.mgr.stats()["used_blocks"], 2)

    def test_used_slots(self):
        """used_slots_in_request_layer 计数正确"""
        self.mgr.allocate_slots(10, {0: 100, 1: 200})
        self.assertEqual(self.mgr.used_slots_in_request_layer(10, 0), 100)
        self.assertEqual(self.mgr.used_slots_in_request_layer(10, 1), 200)
        self.assertEqual(self.mgr.used_slots_in_request_layer(10), 300)


if __name__ == "__main__":
    unittest.main()