from typing import List, Optional, Dict, Tuple
import logging

logger = logging.getLogger(__name__)

BLOCK_SIZE = 128          # 每块 128 个 token 的 k/v


class _KVCacheBlock:
    """最小粒度 block，内部只记录 id 与剩余可用 slot 数"""
    __slots__ = ("block_id", "free_slots")

    def __init__(self, block_id: int, block_size: int):
        self.block_id = block_id
        self.free_slots = block_size


class KVCacheManager:
    """
    slot 级极简 KV-Cache 管理器：
    - allocate_slots / free 两个接口
    - 支持同 request 多次调用，自动复用尾部 block 的剩余 slot
    """

    def __init__(self, num_blocks: int, block_size: int = BLOCK_SIZE) -> None:
        self.blocks: List[_KVCacheBlock] = [
            _KVCacheBlock(i, block_size) for i in range(num_blocks)
        ]
        self.block_size = block_size
        self.free_block_ids: List[int] = list(range(num_blocks))
        # request_id -> List[block_id]
        self.req_blocks: Dict[int, List[int]] = {}

    # ------------- 公共接口 -------------
    def allocate_slots(self,
                       request_id: int,
                       num_new_tokens: int) -> Optional[List[int]]:
        """
        为 request 申请 num_new_tokens 个 slot。
        返回 **本次真正新拿到的 block_id 列表**（不含之前已占用的块）。
        若空间不足返回 None。
        """
        if num_new_tokens <= 0:
            return []

        # 目前该请求已占用的块
        blocks = self.req_blocks.setdefault(request_id, [])
        new_blocks: List[int] = []

        remaining = num_new_tokens

        # 1. 先把剩余 token 塞到最后一个已用块的剩余 slot
        if blocks:
            last_bid = blocks[-1]
            last_blk = self.blocks[last_bid]
            take = min(remaining, last_blk.free_slots)
            last_blk.free_slots -= take
            remaining -= take

        # 2. 还需要更多 slot，申请新块
        need_new_blocks = (remaining + self.block_size - 1) // self.block_size
        if need_new_blocks > len(self.free_block_ids):
            logger.warning("allocate_slots failed: not enough free blocks")
            return None

        for _ in range(need_new_blocks):
            bid = self.free_block_ids.pop()
            blk = self.blocks[bid]
            take = min(remaining, blk.free_slots)
            blk.free_slots -= take
            remaining -= take
            blocks.append(bid)
            new_blocks.append(bid)

        return new_blocks

    def free(self, request_id: int) -> None:
        """释放该请求占用的所有 block"""
        if request_id not in self.req_blocks:
            return
        for bid in self.req_blocks.pop(request_id):
            blk = self.blocks[bid]
            blk.free_slots = self.block_size
            self.free_block_ids.append(bid)

    # ------------- 调试 -------------
    def stats(self) -> Dict[str, int]:
        return {
            "total_blocks": len(self.blocks),
            "free_blocks": len(self.free_block_ids),
            "used_blocks": len(self.blocks) - len(self.free_block_ids),
        }

    def used_slots_in_request(self, request_id: int) -> int:
        """调试：统计某 request 实际已用 slot 数"""
        if request_id not in self.req_blocks:
            return 0
        return sum(self.block_size - self.blocks[bid].free_slots
                   for bid in self.req_blocks[request_id])