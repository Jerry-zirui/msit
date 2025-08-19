from typing import List, Optional, Dict, Tuple
import stime

logger = stime.get_logger(__name__)

BLOCK_SIZE = 128          # Each block contains 128 tokens of k/v


class _KVCacheBlock:
    """Minimal granularity block, internally only records id and remaining available slots"""
    __slots__ = ("block_id", "free_slots")

    def __init__(self, block_id: int, block_size: int):
        self.block_id = block_id
        self.free_slots = block_size


class KVCacheManager:
    """
    Slot-level KV-Cache manager with (request_id, layer_id) granularity.
    Each (request, layer) owns its own sequence of slots, so different layers
    of the same request will NOT share the same physical block.
    """

    def __init__(self, num_blocks: int, block_size: int = BLOCK_SIZE) -> None:
        self.blocks: List[_KVCacheBlock] = [
            _KVCacheBlock(i, block_size) for i in range(num_blocks)
        ]
        self.block_size = block_size
        self.free_block_ids: List[int] = list(range(num_blocks))

        # request_id -> layer_id -> List[block_id]
        self.req_layer_blocks: Dict[int, Dict[int, List[int]]] = {}

    # ------------- Public Interface -------------
    def allocate_slots(self,
                       request_id: int,
                       layer_id2num_new_tokens: Dict[int, int]):
        """
        Allocate num_new_tokens slots for every (request_id, layer_id).
        Returns:
            1. Dict[layer_id, List[block_id]] if space is available, or False if not.
                (List[block_id] can be empty in case of remaining slots of a allocated block is enough)
            2. False if there is not enough space for all layers.
        """
        if any(v <= 0 for v in layer_id2num_new_tokens.values()):
            raise ValueError("num_new_tokens must be positive")

        # 1. Initialize the two-level index
        layers = self.req_layer_blocks.setdefault(request_id, {})
        blocks_dict = {layer_id: layers.setdefault(layer_id, []) for layer_id in layer_id2num_new_tokens.keys()}
        new_blocks_dict: Dict[int, List[int]] = {layer_id: [] for layer_id in layer_id2num_new_tokens.keys()}

        # 2. mimic allocation to determine if the space is enough
        needed_blocks_num = 0
        for layer_id, blocks in blocks_dict.items():
            remaining_space, _ = self._get_remaining_slots_from_blocks(blocks)
            needed_blocks_num += \
                max(0, layer_id2num_new_tokens[layer_id] - remaining_space + self.block_size - 1) // self.block_size
            if needed_blocks_num > len(self.free_block_ids):
                return False

        # 3. pass space check, real allocation
        for layer_id, blocks in blocks_dict.items():
            num_tokens_need_computed = layer_id2num_new_tokens[layer_id]
            # current layer_id has "blocks" which are already allocated,
            # and need to be allocated num_tokens_need_computed more
            if blocks:
                remaining_space, last_bid = self._get_remaining_slots_from_blocks(blocks)
                take = min(num_tokens_need_computed, remaining_space)
                self.blocks[last_bid].free_slots -= take
                num_tokens_need_computed -= take
            need_new_blocks = (num_tokens_need_computed + self.block_size - 1) // self.block_size
            if need_new_blocks > len(self.free_block_ids):
                raise ValueError("unexpected out of space")
            for _ in range(need_new_blocks):
                bid = self.free_block_ids.pop()
                blk = self.blocks[bid]
                take = min(num_tokens_need_computed, blk.free_slots)
                blk.free_slots -= take
                num_tokens_need_computed -= take
                blocks.append(bid)
                new_blocks_dict[layer_id].append(bid)

        return new_blocks_dict

    def free(self, request_id: int, layer_id: Optional[int] = None) -> None:
        """
        Release all blocks occupied by the specified (request, layer).
        If layer_id is None, release all layers for this request.
        """
        if request_id not in self.req_layer_blocks:
            return
        if layer_id is None:
            # Release the entire request
            for lyr, blocks in self.req_layer_blocks[request_id].items():
                for bid in blocks:
                    blk = self.blocks[bid]
                    blk.free_slots = self.block_size
                    self.free_block_ids.append(bid)
            self.req_layer_blocks.pop(request_id)
        else:
            # Release a single layer
            if layer_id not in self.req_layer_blocks[request_id]:
                return
            for bid in self.req_layer_blocks[request_id].pop(layer_id):
                blk = self.blocks[bid]
                blk.free_slots = self.block_size
                self.free_block_ids.append(bid)

    def get_req_with_least_blocks(self, exception: List[int]) -> int:
        """
        Return the request_id that currently holds the fewest physical blocks.
        If `exception` is provided, those request_id(s) will be ignored.
        If no request remains, return -1.
        """
        min_blocks = float('inf')
        chosen_rid = -1

        for rid, layer_dict in self.req_layer_blocks.items():
            if rid in exception:
                continue
            # 计算该 request 占用的总块数
            total_blocks = sum(len(blocks) for blocks in layer_dict.values())
            if total_blocks < min_blocks:
                min_blocks = total_blocks
                chosen_rid = rid

        return chosen_rid

    # ------------- Debugging -------------
    def stats(self) -> Dict[str, int]:
        return {
            "total_blocks": len(self.blocks),
            "free_blocks": len(self.free_block_ids),
            "used_blocks": len(self.blocks) - len(self.free_block_ids),
        }

    def used_slots_in_request_layer(self,
                                    request_id: int,
                                    layer_id: Optional[int] = None) -> int:
        """
        Debugging: return the number of actually used slots for the given (request, layer)
        If layer_id is None, return number of actually used slots for the given request.
        """
        if request_id not in self.req_layer_blocks:
            return 0

        # Case 1: specific layer
        if layer_id is not None:
            if layer_id not in self.req_layer_blocks[request_id]:
                return 0
            return sum(
                self.block_size - self.blocks[bid].free_slots
                for bid in self.req_layer_blocks[request_id][layer_id]
            )

        # Case 2: all layers under the request
        return sum(
            self.block_size - self.blocks[bid].free_slots
            for layer_blocks in self.req_layer_blocks[request_id].values()
            for bid in layer_blocks
        )

    def _get_remaining_slots_from_blocks(self, blocks: List[int]):
        """
        Assuming the last block has remaing slots, get the remaining slots and block id from that block list.
        """
        if not blocks:
            return 0, None

        last_bid = blocks[-1]
        last_blk = self.blocks[last_bid]
        return last_blk.free_slots, last_bid
