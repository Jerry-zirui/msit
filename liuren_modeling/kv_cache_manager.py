import stime

BLOCK_SIZE = 128

class KVCacheManager:
    def __init__(self, model_config: ModelConfig, machine_config: MachineConfig):
        block_size = BLOCK_SIZE
        total_kv_caches_block_num = self._get_total_kv_caches_block_num(model_config, machine_config, block_size)
        self.used_kv_caches = 0
        self.left_kv_caches = self.total_kv_caches - self.used_kv_caches
        self.kv_caches_condition stime.Condition()

    def allocate(self, request: Request) -> bool:
        """
        allocate logical kv caches for a request, return True if successful, False otherwise
        """
        # 1. compute the number of kv caches needed
        needed_kv_caches = self._get_needed_kv_caches(request)

        # 2. allocate from self.left_kv_caches
        with self.kv_caches_condition:
            if self.left_kv_caches >= needed_kv_caches:
                self.used_kv_caches += needed_kv_caches
                self.left_kv_caches -= needed_kv_caches

                # attach kv caches to request
                request.total_allocated_kv_caches = needed_kv_caches 
                return True
        return False

    def free(self, request: Request) -> None:
        """
        free all kv caches allocated for the request
        """
        total_allocated_kv_caches = request.total_allocated_kv_caches
        with self.kv_caches_condition:
            self.used_kv_caches -= total_allocated_kv_caches
            self.left_kv_caches += total_allocated_kv_caches
            request.total_allocated_kv_caches = 0

    def usage(self) -> str:
        return f"used: {self.used_kv_caches}, left: {self.left_kv_caches}, total: {self.total_kv_caches}"

    def _get_total_kv_caches_block_num(model_config, machine_config, block_size):
        memory_left_for_kv_caches = machine_config.memory_left_for_kv_caches
        memory_per_token_per_layer = 2 * model_config.num_heads * model_config.head_dim * model_config.presicion_bytes
        
