from megatron.training import get_args
from megatron.training import get_timers
from megatron.training import get_signal_handler
from megatron.training import get_tensorboard_writer
from megatron.training import get_wandb_writer
from megatron.training import one_logger_utils
from megatron.core.num_microbatches_calculator import get_num_microbatches, update_num_microbatches
from megatron.core import mpu
from megatron.core.utils import get_model_config
from megatron.core.enums import ModelType
from megatron.training.checkpointing import save_checkpoint
from megatron.training.initialize import initialize_megatron
from megatron.training.initialize import write_args_to_tensorboard
from megatron.training.arguments import core_transformer_config_from_args
from megatron.training.training import (
    train_step, calc_params_l2_norm,
    training_log, evaluate_and_print_results,
    save_checkpoint_and_time, print_datetime,
    num_floating_point_operations, get_one_logger,
    append_to_progress_log, build_train_valid_test_data_iterators
)
import megatron.training.utils
from megatron.training.utils import (
    check_adlr_autoresume_termination,
    print_rank_0
)
from megatron.core.distributed import DistributedDataParallel as DDP
from megatron.core.distributed import finalize_model_grads
from mindspeed_llm.training.initialize import set_jit_fusion_options
from mindspeed_llm.tasks.posttrain.lora.utils import is_enable_lora

NUM_BYTES_IN_MEGABYTE = 1024 * 1024
HCCL_BUFFER_SIZE = 200
DETAIL_DISPLAY = True

def sh(args):
    return args.hidden_size * args.seq_length
def sbh(args):
    return args.hidden_size * args.seq_length * args.micro_batch_size
def sbH(args):
    return args.ffn_hidden_size * args.seq_length * args.micro_batch_size
def sbv(args):
    return args.vocab_size * args.seq_length * args.micro_batch_size

def calculate_quantized_size(weight_shape, blocksize=64, quant_bits=4):
    m, n = weight_shape
    total_weights = m * n
    quant_data_size = (total_weights * quant_bits) // 8
    total_blocks = total_weights // blocksize
    absmax_size = total_blocks * 2  # bfloat16 的字节大小为 2
    # 只考虑quant_data_size和absmax_size，不考虑quant_map_size和quant_state_size
    return (quant_data_size+absmax_size)

import abc
class Module(abc.ABC):
    def __init__(self, args):
        self.args = args
    @abc.abstractmethod
    def static_memory(self):
        """Only calculate the weight memory (B)"""
        pass
    @abc.abstractmethod
    def activate_memory(self):
        pass
    
class ModuleList(Module):
    def __init__(self, modules, args):
        super().__init__(args)
        self.modules = modules
    def static_memory(self):
        return sum([module.static_memory() for module in self.modules])
    def activate_memory(self):
        return sum([module.activate_memory() for module in self.modules])

class Embedding(Module):
    def __init__(self, args):
        super().__init__(args)

    def static_memory(self):
        return 2* self.args.vocab_size* self.args.hidden_size/ self.args.tensor_model_parallel_size
        
    def activate_memory(self):
        activate = 2*sbh(self.args)
        if self.args.sequence_parallel:
            activate /= self.args.tensor_model_parallel_size
        if self.args.context_parallel_size > 1:
            activate /= self.args.context_parallel_size
        return activate

class Head(Module):
    def __init__(self, args):
        super().__init__(args)
        self.common_size = self.args.hidden_size
        self.output_size = self.args.vocab_size// self.args.tensor_model_parallel_size

    def static_memory(self):
        static = 2 * self.output_size * self.common_size
        if self.args.qlora:
            static = calculate_quantized_size(weight_shape=(self.output_size, self.common_size))
        return static

    def activate_memory(self):
        head_out =2*sbv(self.args)
        logits_fp32 =4*sbv(self.args)
        logits_sub =4*sbv(self.args)
        activate = (
            head_out + logits_fp32 + logits_sub
        )/ self.args.tensor_model_parallel_size
        if self.args.context_parallel_size > 1:
            activate /= self.args.context_parallel_size
        if self.args.qlora:
            # 最后的head权重反量化是显存峰值
            dequantized_size = 6 * self.output_size * self.common_size
            activate += dequantized_size
        return activate
    
class Linear(Module):
    def __init__(self, output_size: int, input_size: int, common_size: int,args,lora_linear=False):
        super().__init__(args)
        self.output_size = output_size
        self.common_size = common_size
        self.input_size = input_size
        self.lora_linear = lora_linear

    def static_memory(self):
        static = 2 * self.output_size * self.common_size
        if self.lora_linear:
            static = 2 * (self.output_size + self.common_size) * self.args.lora_r
        elif self.args.qlora:
            static = calculate_quantized_size(weight_shape=(self.output_size, self.common_size))
        return static

    def activate_memory(
        self,
    ):
        activate = 2 * self.input_size * self.output_size
        if self.args.context_parallel_size > 1:
            activate /= self.args.context_parallel_size
        return activate

    
class ColumnParallelLinear(Linear):
    def __init__(
        self, args,output_size: int, input_size: int, common_size: int,lora_linear=False):
        super().__init__(
            output_size=output_size,
            input_size=input_size,
            common_size=common_size,
            lora_linear=lora_linear,
            args=args
        )
        self.tensor_parallel = args.tensor_model_parallel_size
        self.sequence_parallel = args.sequence_parallel
    def static_memory(self):
        self.new_output_size = self.output_size//self.args.tensor_model_parallel_size
        static = 2 * self.new_output_size * self.common_size
        if self.lora_linear:
            static = 2 * (self.new_output_size + self.common_size) * self.args.lora_r
        elif self.args.qlora:
            static = calculate_quantized_size(weight_shape=(self.new_output_size, self.common_size))
        return static
    
    def activate_memory(self):
        return super().activate_memory() / self.tensor_parallel
    
class RowParallelLinear(Linear):
    def __init__(
        self, args,output_size: int, input_size: int, common_size: int,lora_linear=False):
        super().__init__(
            output_size=output_size,
            input_size=input_size,
            common_size=common_size,
            lora_linear=lora_linear,
            args=args
        )
        self.tensor_parallel = args.tensor_model_parallel_size
        self.sequence_parallel = args.sequence_parallel
    def static_memory(self):
        self.new_common_size = self.common_size//self.args.tensor_model_parallel_size
        static = 2 * self.output_size * self.new_common_size
        if self.lora_linear:
            static = 2 * (self.output_size + self.new_common_size) * self.args.lora_r
        elif self.args.qlora:
            static = self.calculate_quantized_size(weight_shape=(self.output_size, self.new_common_size))
        return static
    
    def activate_memory(self):
        if self.sequence_parallel:
            return super().activate_memory() / self.tensor_parallel
        else:
            return super().activate_memory()


class Norm(Module):
    def __init__(self, args,custom_hidden_size=None):
        super().__init__(args)
        self.custom_hidden_size = custom_hidden_size
    def static_memory(self):
        if self.custom_hidden_size is not None:
            return 2 * self.custom_hidden_size
        else:
            return 2 * self.args.hidden_size

    def activate_memory(self):
        seq_len = self.args.seq_length if not self.args.sequence_parallel else self.args.seq_length / self.args.tensor_model_parallel_size
        if self.args.context_parallel_size > 1:
            seq_len /= self.args.context_parallel_size
        res = 2 * self.args.hidden_size * seq_len* self.args.micro_batch_size
        if self.custom_hidden_size is not None:
            res = 2 * self.custom_hidden_size * seq_len* self.args.micro_batch_size
        if self.args.recompute_norm:
            res = 0
        return res


class RotaryEmbedding(Module):
    def __init__(
        self, output_size: int, input_size: int, name=None, args=None):
        super().__init__(args)
        self.output_size = output_size
        self.input_size = input_size
    def static_memory(self):
        return 0
    def activate_memory(self):
        if self.args.context_parallel_size > 1:
            self.input_size /= self.args.context_parallel_size
        res = 2*self.input_size * self.output_size/ self.args.tensor_model_parallel_size
        if self.args.rope_scaling_type == "yarn":
            res = 2* res
        return res
    
class DotProductAttention(Module):
    def __init__(self, args,output_size=None):
        super().__init__(args)
        self.input_size = args.micro_batch_size * args.seq_length
        if output_size is None:
            self.output_size = args.hidden_size
        else:
            self.output_size = output_size
    def static_memory(self):
        return 0
    def activate_memory(self):
        if self.args.context_parallel_size > 1:
            self.input_size /= self.args.context_parallel_size
        res = 2*self.input_size * self.output_size
        if not self.args.multi_head_latent_attention:
            res_sp = res/ self.args.tensor_model_parallel_size
            all_to_all = 0
            if self.args.context_parallel_size > 1 and self.args.context_parallel_algo == 'ulysses_cp_algo' :
                all_to_all = 4* res_sp
            return res_sp + all_to_all
        else:
            if not self.args.mla_fa_without_pad:
                pre_pad = res
                pad_cut = 2*self.input_size*self.args.v_head_dim*self.args.num_attention_heads
                res = res + pre_pad + pad_cut
                
            res_shape = 2*self.input_size*self.args.v_head_dim*self.args.num_attention_heads
            res += res_shape
            res_sp = res / self.tensor_model_parallel_size
            all_to_all = 0
            if self.args.context_parallel_size > 1 and self.args.context_parallel_algo == 'ulysses_cp_algo' :
                all_to_all = 4* self.input_size*self.output_size/self.args.tensor_model_parallel_size
            return res_sp + all_to_all


class Attention(ModuleList):
    def __init__(self, args):
        if args.multi_head_latent_attention:
            w_qkv = Linear(common_size=args.hidden_size,
                           input_size=args.seq_length * args.micro_batch_size,
                           output_size=(args.q_lora_rank + args.kv_lora_rank + args.qk_rope_head_dim),
                           args=args,)
            q_norm = Norm(args,custom_hidden_size=args.q_lora_rank)
            kv_norm = Norm(args,custom_hidden_size=args.kv_lora_rank)

            w_q_b = ColumnParallelLinear(common_size=args.q_lora_rank,
                           input_size=args.seq_length * args.micro_batch_size,
                           output_size=((args.qk_rope_head_dim+args.qk_nope_head_dim)*args.num_attention_heads),
                           args=args,)
            w_kv_b = ColumnParallelLinear(common_size=args.kv_lora_rank,
                           input_size=args.seq_length * args.micro_batch_size,
                           output_size=((args.qk_nope_head_dim+args.v_head_dim)*args.num_attention_heads),
                           args=args,)
            fa = DotProductAttention(args,
                                     output_size=(args.qk_rope_head_dim+args.qk_nope_head_dim)*args.num_attention_heads
                                     )

            w_proj = RowParallelLinear(common_size=args.hidden_size,
                           input_size=args.seq_length * args.micro_batch_size,
                           output_size=(args.num_attention_heads * args.v_head_dim),
                           args=args,)
            attention_modules = [w_qkv, q_norm, kv_norm, w_q_b, w_kv_b,fa,w_proj]
            if args.use_rotary_position_embeddings:
                q_rotary_emb = RotaryEmbedding(
                    input_size=args.seq_length * args.micro_batch_size,
                    output_size=((args.qk_rope_head_dim)*args.num_attention_heads),
                    args=args,)
                k_rotary_emb = RotaryEmbedding(
                    input_size=args.seq_length * args.micro_batch_size,
                    output_size=args.qk_rope_head_dim,
                    args=args,)
                attention_modules = attention_modules + [q_rotary_emb, k_rotary_emb]
        else:
            # FA
            qkv_linear_size = (
            args.hidden_size
            + 2 * args.hidden_size * args.num_query_groups / args.num_attention_heads)
            w_qkv = ColumnParallelLinear(common_size=args.hidden_size,
                           input_size=args.seq_length * args.micro_batch_size,
                           output_size=qkv_linear_size,
                           args=args,)
            w_proj = RowParallelLinear(common_size=args.hidden_size,
                           input_size=args.seq_length * args.micro_batch_size,
                           output_size=args.hidden_size,
                           args=args,)
            attention_modules = [w_qkv,DotProductAttention(args),w_proj]
            if args.use_rotary_position_embeddings:
                q_rotary_emb = RotaryEmbedding(
                    input_size=args.seq_length * args.micro_batch_size,
                    output_size=args.hidden_size,
                    args=args,)
                k_rotary_emb = RotaryEmbedding(
                    input_size=args.seq_length * args.micro_batch_size,
                    output_size=args.hidden_size*args.num_query_groups/args.num_attention_heads,
                    args=args,)
                attention_modules = attention_modules + [q_rotary_emb,k_rotary_emb]
        
        super().__init__(
            attention_modules,
            args,
        )

    def activate_memory(self):
        res = super().activate_memory()
        if self.args.multi_head_latent_attention:
            bs =self.args.micro_batch_size*self.args.seq_length
            if self.args.context_parallel_size > 1 :
                bs /= self.args.context_parallel_size
            if self.args.mla_zero_memory:
                if self.args.sequence_parallel:
                    bs/=self.args.tensor_parallel_size
                res = 2*bs*(self.args.num_attention_heads * self.args.v_head_dim)
            else:
                # k_pe_repeat
                res += 2*bs*(self.args.qk_rope_head_dim)*self.args.num_attention_heads/self.args.tensor_model_parallel_size
                q_head_dim = (self.args.qk_rope_head_dim+self.args.qk_nope_head_dim)
                res += 4*bs*q_head_dim*self.args.num_attention_heads/self.args.tensor_model_parallel_size
        return res

   
class Swiglu(Module):
    def __init__(self, args,custom_hidden_size=None):
        self.ffn_hidden_size = args.ffn_hidden_size if custom_hidden_size is None else custom_hidden_size
        self.bs = args.seq_length * args.micro_batch_size / args.tensor_model_parallel_size
        super().__init__(args)

    def static_memory(self):
        return 0

    def activate_memory(self):
        if self.args.context_parallel_size > 1:
            self.bs /= self.args.context_parallel_size
        res = 2 *  self.ffn_hidden_size * self.bs
        if self.args.recompute_activation_fuction:
            res = 0
        return res

class MLP(ModuleList):
    def __init__(self, args,custom_hidden_size=None):
        ffn_hidden_size = args.ffn_hidden_size if custom_hidden_size is None else custom_hidden_size
        mlp_modules = [
                ColumnParallelLinear(
                    common_size=args.hidden_size,
                    input_size=args.seq_length * args.micro_batch_size,
                    output_size=ffn_hidden_size * 2,
                    args=args,
                ),
                Swiglu(args),
                RowParallelLinear(
                    common_size=ffn_hidden_size,
                    input_size=args.seq_length * args.micro_batch_size,
                    output_size=args.hidden_size,
                    args=args,
                ),
            ]
        super().__init__(
            mlp_modules,
            args
        )
        
class GroupMLP(ModuleList):
    def __init__(self, args):
        mlp_modules = [
                ColumnParallelLinear(
                    common_size=args.hidden_size,
                    input_size=args.seq_length * args.micro_batch_size,
                    output_size=args.moe_intermediate_size*2,
                    args=args,
                ),
                Swiglu(args,custom_hidden_size=args.moe_intermediate_size),
                RowParallelLinear(
                    common_size=args.moe_intermediate_size,
                    input_size=args.seq_length * args.micro_batch_size,
                    output_size=args.hidden_size,
                    args=args,
                ),
            ]
        super().__init__(
            mlp_modules,
            args
        )
    def static_memory(self):
        # moe_tp_extend_ep 不影响静态内存       
        res = super().static_memory()*self.args.num_experts/self.args.expert_model_parallel_size
        return res

    def activate_memory(self):
        # 考虑负载均衡场景
        res = super().activate_memory()*self.args.moe_router_topk
        return res
        
class MoELayer(ModuleList):
    def __init__(self, args):
        gate = Linear(
            common_size=args.hidden_size,
            input_size=args.seq_length * args.micro_batch_size,
            output_size=args.n_shared_experts,
            args=args,
            )
        if args.n_shared_experts:
            shared_experts = MLP(args,custom_hidden_size=args.moe_intermediate_size)
            mlp_modules = [shared_experts]
        else:
            mlp_modules = [shared_experts]
        mlp_modules.append(gate)
        groupmlp = GroupMLP(args)
        mlp_modules.append(groupmlp)
       
        super().__init__(
            mlp_modules,
            args
        )
    def activate_memory(self):
        res = super().activate_memory()
        # 第一次重排前做alltoall_sp2tp
        A_input = 2*sbh(self.args)/self.args.tensor_model_parallel_size if self.args.sequence_parallel else 2*sbh(self.args)
        if self.args.context_parallel_size > 1:
            A_input = A_input/self.args.context_parallel_size
        A_sp2tp = A_input if self.args.sequence_parallel else 0
        A_permute1 = A_input*self.args.moe_router_topk
        #all to all
        A_alltoall = A_permute1
        A_permute2 = A_alltoall
        A_unpermute1 = A_permute2
        # all to all 共享这一部分权重
        A_unpermute2 =A_input
        A_tp2sp = A_unpermute2 if self.args.sequence_parallel else 0
        A_add = A_input
        memory_reuse = True
        if memory_reuse:
            A_permute2 = 0
            A_unpermute1 = 0
            A_unpermute2 = 0
        res = res + (A_sp2tp + A_permute1 + A_alltoall + A_permute2 + 
                     A_unpermute1 + A_unpermute2 + A_tp2sp + A_add)
        return res

class TransformerLayer(ModuleList):
    def __init__(self, args, item):
        if item == "embedding":
            module_list = [Embedding(args)]
        elif item == "head":
            module_list = [
                Norm(args),
                Head(args)
            ]
        elif item == "dense":
            module_list = [
                Norm(args),
                Attention(args),
                Norm(args),
                MLP(args)
            ]
        elif item == "moe":
            module_list = [
                Norm(args),
                Attention(args),
                Norm(args),
                MoELayer(args)
            ]
        else:
            raise NotImplementedError
        super().__init__(
            module_list,
            args,
        )