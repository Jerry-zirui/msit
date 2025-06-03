# Copyright Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
from msmodelslim.pytorch.llm_ptq.llm_ptq_tools.flat_quant.models.model_utils import (ModelStructureBridge, 
                                            AttnNormLinearPair, 
                                            AttnLinearLinearPair, 
                                            MLPNormLinearPair, 
                                            MLPLinearLinearPair，
                                            remove_after_substring)
from msmodelslim.pytorch.llm_ptq.llm_ptq_tools.flat_quant.models.model_bridge_registry import (
    ConfigMatcher, 
    CompositeMatcher, 
    ModuleNameMatcher,
    model_bridge_registry
)


class QwenStructureBridge(ModelStructureBridge):
    """Structure bridge for Qwen models."""
    
    @classmethod
    def create_matcher(cls):
        """Creates a matcher for Qwen models."""
        # Matcher based on configuration
        config_matcher = ConfigMatcher({
            "model_type": r"^qwen(?:\d{1,2}(?:\.\d{1,2})?)?$",  # Limit number length, add boundaries
            "architectures": ["Qwen2ForCausalLM", "QwenLMHeadModel", "Qwen2LMHeadModel", "Qwen3ForCausalLM"]
        })
        
        # Matcher based on module names, using safer patterns
        # Limit character classes to reasonable ranges, avoid greedy matching
        module_matcher = ModuleNameMatcher([
            r"^[a-zA-Z0-9_.]{0,100}input_layernorm[a-zA-Z0-9_.]{0,50}$",
            r"^[a-zA-Z0-9_.]{0,100}post_attention_layernorm[a-zA-Z0-9_.]{0,50}$",
            r"^[a-zA-Z0-9_.]{0,100}self_attn\.q_proj[a-zA-Z0-9_.]{0,50}$",
            r"^[a-zA-Z0-9_.]{0,100}self_attn\.k_proj[a-zA-Z0-9_.]{0,50}$",
            r"^[a-zA-Z0-9_.]{0,100}self_attn\.v_proj[a-zA-Z0-9_.]{0,50}$",
            r"^[a-zA-Z0-9_.]{0,100}self_attn\.o_proj[a-zA-Z0-9_.]{0,50}$",
            r"^[a-zA-Z0-9_.]{0,100}mlp\.gate_proj[a-zA-Z0-9_.]{0,50}$",
            r"^[a-zA-Z0-9_.]{0,100}mlp\.up_proj[a-zA-Z0-9_.]{0,50}$",
            r"^[a-zA-Z0-9_.]{0,100}mlp\.down_proj[a-zA-Z0-9_.]{0,50}$"
        ], match_all=True)  # Must match all
        
        # Composite matcher: config match OR module match
        return CompositeMatcher([config_matcher, module_matcher], logic="OR")
    
    def analyze_structure(self):
        """Analyzes the Qwen model structure and registers all relevant structure pairs."""
        attn_norm_linear_names = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"]
        attn_linear_linear_names = ["self_attn.o_proj"]
        mlp_norm_linear_names = ["mlp.gate_proj", "mlp.up_proj"]
        mlp_linear_linear_names = ["mlp.down_proj"]
        for name, _ in self.model.named_modules():
            if "input_layernorm" in name:
                linears = []
                remove_after_substring(name, "input_layernorm")
                for linear_name in attn_norm_linear_names:
                    linears.append(name.replace("input_layernorm", linear_name))
                prefix_name = '.'.join(name.split('.')[:3])
                self.register_structure_pair(AttnNormLinearPair(self.config, name, linears, prefix_name))
            if "self_attn.v_proj" in name:
                linears = []
                remove_after_substring(name, "self_attn.v_proj")
                for linear_name in attn_linear_linear_names:
                    linears.append(name.replace("self_attn.v_proj", linear_name))
                prefix_name = '.'.join(name.split('.')[:3])
                self.register_structure_pair(AttnLinearLinearPair(self.config, name, linears, prefix_name))
            if "post_attention_layernorm" in name:
                linears = []
                remove_after_substring(name, "post_attention_layernorm")
                for linear_name in mlp_norm_linear_names:
                    linears.append(name.replace("post_attention_layernorm", linear_name))
                prefix_name = '.'.join(name.split('.')[:3])
                self.register_structure_pair(MLPNormLinearPair(self.config, name, linears, prefix_name))
            if "mlp.up_proj" in name:
                linears = []
                remove_after_substring(name, "mlp.up_proj")
                for linear_name in mlp_linear_linear_names:
                    linears.append(name.replace("mlp.up_proj", linear_name))
                prefix_name = '.'.join(name.split('.')[:3])
                self.register_structure_pair(MLPLinearLinearPair(self.config, name, linears, prefix_name))
        self._layers_name = "model.layers"


# Auto-register QwenStructureBridge
model_bridge_registry.register(
    QwenStructureBridge, 
    QwenStructureBridge.create_matcher(),
    priority=100
)