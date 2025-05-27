class FlatQuantConfig:
    def __init__(self):
        # General Arguments
        self.seed = 0
        self.layers = 0
        self.save_path = None
        self.load_path = None
        self.quant_by_quant = False
        self.diag_relu = False
        self.amp_dtype = "bfloat16"
        self.w_autoround = False
        self.mix_quant = False

        # Activation Quantization Arguments
        self.a_bits = 16
        self.a_groupsize = -1
        self.a_asym = False

        # Weight Quantization Arguments
        self.w_bits = 16
        self.w_groupsize = -1
        self.w_asym = False
        self.gptq = False
        self.gptq_mse = False
        self.percdamp = 0.01
        self.act_order = False

        # FlatQuant calibration Arguments
        self.epochs = 15
        self.cali_dataset = 'wikitext2'
        self.nsamples = None
        self.cali_bsz = 1
        self.flat_lr = 1e-5
        self.cali_trans = False
        self.add_diag = False
        self.lwc = False
        self.lac = False
        self.resume = False
        self.save_matrix = False
        self.reload_matrix = False
        self.matrix_path = None
        self.diag_init = "sq_style"
        self.diag_alpha = 0.3
        self.warmup = False
        self.deactive_amp = False
        self.direct_inv = False
        self.separate_vtrans = False

        # KV-Cache Quantization Arguments
        self.q_bits = 16
        self.q_asym = False
        self.q_groupsize = -1
        self.k_bits = 16
        self.k_asym = False
        self.k_groupsize = -1
        self.v_bits = 16
        self.v_asym = False
        self.v_groupsize = -1

        # Experiments Arguments
        self.output_dir = "./outputs"
        self.exp_name = "exp"

        # LM Eval Arguments
        self.lm_eval = False
        self.tasks = ["boolq", "ceval-valid", "gsm8k"]
        self.lm_eval_batch_size = 1
        self.distribute_model = False

        # Derived/Extra attributes (from args_utils.py logic)
        self.quantize = (self.w_bits < 16) or (self.a_bits < 16) or (self.q_bits < 16) or (self.k_bits < 16) or (self.v_bits < 16)
        self.cache_dir = None
        self.model_name = None
        self.exp_dir = None 