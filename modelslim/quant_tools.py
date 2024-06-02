from quant_config import QuantConfig

class Calibrator(object):
    def __init__(self, model,
                 cfg: QuantConfig,
                 calib_data=None,
                 disable_level='L0',
                 all_tensors=None):
        pass