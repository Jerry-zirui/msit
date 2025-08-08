class TensorCastBackend:
    """
    A torch.compile backend that forecasts the computation time and memory utilization of a PyTorch
    model on a device in a device group.

    The model would be firstly sharded according to 
    """
    def __init__(self, parallel_config: ParallelConfig, quant_config: QuantConfig, device: Device):
        # TODO: consider split 

