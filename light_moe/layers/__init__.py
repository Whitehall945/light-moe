from .moe_layer import LightMoELayer, MoELayerReference

# Distributed layer (requires torch.distributed)
try:
    from .distributed_moe_layer import DistributedMoELayer, DistributedMoELayerPyTorch
    __all__ = ['LightMoELayer', 'MoELayerReference', 'DistributedMoELayer', 'DistributedMoELayerPyTorch']
except ImportError:
    __all__ = ['LightMoELayer', 'MoELayerReference']
