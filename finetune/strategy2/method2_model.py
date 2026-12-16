"""Small factory/wrapper preserving original unet_model.* state-dict keys."""
import torch
from torch import nn
from models.resunet_vb2 import ResUnet_VB


class PrecisionModel(nn.Module):
    def __init__(self, mode='baseline', bases=4, hidden=16, psf_size=64,
                 location='bottleneck', pointwise=False):
        super().__init__()
        self.mode = mode
        if mode == 'coordconv':
            from models.resunet_coordconv import ResUnet_VB as Network
            extra = {}
        elif mode in ('baseline', 'adaptive'):
            Network = ResUnet_VB
            extra = dict(psf_adaptive=mode == 'adaptive', psf_bases=bases, psf_hidden=hidden,
                         psf_size=psf_size, adaptive_location=location, adaptive_pointwise=pointwise)
        else:
            raise ValueError('Unknown model mode')
        self.unet_model = Network(channels=1, dim=16, out_dim=1, dim_mults=(1,2,4,8),
                                  resnet_block_groups=8, **extra)

    def forward(self, image, context=None):
        if image.ndim != 4 or image.shape[1] != 1 or any(s % 8 for s in image.shape[-2:]):
            raise ValueError('Expected B x 1 x H x W; H and W must be divisible by 8')
        return self.unet_model(image, psf_context=context) if self.mode == 'adaptive' else self.unet_model(image)


def build_model(config):
    return PrecisionModel(config['mode'], config['bases'], config['psf_hidden'],
                          config['psf_size'], config['placement'], config['pointwise'])


def compatible_weights(model, path):
    weights = torch.load(path, map_location='cpu', weights_only=True)
    # Allow raw ResUnet weights as well as original MyEnsemble state dicts.
    if weights and not any(key.startswith('unet_model.') for key in weights):
        weights = {'unet_model.'+key: value for key, value in weights.items()}
    current = model.state_dict()
    extra = set(weights)-set(current)
    missing = set(current)-set(weights)
    # Do not silently drop adaptive parameters when evaluating a baseline.
    if extra or any(not key.startswith('unet_model.psf_adapter.') for key in missing):
        raise ValueError('Incompatible checkpoint keys; missing=%s unexpected=%s' % (sorted(missing), sorted(extra)))
    model.load_state_dict(weights, strict=not missing)
    return sorted(missing)
