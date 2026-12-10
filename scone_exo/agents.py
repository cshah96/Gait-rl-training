"""Agents for the exo-only training (configs/deprl/sconeexo_h2190_hipexo_frozen.yaml).

ExoMPO = deprl's TunedMPO with a gentle start for the exo network:
  * mean command ~ 0   : the last (mean) layer starts with weights x init_gain and bias 0, so the exo
                         starts unpowered instead of at a random +-0.3 x 12 N.m offset
  * exploration std    : starts at init_std (default 0.1 -> ~1.2 N.m) instead of softplus(0) ~ 0.69
                         (~8 N.m); MPO can raise it later if exploring more pays off
Both layers still learn normally (gradients are not zero). Only used when a run starts from scratch:
a resumed run loads its checkpoint over these values.
"""
import math

import torch

from deprl.custom_mpo_torch import TunedMPO


class ExoMPO(TunedMPO):
    def __init__(self, *args, init_std=0.1, init_gain=0.01, **kwargs):
        super().__init__(*args, **kwargs)
        self.init_std = init_std
        self.init_gain = init_gain

    def initialize(self, *args, **kwargs):
        super().initialize(*args, **kwargs)
        head = self.model.actor.head
        with torch.no_grad():
            loc, scale = head.loc_layer[0], head.scale_layer[0]
            loc.weight.mul_(self.init_gain)
            loc.bias.zero_()
            scale.weight.mul_(self.init_gain)
            scale.bias.fill_(math.log(math.expm1(self.init_std)))     # softplus^-1(init_std)
        if hasattr(self.model, "assign_targets"):
            self.model.assign_targets()                                # target actor = same start
