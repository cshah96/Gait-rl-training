"""Agents for the exo trainings.

ScheduledMPO = TunedMPO + linear learning-rate decay (joint stage 2, as in Park et al. 2026), see below.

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
from deprl.vendor.tonic import logger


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


class ScheduledMPO(TunedMPO):
    """TunedMPO whose actor and critic learning rates fall linearly from lr_actor / lr_critic at env step
    lr_decay_start to 0 at lr_decay_end (mpo_args). The rate is a function of the global step, so a
    stopped run resumes at the right value. The dual variables keep lr_dual."""

    def set_params(self, lr_decay_start=None, lr_decay_end=None, **kwargs):
        super().set_params(**kwargs)
        if lr_decay_start is None or lr_decay_end is None or lr_decay_end <= lr_decay_start:
            raise ValueError("ScheduledMPO needs mpo_args lr_decay_start < lr_decay_end")
        self.lr0 = dict(actor=kwargs["lr_actor"], critic=kwargs["lr_critic"])
        self.lr_span = float(lr_decay_start), float(lr_decay_end)

    def lr_factor(self, steps):
        a, b = self.lr_span
        return min(1.0, max(0.0, (b - steps) / (b - a)))

    def _update(self, steps):
        f = self.lr_factor(steps)
        for name, opt in (("actor", self.actor_updater.actor_optimizer), ("critic", self.critic_updater.optimizer)):
            for group in opt.param_groups:
                group["lr"] = self.lr0[name] * f
            logger.store(f"{name}/learning_rate", self.lr0[name] * f)
        super()._update(steps)
