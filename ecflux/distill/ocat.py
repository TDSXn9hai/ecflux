"""Paired microbatch sampling and the round-2 rectified-flow objective."""

import hashlib
import json
import random

import torch
from torch.nn import functional as F

from .stochastic import StochasticPlan

STEPS = 800
GLOBAL_BATCH = 64
MICRO_BATCH = 4
WORLD_SIZE = 2
OCAT_LAMBDA = 1.0
OCAT_TAU = 0.01

# Each five-update block spends 8 of 40 micros on synthetic pairs on each rank.
SYNTHETIC_MICROS_PER_RANK = ((1, 2), (1, 2), (2, 1), (2, 1), (2, 2))


class PairedMicrobatchPlan(StochasticPlan):
    def __init__(self, seed, pair_ids):
        super().__init__(seed, len(pair_ids), GLOBAL_BATCH, MICRO_BATCH, WORLD_SIZE)
        self.pair_ids = tuple(pair_ids)
        self.real = []
        pairs = {}
        for index, pair_id in enumerate(self.pair_ids):
            if pair_id is None:
                self.real.append(index)
            else:
                pairs.setdefault(pair_id, []).append(index)
        if any(len(pair) != 2 for pair in pairs.values()):
            raise ValueError("Each pair_id must occur on exactly two rows")
        if self.length % (5 * GLOBAL_BATCH) or len(pairs) * 10 != self.length:
            raise ValueError("The plan requires whole five-update blocks with exactly 20% paired rows")
        self.pairs = list(pairs.values())
        self.pair_ids_sha256 = hashlib.sha256(json.dumps(self.pair_ids).encode()).hexdigest()

    def _epoch_slots(self, epoch):
        rng = random.Random(self.seed + epoch)
        real, pairs = self.real.copy(), self.pairs.copy()
        rng.shuffle(real)
        rng.shuffle(pairs)
        for step in range(self.length // self.global_batch):
            if step % 5 == 0:
                allocation = rng.sample(SYNTHETIC_MICROS_PER_RANK, 5)
            synthetic = {
                slot
                for rank, count in enumerate(allocation[step % 5])
                for slot in rng.sample(range(rank, self.micro_count, self.world_size), count)
            }
            for slot in range(self.micro_count):
                if slot in synthetic:
                    yield (*pairs.pop(), *pairs.pop())
                else:
                    yield tuple(real.pop() for _ in range(self.micro_batch))

    def batch_indices(self, step, global_micro_index):
        self._validate(step, global_micro_index, self.micro_count)
        epoch, offset = divmod(step * self.micro_count + global_micro_index, self.length // self.micro_batch)
        if epoch not in self._permutations:
            self._permutations = {epoch: list(self._epoch_slots(epoch))}
        return list(self._permutations[epoch][offset])

    def state_dict(self):
        state = super().state_dict()
        del state["fingerprint"]
        state.update(layout="paired_microbatches_v1", pair_ids_sha256=self.pair_ids_sha256)
        state["fingerprint"] = hashlib.sha256(json.dumps(state, sort_keys=True).encode()).hexdigest()
        return state


def prepare_paired_fm_batch(batch, device, dtype, generator, synthetic, timestep_cfg):
    from ..flux_utils import pack_latents, prepare_fm_batch, sample_timesteps

    if synthetic:
        latents = batch["latents"]
        pair_count = latents.shape[0] // 2
        packed_shape = pack_latents(latents).shape[1:]
        noise = torch.randn((pair_count, *packed_shape), generator=generator, device="cpu", dtype=torch.float32)
        t = sample_timesteps(pair_count, generator=generator, **timestep_cfg)
        batch = {**batch, "noise": noise.repeat_interleave(2, dim=0), "t": t.repeat_interleave(2)}
    return prepare_fm_batch(batch, device, dtype, generator, timestep_cfg)


def per_image_mse(prediction, target):
    return F.mse_loss(prediction.float(), target.float(), reduction="none").flatten(1).mean(dim=1)


def assignment_penalty(matched, swapped):
    return OCAT_LAMBDA * OCAT_TAU * F.softplus((matched.detach() - swapped) / OCAT_TAU)


def backward_microbatch(student, fb, synthetic, arm, global_micros):
    from ..flux_utils import fm_forward

    x_t = fb["x_t"]
    with torch.autocast(x_t.device.type, dtype=torch.bfloat16, enabled=x_t.is_cuda):
        prediction = fm_forward(student, fb)
    matched = per_image_mse(prediction, fb["target"])
    (matched.mean() / global_micros).backward()
    matched = matched.detach()
    del prediction

    if arm == "OCAT" and synthetic:
        # Swapping the text leaves each image's trajectory, t and RF target in place.
        text = fb["prompt_embeds"].unflatten(0, (-1, 2)).flip((1,)).flatten(0, 1)
        text_ids = fb["txt_ids"].unflatten(0, (-1, 2)).flip((1,)).flatten(0, 1)
        with torch.autocast(x_t.device.type, dtype=torch.bfloat16, enabled=x_t.is_cuda):
            prediction = fm_forward(student, fb, prompt_embeds=text, txt_ids=text_ids)
        swapped = per_image_mse(prediction, fb["target"]).reshape(-1, 2).mean(dim=1)
        paired_matched = matched.reshape(-1, 2).mean(dim=1)
        penalty = assignment_penalty(paired_matched, swapped)
        (penalty.mean() / global_micros).backward()
        swapped, penalty = swapped.detach(), penalty.detach()
        # Sum in image units so all four images carry the same weight as in RF.
        return torch.stack((matched.new_zeros(()), matched.sum(), 2 * swapped.sum(),
                            2 * penalty.sum(), (paired_matched < swapped).sum()))

    zero = matched.new_zeros(())
    total = matched.sum()
    return torch.stack((zero, total, zero, zero, zero) if synthetic else (total, zero, zero, zero, zero))
