"""Replay data positions and separate RF/robust streams from global coordinates."""
import hashlib
import json
import torch

class StochasticPlan:
    def __init__(self, seed, length, global_batch, micro_batch, world_size):
        if any(type(x) is not int for x in (seed, length, global_batch, micro_batch, world_size)):
            raise ValueError("integer plan parameters required")
        if min(length, global_batch, micro_batch, world_size) <= 0:
            raise ValueError("positive dataset/batch/world required")
        if global_batch % micro_batch or global_batch // micro_batch < world_size:
            raise ValueError("batch must contain an integer number of micros and cover all ranks")
        self.seed, self.length = seed, length
        self.global_batch, self.micro_batch, self.world_size = global_batch, micro_batch, world_size
        self.micro_count = global_batch // micro_batch
        self._permutations = {}

    def _validate(self, step, index, limit):
        if type(step) is not int or step < 0 or type(index) is not int or not 0 <= index < limit:
            raise ValueError("invalid global step/rank/micro")

    def _sample_at(self, position):
        epoch, offset = divmod(position, self.length)
        if epoch not in self._permutations:
            generator = torch.Generator().manual_seed((self.seed + epoch) % (2**64))
            self._permutations[epoch] = torch.randperm(self.length, generator=generator)
        value = int(self._permutations[epoch][offset])
        self._permutations = {e: p for e, p in self._permutations.items() if e in (epoch - 1, epoch)}
        return value

    def batch_indices(self, step, global_micro_index):
        self._validate(step, global_micro_index, self.micro_count)
        start = step * self.global_batch + global_micro_index * self.micro_batch
        return [self._sample_at(start + i) for i in range(self.micro_batch)]

    def sample_indices(self, step, rank):
        self._validate(step, rank, self.world_size)
        return [self.batch_indices(step, g)[0] for g in range(rank, self.micro_count, self.world_size)]

    def generators(self, step, global_micro_index):
        self._validate(step, global_micro_index, self.micro_count)
        def generator(stream):
            key = f"{self.seed}:{step}:{global_micro_index}:{stream}".encode()
            return torch.Generator().manual_seed(int.from_bytes(hashlib.sha256(key).digest()[:8], "big"))
        return generator("rf"), generator("robust")

    def state_dict(self):
        result = dict(version=1, seed=self.seed, length=self.length, global_batch=self.global_batch,
                      micro_batch=self.micro_batch, world_size=self.world_size)
        result["fingerprint"] = hashlib.sha256(json.dumps(result, sort_keys=True).encode()).hexdigest()
        return result

    def config_fingerprint(self):
        return self.state_dict()["fingerprint"]

    def accepts_state(self, other):
        if other != self.state_dict():
            raise ValueError("missing or incompatible stochastic plan state")
        return True
