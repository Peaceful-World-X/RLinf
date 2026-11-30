# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Grana progress-weighted behavior cloning on G1 LeRobot action chunks."""

from itertools import islice
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from torch.utils._pytree import tree_map

from rlinf.data.datasets.recap.cfg_model import AdvantagePreservingDataset
from rlinf.data.datasets.recap.common import BaseDataLoaderImpl
from rlinf.models.embodiment.openpi_cfg.openpi_cfg_action_model import Observation
from rlinf.utils.utils import get_rng_state, seed_everything, set_rng_state
from rlinf.workers.sft.fsdp_cfg_worker import FSDPCfgWorker


class ActionWeightDataset:
    def __init__(self, base, transformed, path, horizon, mode):
        if mode not in ("s2", "uniform"):
            raise ValueError(f"Unsupported Grana weight mode: {mode}")
        self.transformed = transformed
        self.horizon = horizon
        self.uniform = mode == "uniform"
        table = pq.read_table(
            Path(path) / "meta/grana_s2.parquet",
            columns=["episode_index", "frame_index", "weight"],
        )
        ep, frame, weights = (col.to_numpy() for col in table.columns)
        if not len(ep) or not np.isin(weights, [0.0, 0.5, 1.0]).all():
            raise ValueError(f"Invalid action weights in {path}")
        starts = np.flatnonzero(np.r_[True, ep[1:] != ep[:-1]])
        self.by_episode = {}
        for a, b in zip(starts, [*starts[1:], len(ep)], strict=True):
            key = int(ep[a])
            if key in self.by_episode or not np.array_equal(
                frame[a:b], np.arange(b - a)
            ):
                raise ValueError(f"Ambiguous frame indices in {path}/{key}")
            self.by_episode[key] = weights[a:b]
        hf = AdvantagePreservingDataset._get_hf_dataset(base).with_format(
            "numpy", columns=["episode_index", "frame_index"]
        )
        self.episodes = np.asarray(hf["episode_index"], dtype=np.int32)
        self.frames = np.asarray(hf["frame_index"], dtype=np.int32)
        start = np.flatnonzero(np.r_[True, self.episodes[1:] != self.episodes[:-1]])
        for a, b in zip(start, [*start[1:], len(self.frames)], strict=True):
            key = int(self.episodes[a])
            if len(self.by_episode[key]) != b - a or not np.array_equal(
                self.frames[a:b], np.arange(b - a)
            ):
                raise ValueError(
                    f"Grana sidecar and training frames differ in {path}/{key}"
                )

    def __len__(self):
        return len(self.transformed)

    def __getitem__(self, index):
        sample = self.transformed[index]
        start = self.frames[index]
        seq = self.by_episode[int(self.episodes[index])][start : start + self.horizon]
        weights = np.zeros(self.horizon, dtype=np.float32)
        weights[: len(seq)] = 1.0 if self.uniform else seq
        return dict(sample, action_weights=weights)


class GranaDataLoader(BaseDataLoaderImpl):
    def __iter__(self):
        yield from self._data_loader


class GranaSampler(torch.utils.data.DistributedSampler):
    skip_samples = 0

    def __iter__(self):
        return islice(super().__iter__(), self.skip_samples, None)


class FSDPGranaWorker(FSDPCfgWorker):
    loader_type = staticmethod(GranaDataLoader)
    sampler_type = staticmethod(GranaSampler)
    require_rank_sampler = True

    def build_dataloader(self):
        self._loader_generator = torch.Generator().manual_seed(
            self.cfg.data.seed + self._rank
        )
        return super().build_dataloader()

    def set_global_step(self, global_step):
        batches_per_epoch = max(1, len(self.data_loader) // self.gradient_accumulation)
        epoch, offset = divmod(global_step, batches_per_epoch)
        if getattr(self, "_current_epoch", -1) != epoch:
            self.data_loader._data_loader.sampler.skip_samples = (
                offset * self.gradient_accumulation * self.micro_batch_size
            )
        super().set_global_step(global_step)

    def save_checkpoint(self, save_path, step=0):
        super().save_checkpoint(save_path, step)
        torch.save(get_rng_state(), Path(save_path) / f"grana-rng-{self._rank}.pt")
        torch.distributed.barrier()

    def load_checkpoint(self, load_path):
        super().load_checkpoint(load_path)
        set_rng_state(
            torch.load(
                Path(load_path) / f"grana-rng-{self._rank}.pt",
                map_location="cpu",
                weights_only=False,
            )
        )

    @staticmethod
    def _build_model_transforms(data_config):
        return data_config.model_transforms.inputs

    def _attach_labels(self, base, transformed, path, horizon):
        return ActionWeightDataset(
            base, transformed, path, horizon, self.cfg.data.weight_mode
        )

    def init_worker(self):
        seed_everything(self.cfg.actor.seed + self._rank)
        super().init_worker()

    def _next_batch(self):
        try:
            batch = next(self.data_iter)
        except StopIteration:
            self._data_epoch += 1
            self._current_epoch = self._data_epoch
            self._data_iter_offset = 0
            self.data_loader.set_epoch(self._data_epoch)
            self.data_iter = iter(self.data_loader)
            batch = next(self.data_iter)
        self._data_iter_offset += 1
        return batch

    def run_training(self):
        with self.worker_timer():
            if self.cfg.actor.get("enable_offload", False):
                with self.device_lock:
                    self.load_param_and_grad(self.device)
                    self.load_optimizer(self.device)
            self.model.train()
            batches = [self._next_batch() for _ in range(self.gradient_accumulation)]
            total = sum(b["action_weights"].sum() for b in batches).to(self.device)
            torch.distributed.all_reduce(total)
            metrics = {
                "effective_action_weight": total.item(),
                "learning_rate": self.optimizer.param_groups[0]["lr"],
            }
            if total.item() == 0:
                return dict(metrics, loss=0.0, grad_norm=0.0, skipped_update=1.0)
            numerator = torch.zeros_like(total)
            for i, batch in enumerate(batches):
                ctx = self.before_micro_batch(
                    self.model, is_last_micro_batch=i + 1 == len(batches)
                )
                prepared = tree_map(
                    lambda x: (
                        x.to(self.device, non_blocking=True)
                        if torch.is_tensor(x)
                        else x
                    ),
                    batch,
                )
                with self.amp_context:
                    loss_sum, _ = self.model(
                        data={
                            "observation": Observation.from_dict(prepared),
                            "actions": prepared["actions"],
                            "action_weights": prepared["action_weights"],
                        }
                    )
                numerator += loss_sum.detach()
                # FSDP averages gradients across ranks. The objective is a single
                # weighted mean over every rank and microbatch in this update.
                with ctx:
                    self.grad_scaler.scale(
                        loss_sum * (self._world_size / total)
                    ).backward()
            norm, _ = self.optimizer_step()
            self.optimizer.zero_grad(set_to_none=True)
            self.lr_scheduler.step()
            torch.distributed.all_reduce(numerator)
            return dict(
                metrics,
                loss=(numerator / total).item(),
                grad_norm=float(norm),
                skipped_update=0.0,
            )
