# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""NCCL collective weight synchronizer for non-colocated deployments.

Handles weight transfer between policy and generation workers running on
separate GPU clusters using NCCL collective communication. The policy
broadcasts its weights, and generation workers receive them via the
established NCCL process group.

Lifecycle per sync:
  1. trainer.offload_before_refit()     -- optional trainer memory release
  2. trainer.send_weights()             -- send via NCCL     } concurrently,
     generator.receive_weights()        -- receive via NCCL  } through clients
  3. Verify transfer success

The synchronizer reaches both components through their role-API clients, so the
generator may be in-process or remote. The functions below implement the
blocking send/receive/join operations for backend classes that predate them, on
top of their Ray-future methods.

Policy and generation run on separate GPUs. Trainer offload is disabled by
default, but large quantized exports can opt in when their temporary tensors
need more trainer GPU headroom.
"""

import inspect
from collections.abc import Sequence
from concurrent.futures import Future
from concurrent.futures import wait as wait_futures
from contextlib import nullcontext
from typing import Any, Optional

import ray

from nemo_rl.components.local import generator_client, local_backend, trainer_client
from nemo_rl.utils.timer import Timer
from nemo_rl.weight_sync.interfaces import WeightSynchronizer
from nemo_rl.weight_sync.membership import (
    RefitMembership,
    desired_membership,
    should_rebuild,
)


def _settle_before_propagating(futures, budget_s, what: str) -> None:
    """Let every rank finish unwinding before a refit failure reaches the caller.

    ``ray.get`` raises on the FIRST future that fails and leaves the rest running. That is
    fine when the caller is going to stop, and wrong when it is going to rebuild: a
    communicator rebuild is itself a collective, so dispatching ``init_collective`` while
    some ranks are still inside the old refit means they join late or not at all, and the
    rendezvous times out instead of coming up.

    Job 6512153 measured exactly that on the reshard kill variant. Rank 0 gave up on its
    own deadline, the controller went straight into the recovery, and the rebuild began --
    line 963 of the log -- two lines BEFORE rank 1's watchdog fired at all. The surviving
    generation worker then spent 300s twice failing to reach a store that never came up,
    and the run died at 690s having done everything else right.

    Bounded, and swallowing whatever the stragglers raise: they are unwinding from the same
    failure the caller is already holding, and replacing it with a straggler's version
    would lose the diagnosis. If the budget runs out, propagate anyway -- a caller stuck
    here would be a worse wedge than the one being recovered from.
    """
    if not futures:
        return
    try:
        if all(isinstance(future, Future) for future in futures):
            # A role-API client's call, possibly to another process.
            _, pending = wait_futures(list(futures), timeout=budget_s)
        else:
            ready, pending = ray.wait(
                list(futures), num_returns=len(futures), timeout=budget_s
            )
        if pending:
            print(
                f"  refit: {len(pending)} of {len(futures)} {what} rank(s) had not "
                f"unwound after {budget_s}s; rebuilding anyway",
                flush=True,
            )
    except Exception:  # noqa: BLE001 - the caller's failure is the one that matters
        pass


def _settle_budget(refit_timeout_s: Optional[float]) -> float:
    """How long to let stragglers unwind: their own deadline, plus a little."""
    return (refit_timeout_s or 60.0) + 30.0


def send_collective_weights(
    policy: Any,
    *,
    kv_scales: Optional[dict[str, float]] = None,
    refit_timeout_s: Optional[float] = None,
    buffer_size_bytes: Optional[int] = None,
    num_buffers: Optional[int] = None,
    use_legacy_packing: bool = False,
) -> bool:
    """TrainerAPI.send_weights for a policy with broadcast_weights_for_collective."""
    futures = policy.broadcast_weights_for_collective(
        kv_scales=kv_scales,
        refit_timeout_s=refit_timeout_s,
        buffer_size_bytes=buffer_size_bytes,
        num_buffers=num_buffers,
        use_legacy_packing=use_legacy_packing,
    )
    try:
        ray.get(futures)
    except BaseException:
        # Every rank must be out of the old refit before a caller can rebuild over
        # the survivors; see _settle_before_propagating.
        _settle_before_propagating(futures, _settle_budget(refit_timeout_s), "train")
        raise
    return True


def receive_collective_weights(
    generation: Any, *, refit_timeout_s: Optional[float] = None
) -> bool:
    """GeneratorAPI.receive_weights for a backend with update_weights_from_collective."""
    futures = generation.update_weights_from_collective(refit_timeout_s=refit_timeout_s)
    try:
        results = ray.get(futures)
    except BaseException:
        # Every rank must be out of the old refit before a caller can rebuild over
        # the survivors; see _settle_before_propagating.
        _settle_before_propagating(
            futures, _settle_budget(refit_timeout_s), "generation"
        )
        raise
    return all(result for result in results if result is not None)


def join_trainer_group(
    policy: Any,
    ip: str,
    port: int,
    world_size: int,
    *,
    train_world_size: int,
    nccl_peer: str = "nemo",
) -> bool:
    """TrainerAPI.join_weight_group for a policy with init_collective."""
    ray.get(
        policy.init_collective(
            ip, port, world_size, train_world_size=train_world_size, nccl_peer=nccl_peer
        )
    )
    return True


def join_generation_group(
    generation: Any,
    ip: str,
    port: int,
    world_size: int,
    *,
    train_world_size: int,
    rank_offset: int | None = None,
) -> bool:
    """GeneratorAPI.join_weight_group for a backend with init_collective."""
    if rank_offset is None:
        ray.get(
            generation.init_collective(
                ip, port, world_size, train_world_size=train_world_size
            )
        )
        return True
    if "rank_offset" not in inspect.signature(generation.init_collective).parameters:
        raise NotImplementedError(
            f"{type(generation).__name__} cannot share a weight-update communicator "
            "with other generators"
        )
    ray.get(
        generation.init_collective(
            ip,
            port,
            world_size,
            train_world_size=train_world_size,
            rank_offset=rank_offset,
        )
    )
    return True


def initialize_collective_refit_metadata(trainer: Any, generator: Any) -> None:
    """Negotiate the refit tensor layout through the trainer and generator clients."""
    state_dict_info = trainer.api.prepare_refit_info()
    prequant_names = generator.api.prepare_refit_info(state_dict_info)
    if not prequant_names:
        return
    if trainer.info.backend != "megatron":
        raise ValueError(
            "vllm_cfg.refit_prequantize requires the Megatron policy backend "
            "(policy.megatron_cfg.enabled=true); the Automodel workers do not "
            "implement trainer-side pre-quantized refit."
        )
    updated_info = trainer.api.enable_refit_prequantize(prequant_names)
    if updated_info is None:
        raise RuntimeError(
            "Trainer-side refit prequantization did not return updated metadata."
        )
    generator.api.prepare_refit_info(updated_info)


class CollectiveWeightSynchronizer(WeightSynchronizer):
    """Weight synchronizer using NCCL collectives for non-colocated deployments.

    Policy and generation workers run on separate GPU clusters. Weights are
    synchronized via NCCL broadcast over a pre-established process group.

    Args:
        policy: Policy object implementing ColocatablePolicyInterface.
        generation: Generation object implementing GenerationInterface.
        train_cluster: RayVirtualCluster for the training workers, used to
            obtain the master address/port and world size for collective init.
        inference_cluster: RayVirtualCluster for the inference workers.
        refit_timeout_s: Deadline for one refit collective. Each participating worker
            arms a watchdog and aborts its own communicator when it expires, which is
            what lets the controller rebuild over the survivors instead of blocking in
            NCCL forever. ``None`` disarms it entirely, so the hang protection is lost.
        offload_policy_before_refit: Whether to run the policy's existing refit
            offload lifecycle before exporting weights.
    """

    def __init__(
        self,
        policy: Any,
        generation: Any,
        train_cluster: Any,
        inference_cluster: Any,
        refit_timeout_s: Optional[float] = None,
        *,
        offload_policy_before_refit: bool = False,
    ) -> None:
        # None disarms the abort watchdog in every worker, which is the default and
        # reproduces the pre-existing behaviour exactly.
        self._refit_timeout_s = refit_timeout_s
        self._policy = policy
        self._generation = generation
        # Role-API clients; an existing client (a remote generator) is used as is.
        self._trainer = trainer_client(policy)
        self._generator = generator_client(generation)
        self._train_cluster = train_cluster
        self._inference_cluster = inference_cluster
        self._offload_policy_before_refit = offload_policy_before_refit
        self._stale = True
        # What the communicator was last built over. None until init_communicator.
        self._built_membership: Optional[RefitMembership] = None

    def sync_weights(
        self,
        *,
        timer: Optional[Timer] = None,
        kv_scales: Optional[dict[str, float]] = None,
    ) -> None:
        if self._offload_policy_before_refit:
            self._trainer.api.offload_before_refit()

        timer_context = (
            timer.time("prepare_for_generation/transfer_and_update_weights")
            if timer is not None
            else nullcontext()
        )
        with timer_context:
            sender_spec = self._sender_spec()
            # Both halves must run at once: each blocks until the broadcast completes.
            futures_train = [
                self._trainer.submit(
                    "send_weights",
                    kv_scales=kv_scales,
                    refit_timeout_s=self._refit_timeout_s,
                    buffer_size_bytes=sender_spec.buffer_size_bytes,
                    num_buffers=sender_spec.num_buffers,
                    use_legacy_packing=sender_spec.use_legacy_packing,
                )
            ]
            futures_inference = [
                self._generator.submit(
                    "receive_weights", refit_timeout_s=self._refit_timeout_s
                )
            ]

            try:
                futures_train[0].result()
            except BaseException:
                # Every rank must be out of the old refit before the caller can rebuild
                # over the survivors; see _settle_before_propagating. BOTH sides: the
                # rebuild dispatches init_collective to the generation ranks too, and a
                # failed send leaves the receive running. (send_weights has already
                # settled its own ranks, so the train half returns at once.)
                _settle_before_propagating(
                    futures_train, self._settle_budget_s(), "train"
                )
                _settle_before_propagating(
                    futures_inference, self._settle_budget_s(), "generation"
                )
                raise
            update_success = futures_inference[0].result()

            if not update_success:
                raise RuntimeError(
                    "Weight transfer failed during NCCL collective sync. "
                    "This often indicates an issue with the NCCL process group "
                    "or the generation backend worker."
                )

        self._stale = False

    def _sender_spec(self) -> Any:
        """The packing the generator asks the trainer to broadcast with."""
        from nemo_rl.models.generation.interfaces import CollectiveSenderSpec

        fields = self._generator.info.collective_sender
        return CollectiveSenderSpec(**fields) if fields else CollectiveSenderSpec()

    @property
    def is_stale(self) -> bool:
        return self._stale

    @property
    def built_membership(self) -> Optional[RefitMembership]:
        """Membership the communicators were last built over; None before the first build."""
        return self._built_membership

    def rebind_generation(self, generation: Any) -> None:
        """Use a new copy of the generation and apply the current membership to it."""
        self._generation = generation
        self._generator = generator_client(generation)
        if self._built_membership is not None:
            generation.set_refit_membership(self._built_membership)

    def _desired_membership(
        self, absent_shards: Sequence[int], train_world_size: int
    ) -> Optional[RefitMembership]:
        """The membership to track, or None for a backend that owns no DP worker group.

        NOT every GenerationInterface has one, and the interface declares nothing either
        way -- so reading ``self._generation.worker_group`` assumes a vLLM shape that
        this synchronizer is not entitled to assume.

        None means "this backend has no shards to track", which is the same thing an
        unrecorded membership already meant: every reconcile falls through to "nothing to
        do", exactly as it behaved before membership tracking existed. Re-admission is only
        meaningful where shards exist.

        Deliberately NOT mirrored on the reshard synchronizer. nccl_reshard is a vLLM-only
        transport that REQUIRES a worker group, so a missing one there is a
        misconfiguration that should fail loudly rather than silently degrade.
        """
        # A remote generator exposes no worker group: no membership to track.
        worker_group = getattr(
            local_backend(self._generation, required=False), "worker_group", None
        )
        if worker_group is None:
            return None
        return desired_membership(
            absent_shards=absent_shards,
            dp_size=worker_group.dp_size,
            total_gen_workers=len(worker_group.workers),
            train_world_size=train_world_size,
        )

    def init_communicator(self) -> None:
        # prepare_refit_info is called before init_collective. This matches
        # distillation.py ordering. Neither call depends on the other today,
        # but we document this as the canonical ordering for future reference.
        initialize_collective_refit_metadata(self._trainer, self._generator)

        ip, port = self._train_cluster.get_master_address_and_port()
        train_world_size = self._train_cluster.world_size()
        inference_world_size = self._generator.info.world_size
        if inference_world_size is None:
            if self._inference_cluster is None:
                raise ValueError(
                    "The generator reports no weight-update world size and has no "
                    "inference cluster in this process"
                )
            inference_world_size = self._inference_cluster.world_size()
        world_size = train_world_size + inference_world_size

        sender_spec = self._sender_spec()
        # Both sides rendezvous on one communicator, so both must be joining at once.
        joins = [
            self._trainer.submit(
                "join_weight_group",
                ip,
                port,
                world_size,
                train_world_size=train_world_size,
                nccl_peer=sender_spec.nccl_peer,
            ),
            self._generator.submit(
                "join_weight_group",
                ip,
                port,
                world_size,
                train_world_size=train_world_size,
            ),
        ]
        for join in joins:
            join.result()
        # Recorded so the first reconcile can tell "unchanged" from "never built".
        self._built_membership = self._desired_membership([], train_world_size)

    def _settle_budget_s(self) -> float:
        """How long to let stragglers unwind: their own deadline, plus a little.

        A rank that has not given up yet will do so when its watchdog fires, which is the
        same ``refit_timeout_s`` every rank was armed with. Without a configured deadline
        there is nothing bounding them, so fall back to a fixed wait rather than blocking
        the recovery indefinitely.
        """
        return _settle_budget(self._refit_timeout_s)

    def reconcile_communicator(
        self, absent_shards: Sequence[int], force: bool = False
    ) -> bool:
        """Rebuild the refit communicator over the surviving generation shards.

        ``model_update_group`` spans every train and inference rank and was built once,
        at setup, over the full fleet. The refit is a broadcast on that group, so a
        missing rank blocks it forever -- inside NCCL, where it produces no error and no
        progress while Ray still reports every actor healthy. Rebuilding without the dead
        ranks is what lets the run continue.

        Safe for the broadcast because rank 0 is a trainer and trainers are never
        excluded, so the root is stable across a rebuild and each receiver still slices
        the same byte stream locally.

        Rebuild rather than ``shrink``/``grow``. The pinned NCCL exports both -- checked
        against ``nccl.core.communicator.Communicator``, which also exports ``revoke``,
        ``suspend``, ``resume`` and ``split`` (2.28.9 exported only ``shrink``; uv.lock
        pins 2.30.7 and 2.30.4 in the dev image already has them). So this is a choice
        rather than a limitation: the
        nccl_reshard transport has to regenerate its refit plan on any membership change
        whatever NCCL supports, restore is dominated by the minutes an engine takes to
        reload, and one path shared with ``init_communicator`` is exercised by every
        normal run instead of only after a failure.
        """
        membership = self._desired_membership(
            absent_shards, self._train_cluster.world_size()
        )
        # A backend with no DP worker group has no membership to reconcile, and never had
        # one to lose: nothing can be absent, so there is nothing to rebuild over. Returning
        # False here is what this method did for every backend before membership tracking
        # existed. See _desired_membership.
        if membership is None:
            return False
        # An unrecorded membership means the full fleet -- see should_rebuild's docstring,
        # which owns the rest of this rule for both hardened transports.
        built = self._built_membership
        if built is None:
            # Not Optional in practice: _desired_membership only returns None for a
            # backend with no worker group, and the check above already ruled that out
            # for this same call. `or membership` rather than an assert so a future
            # change to that invariant degrades to "assume the current membership was
            # built", which is what an unrecorded membership already means.
            built = (
                self._desired_membership([], membership.train_world_size) or membership
            )
            self._built_membership = built
        if not should_rebuild(
            desired=membership,
            built=built,
            absent_shards=absent_shards,
            force=force,
        ):
            return False

        # A fresh port every time: the rendezvous store for the previous world may still
        # be bound, and the cluster hands out a unique port per call for exactly this.
        ip, port = self._train_cluster.get_master_address_and_port()
        print(
            f"  refit: rebuilding communicator over shards "
            f"{membership.surviving_shards}; world_size {membership.world_size}, "
            f"port {port}",
            flush=True,
        )

        # RECORDED BEFORE THE FIRST DISPATCH, not merely before the last one. Every refit
        # dispatch resolves its targets through _refit_leader_workers, which falls back to
        # the whole fleet while no membership is recorded -- so a dispatch that runs before
        # this line addresses the shard the reconcile is in the middle of removing.
        #
        # It sat 21 lines lower, after prepare_refit_info, and that ordering raised
        # ActorDiedError out of reconcile_communicator after the rebuild had already
        # succeeded. Every collective-transport recovery variant failed and every
        # nccl_reshard one passed, because _build on that side records it first.
        # Membership exists only for an in-process generator (see _desired_membership),
        # so the rebuild below uses its Ray-level methods directly.
        self._generation.set_refit_membership(membership)

        # Re-run for the whole fleet, not just for new shards. A restarted engine has no
        # state_dict_info at all -- update_weights_from_collective asserts on it -- and
        # this is metadata rather than weights, so redistributing it to shards that
        # already have it is cheap and removes the need to track who is new.
        initialize_collective_refit_metadata(self._trainer, self._generator)

        # nccl_peer, exactly as init_communicator passes it. The receiver's bootstrap is
        # not negotiable: "nemo" publishes a raw unique ID and warms up with a rank-0
        # broadcast, "vllm" adds a pickled ID key and warms up with an all-reduce. Omitting
        # it here silently rebuilt with the "nemo" default, and mismatched warmups on one
        # communicator HANG rather than error -- the exact failure this path exists to
        # remove, reappearing inside the recovery.
        sender_spec = self._generation.get_collective_sender_spec()
        futures_train = self._policy.init_collective(
            ip,
            port,
            membership.world_size,
            train_world_size=membership.train_world_size,
            nccl_peer=sender_spec.nccl_peer,
        )
        futures_inference = self._generation.rebuild_collective(membership, ip, port)
        ray.get(futures_train + futures_inference)
        self._built_membership = membership
        return True

    def shutdown(self) -> None:
        # The NCCL process group lifecycle is managed by Ray actor teardown.
        # Explicit destroy_process_group() is not needed here because the
        # workers that own the group are destroyed when the cluster shuts down.
        pass
