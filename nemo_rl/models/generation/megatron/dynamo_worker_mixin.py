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
"""Worker-side hooks for a Megatron engine served through Dynamo."""

import asyncio
import dataclasses
import os
import uuid
from collections.abc import Mapping
from concurrent.futures import Future as ConcurrentFuture
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

import torch

from nemo_rl.distributed.virtual_cluster import (
    DEFAULT_DYNAMO_SYSTEM_PORT_RANGE_HIGH,
    DEFAULT_DYNAMO_SYSTEM_PORT_RANGE_LOW,
    _get_free_port_local,
    _get_node_ip_local,
)
from nemo_rl.models.generation.disagg_layout import ROLES, Role
from nemo_rl.models.generation.megatron.dynamo_config import DYNAMO_COMPONENT_BY_ROLE
from nemo_rl.models.generation.megatron.megatron_worker import MegatronGenerationMixin

if TYPE_CHECKING:
    from megatron.core.inference.contexts.dynamic_context import (
        DynamicInferenceContext,
    )
    from megatron.core.inference.engines.dynamic_engine import DynamicInferenceEngine
    from megatron.core.inference.text_generation_controllers.text_generation_controller import (
        TextGenerationController,
    )
    from megatron.inference.integrations.dynamo.telemetry import EngineEventReporter

    from nemo_rl.data.captured_media import MediaColumnSpec
    from nemo_rl.data_plane.interfaces import DataPlaneConfig
    from nemo_rl.models.generation.megatron.route_fragments import DecodeRoutes
    from nemo_rl.models.generation.megatron.token_capture import (
        TQMegatronTokenStager,
    )
    from nemo_rl.models.policy import PolicyConfig


def _role_from_generation_config(generation: Mapping[str, Any] | None) -> Role | None:
    """The engine role ``MegatronDynamoGeneration`` wrote into ``generation``, if any.

    ``generation`` may be absent or null: training-only workers (SFT, DPO)
    carry no generation config and have no role.

    Raises:
        ValueError: For a role that is neither ``prefill`` nor ``decode``.
    """
    if not generation:
        return None
    role = generation.get("_disaggregation_role")
    if role is None:
        return None
    if role not in ROLES:
        raise ValueError(
            "policy.generation._disaggregation_role must be 'prefill' or 'decode' when "
            f"set, got {role!r}; MegatronDynamoGeneration sets it per engine"
        )
    return role


def require_megatron_dynamo_integration() -> None:
    """Fail before model setup if this Megatron-LM cannot serve an engine behind Dynamo.

    The engine is only built at the first refit, after the model has loaded, so
    a missing integration would otherwise surface late. Two things are
    checked: the Dynamo integration package, and an ``InferenceConfig`` with
    ``disaggregation_role``, which every prefill/decode engine passes (a
    decode engine uses it to drop the Mamba prefix-cache budget its KV
    handoff refuses).

    Raises:
        RuntimeError: When either is missing.
    """
    # Deferred: Megatron-LM is only importable on the workers, and the Dynamo
    # integration only exists in recent Megatron-LM.
    try:
        import megatron.inference.integrations.dynamo.dynamic_engine  # noqa: F401
    except ImportError as e:
        raise RuntimeError(
            "A Megatron engine behind Dynamo needs a Megatron-LM with the Dynamo "
            "integration (megatron.inference.integrations.dynamo)"
        ) from e
    from megatron.core.inference.config import InferenceConfig

    if "disaggregation_role" not in {
        field.name for field in dataclasses.fields(InferenceConfig)
    }:
        raise RuntimeError(
            "Megatron prefill/decode engines behind Dynamo need a Megatron-LM whose "
            "InferenceConfig has disaggregation_role; this one is older. Use a "
            "newer Megatron-LM or remove policy.generation.dynamo."
        )


class MegatronDynamoGenerationMixin(MegatronGenerationMixin):
    """Prefill/decode engine hooks for a Megatron worker served through Dynamo.

    Composed into ``MegatronPolicyWorkerImpl`` ahead of
    ``MegatronGenerationMixin``, so every Megatron worker carries it. A worker
    whose config has no ``generation._disaggregation_role`` (training, plain
    inference) gets the plain behaviour: every override here falls back to
    ``super()`` when the role is unset. ``MegatronDynamoGeneration`` sets the
    role per engine; it picks the state-handoff engine variant and its KV
    transfer agents.

    Any further override of a ``MegatronGenerationMixin`` method must fall back
    the same way; ``test_megatron_dynamo_worker_mixin`` lists the guarded ones.

    Token capture behind Dynamo installs none of the engine-side Megatron-LM
    hooks the base class does (``engine.prompt_preparer`` and
    ``engine.payload_stager``): the frontend reads the capture prefix and
    splices it, and the decode engine's adapter stages each finished call
    through ``stage_dynamo_gym_call``. So no engine prepares or stages a
    request itself, and a call never carries ``offload_params``.
    """

    cfg: dict[str, Any]
    rank: int
    dynamic_inference_engine: Optional["DynamicInferenceEngine"]
    coordinator_addr: Optional[str]
    _inference_loop: Optional[asyncio.AbstractEventLoop]
    _inference_engine_initialized: bool
    _token_capture_enabled: bool

    @property
    def _disaggregation_role(self) -> Role | None:
        """``"prefill"`` or ``"decode"`` for an engine behind Dynamo; ``None`` otherwise."""
        return _role_from_generation_config(self.cfg.get("generation"))

    def _check_generation_requirements(self, config: "PolicyConfig") -> None:
        # Before the model loads, not at the first refit that builds the engine.
        if _role_from_generation_config(config.get("generation")) is not None:
            require_megatron_dynamo_integration()
        super()._check_generation_requirements(config)

    def _init_inference_engine_state(self) -> None:
        super()._init_inference_engine_state()
        if self._disaggregation_role is None:
            return
        # Set by attach_dynamo_events once the engine serves through a Megatron
        # Dynamo adapter.
        self._dynamo_event_reporter: Optional["EngineEventReporter"] = None
        # Rank zero only: the task serving this engine's Dynamo endpoint, once
        # start_dynamo_endpoint scheduled it on the inference loop.
        self._dynamo_endpoint_future: Optional[ConcurrentFuture] = None
        # What start_dynamo_endpoint returned; kept so a repeat call reads the
        # same ports and handoff owner.
        self._dynamo_endpoint_metadata: Optional[dict[str, Any]] = None
        # Decode rank zero only: the stager setup_token_capture builds for
        # stage_dynamo_gym_call. Never attached to the engine.
        self._dynamo_gym_stager: Optional["TQMegatronTokenStager"] = None

    def _inference_config_overrides(self) -> dict[str, Any]:
        role = self._disaggregation_role
        if role is None:
            return super()._inference_config_overrides()
        # Prefill and decode engines are separate process groups, so the
        # handoff must cross them; NIXL is the only transport that does. The
        # role sizes role-specific buffers: a decode context drops the Mamba
        # prefix cache that prefix_caching_mamba_gb gives prefill.
        return {
            "kv_transport_backend": "nixl",
            "disaggregation_role": role,
            # Handoffs can hold every Mamba slot; keep one for EP dummy forwards.
            "reserve_recurrent_state_dummy_slot": True,
        }

    def _build_dynamic_inference_engine(
        self,
        controller: "TextGenerationController",
        context: "DynamicInferenceContext",
    ) -> "DynamicInferenceEngine":
        role = self._disaggregation_role
        if role is None:
            return super()._build_dynamic_inference_engine(controller, context)
        # Prefill/decode behind Dynamo: the state-handoff engine pins prefill
        # blocks until decode releases them and imports them on decode.
        # Deferred: the Dynamo integration is optional (absent from older
        # Megatron-LM) and only Dynamo-attached engines load it.
        from megatron.inference.integrations.dynamo.dynamic_engine import (
            DynamoDynamicInferenceEngine,
        )

        engine = DynamoDynamicInferenceEngine(controller, context)
        # Collective over the engine's model-parallel ranks. The Dynamo adapter
        # claims every handoff before decode reads it, so unclaimed prefill
        # offers may expire instead of staying pinned forever.
        engine.setup_kv_transfer(role=role, require_handoff_claim=True)
        return engine

    def _coordinator_kwargs(self) -> dict[str, Any]:
        if self._disaggregation_role is None:
            return super()._coordinator_kwargs()
        # The peer role's engines connect to this coordinator from other
        # processes and nodes.
        return {"hostname": _get_node_ip_local()}

    def attach_dynamo_events(self, *, parent_event_address: str) -> None:
        """Send this engine's events to its Megatron Dynamo adapter.

        Runs on every rank once the engine and its coordinator are up, after
        rank zero started the adapter, the way the vLLM worker registers an
        engine that already serves. Only rank zero's reporter connects: it
        forwards progress and KV events and queues "ready" with the coordinator
        address for the adapter, which is what lets the adapter register the
        engine with the frontend. The reporter is kept only once "ready" is
        queued, so a failed attach can be retried; a repeat call with the same
        address is a no-op.

        Args:
            parent_event_address: ZMQ address the adapter listens on for
                engine events.

        Raises:
            RuntimeError: The engine is not built yet, or (on rank zero) its
                inference coordinator is not listening yet.
            ValueError: A repeat call names a different adapter address.
        """
        if not self._inference_engine_initialized:
            raise RuntimeError(
                "attach_dynamo_events needs the inference engine to be built "
                "(the first refit builds it)"
            )
        if self._dynamo_event_reporter is not None:
            attached_address = self._dynamo_event_reporter.parent_address
            if attached_address != parent_event_address:
                raise ValueError(
                    f"Engine events already go to {attached_address}; cannot "
                    f"re-attach them to {parent_event_address}"
                )
            return

        async def _attach() -> None:
            # On the inference loop: the engine fires its progress and KV-event
            # callbacks there.
            reporter = self._start_dynamo_event_reporter(parent_event_address)
            try:
                self._report_dynamo_ready(reporter)
            except Exception:
                # Leave nothing attached so a retry starts over and sends ready.
                reporter.stop()
                raise
            self._dynamo_event_reporter = reporter

        loop = self._inference_loop
        assert loop is not None, "the inference loop starts with the engine"
        asyncio.run_coroutine_threadsafe(_attach(), loop).result()

    def start_dynamo_endpoint(
        self,
        *,
        namespace: str,
        manager_env: Mapping[str, str],
        model_name: str,
        served_model_name: str,
        endpoint_types: list[str],
        engine_start_timeout_s: float,
        excluded_ports: list[int],
    ) -> dict[str, Any]:
        """Host Megatron-LM's Dynamo adapter for this engine on this rank.

        Runs on rank zero once the engine is built (the first refit builds it).
        The adapter (``MegatronLLMEngine``, an implementation of Dynamo's
        ``LLMEngine``) is driven by a Dynamo ``Worker`` task on the inference
        loop and does not hold the engine: in external launch mode it binds an
        event socket, waits for the "ready" message ``attach_dynamo_events``
        sends, connects an ``InferenceClient`` to the coordinator, and only
        then registers the engine with the frontend. The engine's role comes
        from its config. A second call while the endpoint serves returns the
        first call's metadata; once it stopped, failed or exited (see
        ``dynamo_endpoint_error``) it cannot be started again in this process
        (Dynamo's runtime serves one ``Worker`` per process).

        Args:
            namespace: Dynamo namespace shared with the frontend.
            manager_env: etcd / NATS connection variables from the managed runtime.
            model_name: Model the engine serves; also what the frontend lists.
            served_model_name: Name the frontend serves it under.
            endpoint_types: ``["completions"]`` or ``["chat", "completions"]``.
            engine_start_timeout_s: How long the adapter waits for the engine's
                ready message.
            excluded_ports: Ports earlier engines on this node took.

        Returns:
            ``node_ip``, ``event_port``, ``system_port``, ``parent_event_address``
            (what every rank's event reporter connects to) and ``handoff_owner``
            (decode only: the identity prefill pins KV blocks for).

        Raises:
            RuntimeError: The engine is not built yet, or its endpoint already
                stopped serving in this process.
        """
        role = self._disaggregation_role
        if role is None:
            raise RuntimeError(
                "start_dynamo_endpoint needs policy.generation._disaggregation_role; "
                "MegatronDynamoGeneration sets it per engine"
            )
        endpoint_error = self.dynamo_endpoint_error()
        if endpoint_error is not None:
            raise RuntimeError(
                f"This engine's Dynamo endpoint stopped serving ({endpoint_error}); "
                "Dynamo's runtime serves one Worker per process, so restart the "
                "engine instead"
            )
        if self._dynamo_endpoint_metadata is not None:
            return dict(self._dynamo_endpoint_metadata)
        if not self._inference_engine_initialized:
            raise RuntimeError(
                "start_dynamo_endpoint needs the inference engine to be built "
                "(the first refit builds it)"
            )
        # Deferred: ai-dynamo and the Megatron-LM Dynamo integration are
        # imported only by engines that serve through the frontend.
        from dynamo.common.backend import Worker
        from dynamo.common.model_fetch import fetch_model
        from megatron.inference.integrations.dynamo.args import Config

        from nemo_rl.models.generation.dynamo.megatron.adapter import (
            NemoRLMegatronLLMEngine,
        )

        node_ip = _get_node_ip_local()
        used = set(excluded_ports)
        event_port = _get_free_port_local(
            DEFAULT_DYNAMO_SYSTEM_PORT_RANGE_LOW,
            DEFAULT_DYNAMO_SYSTEM_PORT_RANGE_HIGH,
            max_retries=None,
            excluded_ports=used,
        )
        used.add(event_port)
        system_port = _get_free_port_local(
            DEFAULT_DYNAMO_SYSTEM_PORT_RANGE_LOW,
            DEFAULT_DYNAMO_SYSTEM_PORT_RANGE_HIGH,
            max_retries=None,
            excluded_ports=used,
        )
        # A fresh owner per launch: prefill pins KV blocks per decode owner.
        handoff_owner = uuid.uuid4().hex if role == "decode" else None
        # The Rust runtime reads these when the first Worker is constructed.
        os.environ.update({**manager_env, "DYN_SYSTEM_PORT": str(system_port)})
        config = Config(
            model=model_name,
            served_model_name=served_model_name,
            namespace=namespace,
            component=DYNAMO_COMPONENT_BY_ROLE[role],
            endpoint="generate",
            discovery_backend=manager_env.get("DYN_DISCOVERY_BACKEND", "etcd"),
            request_plane=manager_env.get("DYN_REQUEST_PLANE", "tcp"),
            event_plane=manager_env.get("DYN_EVENT_PLANE", "nats"),
            role=role,
            nproc_per_node=None,
            coordinator_host=node_ip,
            coordinator_port=None,
            worker_id_file=None,
            # Local-mode launch settings; unused in external mode.
            megatron_root="",
            drain_timeout=30.0,
            megatron_argv=[],
            engine_launch_mode="external",
            engine_start_timeout=float(engine_start_timeout_s),
            parent_event_host=node_ip,
            parent_event_port=event_port,
            endpoint_types=",".join(endpoint_types),
            handoff_owner=handoff_owner,
        )

        async def _serve() -> None:
            # As the adapter's own entry point does: a local path registers as
            # itself, a hub id as a metadata-only snapshot, never a second copy
            # of the weights.
            model_path = Path(model_name)
            registration_model = (
                str(model_path.resolve())
                if model_path.exists()
                else str(await fetch_model(model_name, ignore_weights=True))
            )
            # Megatron-LM's adapter, serving NeMo-Gym's chat calls too: they
            # are staged here, on the rank that holds the capture stager.
            engine = NemoRLMegatronLLMEngine(config, registration_model, host=self)
            # This is NeMo RL's process: Dynamo's setup would replace its root
            # handler and level.
            worker_config = dataclasses.replace(
                NemoRLMegatronLLMEngine.worker_config(config, registration_model),
                configure_logging=False,
            )
            # Dynamo's Worker installs SIGTERM/SIGINT handlers in this actor
            # process and, on those signals, shuts the adapter down its own way
            # (it force-exits the process if that overruns its deadline).
            await Worker(engine, worker_config).run()

        loop = self._inference_loop
        assert loop is not None, "the inference loop starts with the engine"
        self._dynamo_endpoint_future = asyncio.run_coroutine_threadsafe(_serve(), loop)
        print(
            f"[Rank {self.rank}] Dynamo {role} endpoint started: events on "
            f"tcp://{node_ip}:{event_port}, system port {system_port}",
            flush=True,
        )
        self._dynamo_endpoint_metadata = {
            "node_ip": node_ip,
            "event_port": event_port,
            "system_port": system_port,
            "parent_event_address": f"tcp://{node_ip}:{event_port}",
            "handoff_owner": handoff_owner,
        }
        return dict(self._dynamo_endpoint_metadata)

    def dynamo_endpoint_error(self) -> Optional[str]:
        """Why this engine's Dynamo endpoint stopped serving; None while it serves.

        Returns:
            None before ``start_dynamo_endpoint`` or while the endpoint task
            runs; ``"cancelled"`` when the task was cancelled; ``"exited"``
            when ``Worker.run`` returned; otherwise the ``repr`` of the
            exception the task raised.
        """
        future = self._dynamo_endpoint_future
        if future is None or not future.done():
            return None
        if future.cancelled():
            return "cancelled"
        error = future.exception()
        return "exited" if error is None else repr(error)

    def _setup_openai_api_server(self) -> Optional[str]:
        """Start no server: NeMo-Gym calls the Dynamo frontend, never an engine.

        The frontend's chat engine renders each call and sends it to the
        engines through Dynamo (``dynamo/megatron/adapter.py``), so the base
        class's per-engine Megatron-LM server, which would call this engine's
        coordinator directly and bypass the prefill/decode split, is not
        started. A worker without a role starts the base class's server.
        """
        if self._disaggregation_role is None:
            return super()._setup_openai_api_server()
        return None

    def dynamo_chat_spec(self) -> dict[str, Any]:
        """The chat settings this engine registers with the frontend."""
        # Deferred: the Dynamo chat backend is only loaded behind Dynamo.
        from nemo_rl.models.generation.dynamo.megatron.chat_backend import (
            megatron_chat_spec,
        )

        return megatron_chat_spec(self.cfg["generation"])

    def setup_token_capture(
        self,
        dp_cfg: "DataPlaneConfig",
        staging_partition: str,
        *,
        capture_media: bool = False,
    ) -> Optional["MediaColumnSpec"]:
        """Build the stager ``stage_dynamo_gym_call`` uses; attach nothing to the engine.

        Unlike the base class, no ``prompt_preparer`` or ``payload_stager``
        goes on the engine: behind Dynamo the frontend splices the capture
        prefix and the adapter stages the finished call, so an engine-side
        hook would only see calls it must not touch. A decode engine's rank
        zero builds the stager (and its TQ client). A prefill engine generates
        nothing and stages no call; with router replay, its rank zero sets the
        engine's ``routing_stager`` instead, since only it records the prompt's
        routes. Every rank still marks capture set up, so
        ``set_rollout_weight_version`` stamps prefill engines too.

        Raises:
            NotImplementedError: For media capture, which these engines do not serve.
            RuntimeError: The engine is not built yet.
        """
        if self._disaggregation_role is None:
            return super().setup_token_capture(
                dp_cfg, staging_partition, capture_media=capture_media
            )
        if capture_media:
            raise NotImplementedError(
                "Megatron engines behind Dynamo serve text prompts only"
            )
        engine = self.dynamic_inference_engine
        if engine is None:
            raise RuntimeError(
                "Megatron token capture requires an initialized inference engine"
            )
        self._token_capture_enabled = True
        if not engine.is_mp_coordinator:
            return None
        role = self._disaggregation_role
        if role == "prefill" and not self._router_replay_enabled:
            return None
        if (
            self._dynamo_gym_stager is not None
            or getattr(engine, "routing_stager", None) is not None
        ):
            return None

        from nemo_rl.data_plane import build_data_plane_client
        from nemo_rl.data_plane.tq_token_sink import TQStagingStore, TQTokenSink
        from nemo_rl.models.generation.megatron.route_fragments import (
            TQPrefillRouteSource,
            TQPrefillRouteStager,
        )
        from nemo_rl.models.generation.megatron.token_capture import (
            TQMegatronTokenStager,
        )

        expected_route_dims = None
        if self._router_replay_enabled:
            from nemo_rl.models.megatron.router_replay import (
                router_replay_dimensions_for_model,
            )

            expected_route_dims = router_replay_dimensions_for_model(self._gen_model())

        # Own no segment, as the base class's capture does.
        dp_client = build_data_plane_client(dp_cfg, bootstrap=False, segment_size=0)
        # With router replay, prefill writes and decode takes the prompt's routes
        # as extra keyed rows of the same staging partition.
        route_store = (
            TQStagingStore(dp_client, staging_partition=staging_partition)
            if self._router_replay_enabled
            else None
        )
        if role == "prefill":
            # The prompt's routes, which only this engine records (the handoff
            # carries none): Megatron-LM hands each handoff's to this stager.
            engine.routing_stager = TQPrefillRouteStager(
                route_store, expected_route_dims=expected_route_dims
            )
            return None
        self._dynamo_gym_stager = TQMegatronTokenStager(
            TQTokenSink(dp_client, staging_partition=staging_partition),
            # The decode engine's final record carries its own routes from the
            # prompt's end; the stager joins them with the prompt's, which the
            # prefill engine staged under the same request uid.
            require_routed_experts=self._router_replay_enabled,
            expected_route_dims=expected_route_dims,
            prefill_routes=(
                TQPrefillRouteSource(route_store) if route_store is not None else None
            ),
        )
        return None

    def stage_dynamo_gym_call(
        self,
        admission: dict[str, Any],
        *,
        prompt_token_ids: list[int],
        generated_token_ids: list[int],
        generated_log_probs: list[float],
        policy_epoch: Optional[list[list[int]]],
        decode_routes: Optional["DecodeRoutes"],
    ) -> dict[str, Any]:
        """Stage a NeMo-Gym call this engine's Dynamo adapter served; return its coords.

        Runs on a decode engine's rank zero, off the inference loop, with the
        stager ``setup_token_capture`` built.

        Raises:
            RuntimeError: Token capture was never set up on this engine.
        """
        stager = self._dynamo_gym_stager
        if stager is None:
            raise RuntimeError(
                "a captured NeMo-Gym call reached a Megatron engine behind Dynamo "
                "before token capture was set up on it"
            )
        return stager.stage_completed(
            admission,
            prompt_token_ids=prompt_token_ids,
            generated_token_ids=generated_token_ids,
            generated_log_probs=generated_log_probs,
            policy_epoch=policy_epoch,
            decode_routes=decode_routes,
        )

    def discard_dynamo_prefill_routes(self, request_uid: str) -> None:
        """Drop the prompt routes a prefill engine staged for a call that stages none.

        Runs on a decode engine's rank zero, off the inference loop. A no-op
        without router replay.
        """
        stager = self._dynamo_gym_stager
        if stager is not None:
            stager.discard_prefill_routes(request_uid)

    def _start_dynamo_event_reporter(
        self, parent_event_address: str
    ) -> "EngineEventReporter":
        """Connect the engine's progress and KV events to the adapter."""
        # Deferred: the Dynamo integration is optional (absent from older
        # Megatron-LM) and only Dynamo-attached engines load it.
        from megatron.inference.integrations.dynamo.telemetry import (
            EngineEventReporter,
        )

        reporter = EngineEventReporter(
            self.dynamic_inference_engine, parent_event_address
        )
        self.dynamic_inference_engine.set_progress_callback(
            lambda: reporter.observe("progress", {})
        )
        reporter.start()
        return reporter

    def _report_dynamo_ready(self, reporter: "EngineEventReporter") -> None:
        """Rank zero tells the adapter where the coordinator is and what it serves."""
        if torch.distributed.get_rank() != 0:
            return
        if self.coordinator_addr is None:
            raise RuntimeError("The inference coordinator is not listening yet")
        # Deferred: only Dynamo-attached engines use it, and it ships only with
        # the Megatron-LM versions that carry the Dynamo integration.
        from megatron.core.inference.engine_endpoint import InferenceEngineEndpoint

        endpoint = InferenceEngineEndpoint.from_engine(
            self.coordinator_addr,
            self.dynamic_inference_engine,
            logical_data_parallel_size=1,
        )
        reporter.observe("ready", endpoint.to_dict())
