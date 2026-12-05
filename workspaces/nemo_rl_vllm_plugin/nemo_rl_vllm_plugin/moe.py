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

"""Routed-experts capture (router replay) on monolithic fused-MoE kernels.

Both fixes are always applied; they act only when routed-experts capture is on.
"""

from nemo_rl_vllm_plugin.patching import rewrite, when_imported

MOE_RUNNER = "vllm.model_executor.layers.fused_moe.runner.moe_runner"
CAPTURER = "vllm.model_executor.layers.fused_moe.routed_experts_capturer"
# Imports bind_routed_experts_capturer by name.
AUX_OUTPUT_WORKER = "vllm.distributed.aux_output_connector.worker"

MONOLITHIC_CAPTURE_EDITS = (
    (
        (
            "        if self.routed_experts.quant_method.is_monolithic:\n"
            "            # Monolithic kernels: pass router_logits to routed_experts\n"
            "            router_logits = self.router.prepare_monolithic_logits(router_logits)\n"
            "            fused_out = self.routed_experts.forward_monolithic("
        ),
        (
            "        if self.routed_experts.quant_method.is_monolithic:\n"
            "            # Monolithic kernels: pass router_logits to routed_experts\n"
            "            router_logits = self.router.prepare_monolithic_logits(router_logits)\n"
            "            # NeMo-RL patch (routed-experts capture for router replay): "
            "monolithic MoE kernels compute top-k routing\n"
            "            # inside the fused kernel and never call router.select_experts,\n"
            "            # so the RoutedExpertsCapturer hook never fires and returned\n"
            "            # routes are all-zero. Fire it explicitly when capture is on.\n"
            '            if getattr(self.router, "capture_fn", None) is not None:\n'
            "                self.router.select_experts(\n"
            "                    hidden_states=hidden_states,\n"
            "                    router_logits=router_logits,\n"
            "                    topk_indices_dtype=self._quant_method.topk_indices_dtype,\n"
            "                    input_ids=input_ids,\n"
            "                )\n"
            "            fused_out = self.routed_experts.forward_monolithic("
        ),
    ),
)


def capture_monolithic_routes() -> None:
    """Fire the routed-experts capture hook on the monolithic fused-MoE path.

    ``RoutedExpertsCapturer`` is driven by the ``capture_fn`` that only fires inside
    ``BaseRouter._select_experts``, but ``MoERunner._apply_quant_method`` calls
    ``select_experts`` only on the modular kernel branch. Monolithic kernels (e.g. the
    FlashInfer TRT-LLM NVFP4-per-token fused MoE) route inside the kernel, so the
    capture buffer stays zero and Megatron's router replay dies with "Split sizes
    doesn't match total dim 0". This calls ``select_experts`` on the monolithic branch
    when capture is on.
    """
    from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner

    rewrite(MoERunner, "_apply_quant_method", MONOLITHIC_CAPTURE_EDITS)


ROUTER_FALLBACK_EDITS = (
    (
        (
            "            if not (\n"
            "                isinstance(fused_experts, FusedMoEExpertsMonolithic)\n"
            "                and fused_experts.supports_routing_replay_capture()\n"
            "            ):\n"
            "                raise ValueError(\n"
            '                    "Routed-experts capture is not supported with monolithic "\n'
            '                    f"MoE kernel {type(fused_experts).__name__}."\n'
            "                )\n"
            "            module.routed_experts.routing_sink = RoutedExpertsSink(\n"
            "                fused_experts.moe_config, capture_fn\n"
            "            )\n"
            "            num_bound += 1\n"
        ),
        (
            "            # NeMo-RL patch (router fallback for monolithic routed-experts capture):\n"
            "            # a monolithic kernel that does not capture routing itself is\n"
            "            # captured through the router; NeMo-RL's moe_runner patch fires\n"
            "            # router.select_experts on the monolithic branch when capture_fn is set.\n"
            "            if (\n"
            "                isinstance(fused_experts, FusedMoEExpertsMonolithic)\n"
            "                and fused_experts.supports_routing_replay_capture()\n"
            "            ):\n"
            "                module.routed_experts.routing_sink = RoutedExpertsSink(\n"
            "                    fused_experts.moe_config, capture_fn\n"
            "                )\n"
            "                num_bound += 1\n"
            "            elif isinstance(module.router, BaseRouter):\n"
            "                module.router.set_capture_fn(capture_fn)\n"
            "                num_bound += 1\n"
            "            else:\n"
            "                raise ValueError(\n"
            '                    "Routed-experts capture is not supported with monolithic "\n'
            '                    f"MoE kernel {type(fused_experts).__name__}."\n'
            "                )\n"
        ),
    ),
)


def capture_through_router_when_kernel_cannot() -> None:
    """Let monolithic kernels without in-kernel capture use the router's capture hook.

    ``bind_routed_experts_capturer`` rejects any monolithic kernel that does not report
    ``supports_routing_replay_capture()``. NeMo RL's NVFP4 per-token kernel reports no
    in-kernel capture, so it falls back to ``router.set_capture_fn``, the hook that
    ``capture_monolithic_routes`` fires.
    """
    from vllm.model_executor.layers.fused_moe import routed_experts_capturer

    rewrite(
        routed_experts_capturer, "bind_routed_experts_capturer", ROUTER_FALLBACK_EDITS
    )


def _rebind_in_aux_output_worker() -> None:
    import vllm.distributed.aux_output_connector.worker as worker
    from vllm.model_executor.layers.fused_moe import routed_experts_capturer

    worker.bind_routed_experts_capturer = (
        routed_experts_capturer.bind_routed_experts_capturer
    )


def apply() -> None:
    """Apply both fixes when vLLM imports the MoE runner and the capturer."""
    when_imported(MOE_RUNNER, capture_monolithic_routes)
    when_imported(CAPTURER, capture_through_router_when_kernel_cannot)
    when_imported(AUX_OUTPUT_WORKER, _rebind_in_aux_output_worker)
