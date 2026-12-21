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

"""Keep a co-trained drafter's modules its own (feature: ``NRL_DRAFT_DISABLE_MODULE_SHARING``).

vLLM's ``load_dspark_model`` / ``load_dflash_model`` / ``load_eagle_model`` alias the
drafter's embed_tokens and lm_head modules to the target model's whenever the drafter's
``load_weights`` has not marked them as owned, which is always the case under
``load_format="dummy"``, where no checkpoint weights are read at startup. With draft
co-training the refit stream carries trained ``draft.embed_tokens`` / ``draft.lm_head``
weights, and loading them through the aliased modules silently replaces the POLICY
model's serving embed and lm_head with the draft's. Forcing ``_should_share`` to False
makes the drafter keep the modules it built in ``__init__``; refit fills them before the
first generation, and CUDA graphs capture drafter-owned storage.

``_should_share`` is defined in the eagle utils module. The dflash utils module imports
it by value when it loads, so its global is replaced too. ``load_dspark_model`` and the
eagle3 proposer import it from the eagle utils module each time they run, so they get
the replacement.

The replacements skip vLLM's decision instead of calling it: never sharing is the
change. They must be in place before the engine loads the drafter and captures CUDA
graphs, which ``register()`` ensures.
"""

from collections.abc import Callable
from typing import Any

from nemo_rl_vllm_plugin import envs
from nemo_rl_vllm_plugin.patching import on_import, wrap
from nemo_rl_vllm_plugin.versions import Change

EAGLE_UTILS = "vllm.v1.worker.gpu.spec_decode.eagle.utils"
DFLASH_UTILS = "vllm.v1.worker.gpu.spec_decode.dflash.utils"


def _never_share(original: Callable[..., bool]) -> Callable[..., bool]:
    def should_share(eagle: Any, flag: str, draft: Any, target: Any) -> bool:
        return False

    return should_share


def keep_eagle_utils_modules() -> None:
    """``_should_share`` in the eagle utils module, which dspark and eagle3 also read."""
    from vllm.v1.worker.gpu.spec_decode.eagle import utils

    wrap(utils, "_should_share", _never_share)


def keep_dflash_utils_modules() -> None:
    """The dflash utils module's own copy of ``_should_share``."""
    from vllm.v1.worker.gpu.spec_decode.dflash import utils

    wrap(utils, "_should_share", _never_share)


CHANGES = (
    Change(
        "drafter keeps its modules (eagle utils, dspark, eagle3)",
        by_vllm={">=0.35,<0.36": on_import(EAGLE_UTILS, keep_eagle_utils_modules)},
        env=envs.DRAFT_DISABLE_MODULE_SHARING,
    ),
    Change(
        "drafter keeps its modules (dflash utils)",
        by_vllm={">=0.35,<0.36": on_import(DFLASH_UTILS, keep_dflash_utils_modules)},
        env=envs.DRAFT_DISABLE_MODULE_SHARING,
    ),
)
