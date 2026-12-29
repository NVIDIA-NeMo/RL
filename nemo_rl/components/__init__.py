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
"""Role APIs, clients and backend registry for NeMo-RL components.

The SingleController reaches the trainer and the generator only through a
:class:`~nemo_rl.components.client.ComponentClient`. Each role has one API
(:mod:`nemo_rl.components.api`); the transport behind a client (in-process
today, HTTP for remote generation) is a deployment choice.

Modules in this package import neither Torch, Ray nor a backend framework.
"""
