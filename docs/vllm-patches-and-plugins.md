# vLLM Patches and Plugins

Sometimes NeMo RL needs vLLM to behave differently at one spot. This page covers the three ways to do that, how to pick one, where the code goes, and the rules every change must follow. Reviews and the `contributing` agent skill check changes against it (`skills/contributing/references/vllm-patches-and-plugins.md`).

## The Three Ways

| | Supported hook | Patch | File rewrite |
|---|---|---|---|
| What you write | a call to a vLLM registry, or a class passed in a vLLM config field | an assignment that replaces a vLLM function: `SomeClass.method = wrapper` | a text replace on an installed vLLM `.py` file |
| What changes | vLLM looks up your class by a name from the config | vLLM's code calls your wrapper instead of its own function | vLLM's source text |
| Who chose the spot | vLLM: it built the spot for outside code | NeMo RL: vLLM does not know | NeMo RL |
| Breaks when | vLLM changes a public interface (rare) | vLLM renames or reshapes that function | vLLM edits those lines |

### Supported Hook

In parts of vLLM built to be extended, vLLM's code does not name the class it uses. It looks the class up by a name that comes from the config, in a Python dict from names to classes, and offers a public function that adds an entry. Quantization is one example ([vLLM source](https://github.com/vllm-project/vllm/blob/4ba787ec9959e566d3b587a796dff07673324da5/vllm/model_executor/layers/quantization/__init__.py#L58-L112)):

```python
# Inside vLLM.
_CUSTOMIZED_METHOD_TO_QUANT_CONFIG = {}  # name -> class

def register_quantization_config(name): ...  # adds an entry
def get_quantization_config(name): ...       # vLLM calls this at startup

# NeMo RL (nvfp4_pertoken.py). With `quantization: nvfp4_pertoken` in the
# config, vLLM finds this class and calls its methods.
register_quantization_config("nvfp4_pertoken")(NvFp4PerTokenConfig)
```

vLLM has a spot like this for each thing it expects outside code to add. Your class must have the methods vLLM calls.

| Spot | Lets you add |
|---|---|
| `ModelRegistry.register_model` | a model architecture |
| `register_quantization_config` | a weight format and its kernels |
| attention backend registry | an attention kernel |
| tool and reasoning parser registries | a model's tool-call or thinking format |
| config field `worker_extension_cls` | extra methods on every GPU worker (NeMo RL's refit methods) |
| config field `worker_cls` | a whole replacement GPU worker class |
| config field `additional_config` | settings for your own code; vLLM passes them everywhere |

If vLLM has no spot for what you need, a hook cannot do it.

### Patch

With no spot, replace one of vLLM's own functions. A method is an attribute on a class, so you assign a new function to it, usually a wrapper that calls the original and then changes the result ([#4090](https://github.com/NVIDIA-NeMo/RL/pull/4090)):

```python
orig = RayExecutorV2._build_runtime_env

def patched(self):
    env = orig(self)  # all of vLLM's code still runs
    env["nsight"] = build_executor_nsight_config(self.parallel_config)
    return env

RayExecutorV2._build_runtime_env = patched
```

A hook and a patch both change global state once at startup. The difference is that vLLM designed and keeps the hook, while a patch relies on vLLM's private names, arguments, return values and call order.

### File Rewrite

A patch can only replace a whole function. When the change is a few lines inside a large function, a patch would copy the whole function and have to track it on every vLLM release. Instead, edit the installed file before vLLM imports it ([#5405](https://github.com/NVIDIA-NeMo/RL/pull/5405)):

```python
src = src.replace('f"rank_{rank}_{dp_rank}"', 'f"rank_{rank}_{dp_rank}_dev{torch.cuda.current_device()}"')
```

The edit is the same change you send to vLLM as a PR. The rewrite stays until that PR is in the vLLM version NeMo RL pins.

## Which One to Use

Answer in order:

1. Does vLLM have a spot (a registry or config field) for this? Use a **supported hook**.
2. Does the change fit around one whole function: before it, after it, or by replacing a small one? Use a **patch**.
3. Otherwise, the change is inside a function. Use a **file rewrite**, and open the vLLM PR.

## Where the Code Goes

| Change | Where |
|---|---|
| Hook set where NeMo RL builds the engine (engine args, `worker_extension_cls`, `worker_cls`) | the vLLM worker that builds the engine, as today |
| Hook or patch that must run in processes vLLM starts itself (the async engine's EngineCore process, the per-GPU workers) | NeMo RL's vLLM plugin (below) |
| Patch that only NeMo RL's own actor needs | `nemo_rl/models/generation/vllm/patches.py` |
| File rewrite | `nemo_rl/models/generation/vllm/patches.py`, applied before vLLM is imported |

## Rules for Every Change

Every hook, patch and file rewrite fails at startup when it cannot apply, and has a unit test that fails on the vLLM upgrade that breaks it. A warning in a worker log is not enough: a vLLM bump must fail in CI, not partway through a GPU job.

| | At startup, if it cannot apply | Test that fails on the vLLM upgrade that breaks it |
|---|---|---|
| Supported hook | raises by itself (the import or call fails) | register, then ask vLLM for the name and check it returns NeMo RL's class |
| Patch | raise if the function to replace is missing; no fallback | a `vllm`-marked test on the real vLLM class: the target exists, the patch applies, and applying it a second time changes nothing |
| File rewrite | raise unless the text to replace is found exactly once | a `vllm`-marked test that applies the rewrite to the installed vLLM file and parses the result |

A file rewrite's docstring links its vLLM PR and says when to remove it ("Remove once vLLM includes …"). When a vLLM bump breaks the rewrite's test, check whether that PR landed and delete the rewrite instead of updating it.

## NeMo RL's vLLM Plugin

A vLLM plugin is a `vllm.general_plugins` entry point in a package's `pyproject.toml`. vLLM calls its function in every process it starts, which is the only way to reach the processes vLLM spawns.

- NeMo RL has one entry point, named for NeMo RL, that calls one `register()`. Add a feature by calling its setup from `register()`, not by adding a second entry point: users list plugins by name in `VLLM_PLUGINS`, so every new or renamed entry point breaks their setups.
- Each feature's setup does nothing unless that feature is turned on, is safe to call twice (it sets an "already done" flag on what it patched), and calls the original function it replaces.
- The plugin module imports only the standard library at the top, and imports vLLM and NeMo RL modules inside the setup functions, because vLLM imports it in every process. Do not put it under `nemo_rl/models/generation/vllm/`, whose `__init__` imports the whole generation stack.
- When a feature needs the plugin, check at engine startup that the entry point is installed, allowed by `VLLM_PLUGINS`, and imports cleanly. vLLM only logs a plugin that fails to import, then runs without it.

## Next to Other Packages' Plugins

vLLM runs every installed `vllm.general_plugins` entry point, so other packages' plugins (for example, one that adds a model) run next to NeMo RL's. To keep them working together:

- Use a unique entry-point name. Two packages with the same name silently replace each other.
- Register only names NeMo RL owns: model architectures, quantization methods, attention backends. A second registration of a name raises or silently replaces the first, depending on the registry. If NeMo RL replaces a vLLM built-in on purpose, say so in a comment at the registration.
- A patch calls the original function. vLLM does not fix the order it loads plugins in, and wrappers that call the original stack in any order.
- If you set `VLLM_PLUGINS`, list every plugin you need. It filters by name.
