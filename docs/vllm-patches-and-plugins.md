# vLLM Patches and Plugins

Sometimes NeMo RL needs vLLM to behave differently at one spot. Every such change lives in one package, NeMo RL's vLLM plugin [`workspaces/nemo_rl_vllm_plugin`](https://github.com/NVIDIA-NeMo/RL/tree/main/workspaces/nemo_rl_vllm_plugin) (`nemo-rl-vllm-plugin`). This page covers the three ways to make a change, how to pick one, how each is tested, and the rules every change follows. Reviews and the `contributing` agent skill check changes against it (`skills/contributing/references/vllm-patches-and-plugins.md`).

## The Plugin

A vLLM plugin is a package with a `vllm.general_plugins` entry point. Once it is installed, vLLM calls its function in every process it starts: the front end, the EngineCore process the async engine spawns, and each GPU worker. That is the only way to reach the processes vLLM spawns. vLLM has no other way to load a plugin: `VLLM_PLUGINS` only narrows the installed list by name.

- The entry point is `nemo_rl = "nemo_rl_vllm_plugin:register"`. Keep the name: users who set `VLLM_PLUGINS` list plugins by it.
- `register()` first checks that vLLM is the one version the package was tested with (`SUPPORTED_VLLM_VERSION`), then applies each change. For a custom vLLM build, set `NRL_VLLM_PLUGIN_ALLOW_ANY_VLLM=1`; each change still raises if it cannot apply.
- **Fixes** (vLLM bugs NeMo RL works around) are always applied. **Features** are applied only when their env var is set. `register()` runs before any engine config exists, so env vars are the only switch it can read; their names live in `nemo_rl_vllm_plugin/envs.py`. A feature that needs settings while it runs can read them from `additional_config`.
- Changes that only matter in NeMo RL's own actor are package functions NeMo RL calls, not applied by `register()`.
- The package never imports `nemo_rl`, and its modules import only the standard library at the top; vLLM, torch and ray are imported inside functions. It installs into NeMo RL's image as a workspace member, and into a stock vLLM image with `pip install --no-deps workspaces/nemo_rl_vllm_plugin` at image build time. `--no-deps` keeps pip away from the image's vLLM.
- vLLM only logs a plugin that fails to import, then runs without it. A NeMo RL feature that needs the plugin checks at engine startup that the entry point is installed, allowed by `VLLM_PLUGINS`, and imports.

## The Three Ways

| | Supported hook | Patch | In-memory rewrite |
|---|---|---|---|
| What you write | a call to a vLLM registry, or a class passed in a vLLM config field | a wrapper that **calls** vLLM's function | a **copy** of vLLM's function with a few lines changed |
| Who chose the spot | vLLM: it built the spot for outside code | NeMo RL: vLLM does not know | NeMo RL |
| Breaks when | vLLM changes a public interface (rare) | vLLM renames the function or changes its arguments | vLLM edits **any** line of that function |
| Lives | as long as NeMo RL needs it | as long as vLLM has no spot for it | until NeMo RL's vLLM PR is in the pinned vLLM |

### Supported Hook

In parts of vLLM built to be extended, vLLM looks a class up by a name from the config, in a dict from names to classes, and offers a public function that adds an entry ([quantization](https://github.com/vllm-project/vllm/blob/4ba787ec9959e566d3b587a796dff07673324da5/vllm/model_executor/layers/quantization/__init__.py#L58-L112)):

```python
register_quantization_config("nvfp4_pertoken")(NvFp4PerTokenConfig)
# config `quantization: nvfp4_pertoken` -> vLLM finds this class and calls its methods
```

Other spots: `ModelRegistry.register_model`, the attention backend registry, the tool and reasoning parser registries, and the config fields `worker_extension_cls`, `worker_cls` and `additional_config`. If vLLM has no spot for what you need, a hook cannot do it.

### Patch

With no spot, replace one of vLLM's functions with a wrapper that calls it. Use `nemo_rl_vllm_plugin.patching.wrap`, which raises if the function is gone and wraps only once:

```python
def _wrap_init(original):
    def init(self, *args, **kwargs):
        original(self, *args, **kwargs)  # all of vLLM's code still runs
        self.has_own_lm_head = self.config.draft_vocab_size != self.config.vocab_size
    return init

wrap(Eagle3LlamaForCausalLM, "__init__", _wrap_init)
```

A patch fits when the change goes before the function, after it, or on its result.

### In-Memory Rewrite

When the change is a few lines inside a function, a wrapper cannot reach it. Take the function's source, replace text that must appear exactly once, compile it, and swap it in, like a patch. Nothing on disk changes, so it works on read-only images and whatever was imported first: the live function on the loaded class is replaced.

```python
rewrite(VllmBackend, "__call__",
        old='f"rank_{rank}_{dp_rank}"',
        new='f"rank_{rank}_{dp_rank}_dev{torch.cuda.current_device()}"',
        source_sha256="…")  # hash of the original function in the pinned vLLM
```

The edit is the change you send to vLLM as a PR. Its docstring links that PR and says when to remove it ("Remove once vLLM includes …"). Only code inside a function or method can be rewritten; a change to top-level module code goes to vLLM first.

## Which One to Use

Answer in order:

1. Does vLLM have a spot (a registry or config field) for this? Use a **supported hook**.
2. Does the change fit around one whole function: before it, after it, or on its result? Use a **patch**.
3. Otherwise, the change is inside a function. Use an **in-memory rewrite**, and open the vLLM PR.

## Rules for Every Change

- **Fail loudly at startup.** Every hook, patch and rewrite raises when it cannot apply; never warn and continue. A warning in a worker log is not enough: a vLLM bump must fail in CI, not partway through a GPU job.
- **Safe to run twice.** vLLM may call `register()` more than once in a process.
- **Call the original.** Other packages' plugins may wrap the same function, and vLLM does not fix the order it loads plugins in.
- **Register only names NeMo RL owns.** A second registration of a model architecture, quantization method or attention backend raises or silently replaces the first, depending on the registry. If NeMo RL replaces a vLLM built-in on purpose, say so in a comment at the registration.
- **Delete a rewrite when its vLLM PR lands.** When a vLLM bump breaks a rewrite's test, check whether the PR landed and delete the rewrite instead of updating it.

## How Each Change Is Tested

Tests live in `tests/unit/nemo_rl_vllm_plugin/`. They run on CPU; the ones that need vLLM are `vllm`-marked and run against the installed vLLM, so the vLLM bump PR fails, not a later GPU job.

| Kind | One test per change checks | Fails on the bump when |
|---|---|---|
| Supported hook | register, then ask vLLM's public lookup for the name (e.g. `get_quantization_config("...")`); expect NeMo RL's class | vLLM changes or removes that public API |
| Patch | the target exists and its signature has the arguments the wrapper uses; after applying, the attribute is NeMo RL's wrapper; applying twice wraps once; one behavior check on a small stand-in object | vLLM renames the function or changes what the wrapper reads |
| In-memory rewrite | the old text appears exactly once in the installed function; the result compiles and replaces the original; applying twice is a no-op; a recorded sha256 of the original function's source still matches | vLLM edits any line of that function |

`test_plugin_register.py` loads the plugin the way vLLM does, through `vllm.plugins.load_general_plugins()` in a fresh process with every feature's env var on, and checks every change is in place. Add each new change to it. The existing GPU and nightly tests for each feature show that the change does what it should.

When a rewrite's hash test fails on a bump, either NeMo RL's vLLM PR landed (delete the rewrite) or someone re-reads the new function, confirms the rewrite still does the right thing, and records the new hash.

## Next to Other Packages' Plugins

vLLM runs every installed `vllm.general_plugins` entry point, so other packages' plugins (for example, one that adds a model) run next to NeMo RL's. The rules above keep them working together. Two more:

- Use a unique entry-point name. Two packages with the same name silently replace each other.
- If you set `VLLM_PLUGINS`, list every plugin you need. It filters by name.
