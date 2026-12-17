---
title: "vLLM Patches and Plugins"
---
Sometimes NeMo RL needs vLLM to behave differently at one spot. Every such change lives in NeMo RL's vLLM plugin. There is one plugin package per vLLM minor version, each in its own folder under [`workspaces/vllm_plugins/`](https://github.com/NVIDIA-NeMo/RL/tree/main/workspaces/vllm_plugins): [`vllm_0_35`](https://github.com/NVIDIA-NeMo/RL/tree/main/workspaces/vllm_plugins/vllm_0_35) (`nemo-rl-vllm-plugin-0-35`) is the one for the vLLM NeMo RL pins today, and [`vllm_0_33`](https://github.com/NVIDIA-NeMo/RL/tree/main/workspaces/vllm_plugins/vllm_0_33) (`nemo-rl-vllm-plugin-0-33`) stays for vLLM 0.33. Each package is complete on its own, has the same import package (`nemo_rl_vllm_plugin`) and entry point, and supports only its own vLLM minor version, so a new vLLM never makes an old package more complex. Install exactly one. This page covers the three ways to make a change, how to pick one, which vLLM versions each change supports, how each is tested, what to do when vLLM is bumped, and the rules every change follows. Reviews and the `contributing` agent skill check changes against it (`skills/contributing/references/vllm-patches-and-plugins.md`).

## The Plugin

A vLLM plugin is a package with a `vllm.general_plugins` entry point. Once it is installed, vLLM calls its function in every process it starts: the front end, the EngineCore process the async engine spawns, and each GPU worker. That is the only way to reach the processes vLLM spawns. vLLM has no other way to load a plugin: `VLLM_PLUGINS` only narrows the installed list by name.

- The entry point is `nemo_rl = "nemo_rl_vllm_plugin:register"`. Keep the name: users who set `VLLM_PLUGINS` list plugins by it.
- `register()` picks each change's code for the installed vLLM, then applies it. If a change has no code for that vLLM, it raises before applying anything (see [vLLM Versions](#vllm-versions)).
- **Fixes** (vLLM bugs NeMo RL works around) are always applied. **Features** are applied only when their env var is set. `register()` runs before any engine config exists, so env vars are the only switch it can read; their names live in `nemo_rl_vllm_plugin/envs.py`. A feature that needs settings while it runs can read them from `additional_config`, or, when the settings decide which of its changes apply, from its env var's value (`NRL_VLLM_FP8_CONFIG` holds the fp8 config as JSON).
- Changes that only matter in NeMo RL's own actor are package functions NeMo RL calls, not applied by `register()`.
- The package never imports `nemo_rl`. The modules `register()` imports (`CHANGE_MODULES`) import only the standard library at the top; vLLM, torch and ray are imported inside functions. Replacement code too large for a function body lives in its own module that imports vLLM at the top (`fp8_refit`), imported only by a change's code and by NeMo RL's vLLM workers. ModelOpt is imported only inside the functions NeMo RL's ModelOpt workers call (`modelopt_quant`). NeMo RL installs the package for its pinned vLLM: the root `pyproject.toml` depends on it through a `[tool.uv.sources]` path, so only that one is in `uv.lock`, and the Dockerfile copies that folder. A stock vLLM image installs the package for its own vLLM with `pip install --no-deps workspaces/vllm_plugins/vllm_<minor>` at image build time. `--no-deps` keeps pip away from the image's vLLM.
- vLLM only logs a plugin that fails to import, then runs without it. A NeMo RL feature that needs the plugin checks at engine startup that the entry point is installed, allowed by `VLLM_PLUGINS`, and imports.

## The Three Ways

| | Supported hook | Patch | In-memory rewrite |
|---|---|---|---|
| What you write | a call to a vLLM registry, or a class passed in a vLLM config field | a wrapper that **calls** vLLM's function | a **copy** of vLLM's function with a few lines changed |
| Who chose the spot | vLLM: it built the spot for outside code | NeMo RL: vLLM does not know | NeMo RL |
| Breaks when | vLLM changes a public interface (rare) | vLLM renames the function or changes its arguments | vLLM edits **any** line of that function |
| Lives | as long as NeMo RL needs it | as long as vLLM has no spot for it | until every supported vLLM has NeMo RL's vLLM PR |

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
rewrite(VllmBackend, "__call__", edits=(
    # (old text, new text)
    ('f"rank_{rank}_{dp_rank}"',
     'f"rank_{rank}_{dp_rank}_dev{torch.cuda.current_device()}"'),
))
```

Its test pins a hash of vLLM's function for each vLLM range, so any vLLM edit to that function fails the test on the bump.

The edit is the change you send to vLLM as a PR. Its docstring links that PR and says when to remove it ("Remove once vLLM includes …"). Only code inside a function or method can be rewritten; a change to top-level module code goes to vLLM first.

## Which One to Use

Answer in order:

1. Does vLLM have a spot (a registry or config field) for this? Use a **supported hook**.
2. Does the change fit around one whole function: before it, after it, or on its result? Use a **patch**.
3. Otherwise, the change is inside a function. Use an **in-memory rewrite**, and open the vLLM PR.

## vLLM Versions

People run NeMo RL with different vLLM versions, including forks built between releases, so each change says which vLLM versions it was tested on. Each package covers one vLLM minor version, so its ranges stay inside that minor version; patch releases and dev builds are what they tell apart. A change is a `Change` (`nemo_rl_vllm_plugin.versions`) in its module's `CHANGES`; each module is listed in `CHANGE_MODULES`. It maps vLLM version ranges to the code for that range:

```python
EAGLE3 = "vllm.model_executor.models.llama_eagle3"
Change(
    "keep the eagle3 drafter's lm_head",
    by_vllm={">=0.35,<0.36": on_import(EAGLE3, keep_eagle3_draft_lm_head)},
)
```

A change checked on only some patch releases says so: the DSpark/DFlash draft refit change in `vllm_0_33` maps `"==0.33.0"`.

`on_import(module, fix)` (`nemo_rl_vllm_plugin.patching`) runs the fix when vLLM imports that module, so the plugin does not import every model in every process. The check imports the module right away instead, so each change runs and fails where it is listed.

- A range is a PEP 440 specifier. A dev build from a vLLM release branch uses the range its version is in (`0.35.1.dev5+gabc` is in `>=0.35,<0.36`). A build from vLLM `main` reports a release candidate (`0.35.0rc1.dev5+gabc`) and is in no range; see [Use a custom vLLM](/development/use-custom-vllm).
- A range with code has an upper bound, because later vLLM is untested. `None` (nothing to apply) may be open-ended. Ranges do not overlap.
- If any enabled change has no range for the installed vLLM, `register()` raises before it applies anything, naming every such change. There is no switch to skip this: an untested vLLM gets a clear error instead of a half-applied plugin.
- One feature env var can turn on several changes, each only for some of its values: fp8 refit's `NRL_VLLM_FP8_CONFIG` turns on the MXFP8 change only for an MXFP8 config. Give each such change a `when` test of the value.
- A change NeMo RL applies to an object it built (`at_startup=False`) has a public function NeMo RL calls, such as `actor.install_output_loop_yield`. That function asks `implementation(change)` for the code for the installed vLLM, so an untested vLLM fails there with the same error.

## When vLLM Is Bumped

Each step says what to check, not which test file, so it stays true as tests move. A bump to a new patch release (0.35.0 to 0.35.1) stays in the same package: run steps 2 to 5 in it. A bump to a new minor version (0.35 to 0.36) gets a new package:

1. **Copy the previous package.** Copy `workspaces/vllm_plugins/vllm_<old>` to `vllm_<new>` and rename its distribution to `nemo-rl-vllm-plugin-<new>`. Leave the old folder as it is, and copy `tests/unit/nemo_rl_vllm_plugin/` into it as `vllm_<old>/tests/`: those tests stay with the package they test.
2. **See what breaks.** On Linux, run the check against the new vLLM with the copied code: `uv run --no-project --with vllm==<new> --with ./workspaces/vllm_plugins/vllm_<new> python -m nemo_rl_vllm_plugin.check --as <old>`. It applies every change, features too, and lists each one as OK, NOT NEEDED, FAILED (with where), or NOT APPLIED HERE (a change on an object NeMo RL builds; its tests decide).
3. **Decide each change in the new package.** For each one, read the vLLM code it touches in the new version:
   - vLLM now does it (NeMo RL's vLLM PR landed, or vLLM fixed the bug): delete the change and its code from the new package. Keep any function NeMo RL calls, doing what the new vLLM needs.
   - It still applies and the vLLM code it touches did not change in a way that matters: change its range to the new version.
   - It no longer applies: write new code for the new version, in place of the old code.
4. **Update each change's tests,** including any hash or text the test records for the new version, then run the check again until every change is OK or NOT NEEDED.
5. **Run each change's tests.** Find the tests that exercise each change, and the nightly or GPU test that uses it, and run them on the new vLLM. If you cannot run them where you are (no GPU, no cluster access), stop and ask the person you are working for how they want them run; do not skip them.
6. **Switch NeMo RL to the new package.** In the root `pyproject.toml`, point the plugin dependency and its `[tool.uv.sources]` path at the new folder, change the Dockerfile's `COPY` of its `pyproject.toml` to match, and run `uv lock`.
7. **Delete packages no one needs.** When NeMo RL stops supporting an old vLLM, delete its folder.

## Rules for Every Change

- **Fail loudly at startup.** Every hook, patch and rewrite raises when it cannot apply; never warn and continue. A warning in a worker log is not enough: a vLLM bump must fail in CI, not partway through a GPU job.
- **Safe to run twice.** vLLM may call `register()` more than once in a process.
- **Call the original.** Other packages' plugins may wrap the same function, and vLLM does not fix the order it loads plugins in. The exception is a change whose point is to skip vLLM's step, such as fp8 refit's post-load replacements; its module docstring says why.
- **Register only names NeMo RL owns.** A second registration of a model architecture, quantization method or attention backend raises or silently replaces the first, depending on the registry. If NeMo RL replaces a vLLM built-in on purpose, say so in a comment at the registration.
- **Drop a rewrite when its vLLM PR lands.** When a vLLM bump breaks a rewrite's test, first check whether the PR landed. If it did, the new package drops the rewrite (or, for a patch release inside one package, that release's range maps to `None`); older packages keep it.

## How Each Change Is Tested

Tests for the package NeMo RL installs live in `tests/unit/nemo_rl_vllm_plugin/`; an older package's tests are in its own folder (`vllm_<minor>/tests/`) and run only with that package and its vLLM installed. They run on CPU; the ones that need vLLM are `vllm`-marked and run against the installed vLLM, so the vLLM bump PR fails, not a later GPU job. A test of the code for one range only starts with the `require_vllm` fixture (`require_vllm("==0.35.0")`), which skips it on any other vLLM.

| Kind | One test per change checks | Fails on the bump when |
|---|---|---|
| Supported hook | register, then ask vLLM's public lookup for the name (e.g. `get_quantization_config("...")`); expect NeMo RL's class | vLLM changes or removes that public API |
| Patch | the target exists and its signature has the arguments the wrapper uses; after applying, the attribute is NeMo RL's wrapper; applying twice wraps once; one behavior check on a small stand-in object | vLLM renames the function or changes what the wrapper reads |
| In-memory rewrite | the old text appears exactly once in the installed function; the result compiles and replaces the original; applying twice is a no-op; the sha256 of the original function's source recorded for the installed vLLM's range still matches | vLLM edits any line of that function |

Every change's ranges are checked too: each parses, each range with code has an upper bound, no version is in two ranges, and (with vLLM installed) every change has a range for the installed vLLM. `test_plugin_register.py` loads the plugin the way vLLM does, through `vllm.plugins.load_general_plugins()` in a fresh process with every feature's env var on, and checks every change is in place. Add each new change to it. The existing GPU and nightly tests for each feature show that the change does what it should.

When a rewrite's hash test fails on a bump, either NeMo RL's vLLM PR landed (drop the rewrite from the new package) or someone re-reads the new function, confirms the rewrite still does the right thing, and records the hash for the new range. [When vLLM Is Bumped](#when-vllm-is-bumped) has the whole procedure.

## Next to Other Packages' Plugins

vLLM runs every installed `vllm.general_plugins` entry point, so other packages' plugins (for example, one that adds a model) run next to NeMo RL's. The rules above keep them working together. Two more:

- Use a unique entry-point name. Two packages with the same name silently replace each other.
- If you set `VLLM_PLUGINS`, list every plugin you need. It filters by name.
