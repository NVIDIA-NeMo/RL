---
title: "Documentation Development"
---
<span id="documentation-development"></span>
- [Documentation Development](#documentation-development)
  - [Build the Documentation](#build-the-documentation)
  - [Live Building](#live-building)
  - [Check the Fern Documentation](#check-the-fern-documentation)
  - [Sphinx Builds for Older Docs](#sphinx-builds-for-older-docs)
    - [Checking for Broken Links](#checking-for-broken-links)
    - [Preview Sphinx Pages](#preview-sphinx-pages)
  - [Run Tests in Python Docstrings](#run-tests-in-python-docstrings)
  - [Write Tests in Python Docstrings](#write-tests-in-python-docstrings)
  - [Documentation Version](#documentation-version)

## Build the Documentation

Edit Nightly pages under `fern/versions/nightly/pages/`. When you add or move a page, update its navigation entry in `fern/versions/nightly.yml`.

Run the Fern commands from the repository root with Node.js and npm. The commands use the CLI version pinned in `fern/fern.config.json`.

On a fresh checkout, start Docker and generate the API pages before building the local preview.

```sh
npx --yes fern-api@5.202.0 docs md generate --library nemo-rl
```

This reads the Python library source configured in `fern/docs.yml` and writes the generated pages under `fern/api-reference/`. Git ignores this directory, so regenerate it when you need to refresh the API pages.

## Live Building

Start the local Fern server from the repository root. It builds the preview from your working tree and reloads when you save changes.

```sh
npx --yes fern-api@5.202.0 docs dev --port 3000
```

1. Open `http://localhost:3000/nemo/rl/development/documentation` in your browser.
2. In `fern/versions/nightly/pages/documentation.md`, change `## Build the Documentation` to `## Build the Documentation (preview test)` and save.
3. Confirm the new heading appears in the preview. Restore the original heading and save again.

Press Ctrl+C in the terminal to stop the server.

## Check the Fern Documentation

From the repository root, validate the Fern files and report broken links.

```sh
npx --yes fern-api@5.202.0 check --local --broken-links
```

## Sphinx Builds for Older Docs

The older Sphinx site builds from `docs/`. To build Sphinx HTML, run this from the repository root.

```sh
cd docs/
uv run --group docs sphinx-build . _build/html
```

Sphinx writes the resulting HTML to `docs/_build/html` and the generated Python API source files to `docs/apidocs`.

### Checking for Broken Links

To check links in the Sphinx docs, run this from the repository root.

```sh
cd docs/
uv run --group docs sphinx-build --builder linkcheck . _build/linkcheck
```

Read `docs/_build/linkcheck/output.json` for results. Entries with status `broken` identify unreachable links. Comment out `linkcheck_ignore` in `docs/conf.py` to include GitHub links, which the default check skips to avoid rate limits.

### Preview Sphinx Pages

To serve the Sphinx docs locally, run this from the repository root.

```sh
cd docs/
uv run --group docs sphinx-autobuild . _build/html --port 12345 --host 0.0.0.0
```

Open a web browser and go to `http://${HOST_WHERE_SPHINX_COMMAND_RUN}:12345` to view the output.

## Run Tests in Python Docstrings

Use Sphinx to run the Python docstring examples when you change one. Run this from the repository root.

```sh
cd docs/
uv run --group docs sphinx-build -b doctest . _build/doctest
```

## Write Tests in Python Docstrings

Any code in triple backtick blocks with the `{doctest}` directive will be tested. The format follows Python's doctest module syntax, where `>>>` indicates Python input and the following line shows the expected output. Here's an example:

````python
def add(x: int, y: int) -> int:
    """
    Adds two integers together.

    Args:
        x (int): The first integer to add.
        y (int): The second integer to add.

    Returns:
        int: The sum of x and y.

    Examples:
    ```{doctest}
    >>> from nemo_rl.made_up_package import add
    >>> add(1, 2)
    3
    ```

    """
    return x + y
````

## Documentation Version

The three files below control version selection for the older Sphinx site. Update them together when you change its version list.

* docs/versions1.json
* docs/project.json
* docs/conf.py
