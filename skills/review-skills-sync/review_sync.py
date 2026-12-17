#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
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
"""Helpers for the review-skills-sync skill.

  where                               print the local skills folder and the memory folder in use
  guess-base <repo>                   upstream commit the local copy most likely came from
  plan  <repo> <base-sha> <out-dir>   three-way compare local review skills vs upstream
  scrub <path> [<path> ...]           find internal identifiers that must not go upstream
  missing <repo> [--accept]           upstream lines absent from local, minus ones recorded as not taken

Settings (environment):
  REVIEW_SKILLS_DIR   local folder holding review-pr-team/ etc. Found automatically when unset.
  REVIEW_MEMORY_DIR   local review lessons and sync state (default ~/.claude/review-memory/RL,
                      the folder /review-pr-team reads).
"""

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

# Files a pull copies from origin/main byte for byte and a push never offers (see SKILL.md).
UPSTREAM_OWNED = {
    "review-pr-team/REVISION",
    "review-pr-team/self-review-policy.json",
    "review-pr-team/scripts/review_identity.py",
}
SKILLS = [
    "review-pr-team",
    "review-pr-team-with-html",
    "review-pr-team-verify-followup",
    "pr-html-concise-public",
    "review-skills-sync",
]
# Upstream moved the skills in #4875; older base SHAs use the old folder.
UPSTREAM_DIRS = ["skills", ".agents/contributor-skills"]
# Usual places a local skills folder lives, after REVIEW_SKILLS_DIR and chezmoi.
CANDIDATES = ["~/.agents/skills", "~/.claude/skills", "~/.codex/skills"]
MEMORY_DIR = Path(
    os.environ.get("REVIEW_MEMORY_DIR", "~/.claude/review-memory/RL")
).expanduser()


def _chezmoi_root():
    """The target folder chezmoi manages review-pr-team/SKILL.md in, if any."""
    if not shutil.which("chezmoi"):
        return None
    try:
        out = subprocess.run(
            ["chezmoi", "managed", "--path-style=absolute", "--include=files"],
            capture_output=True,
            text=True,
            timeout=20,
        ).stdout
    except (OSError, subprocess.TimeoutExpired):
        return None
    for line in out.splitlines():
        if line.endswith("/review-pr-team/SKILL.md"):
            return Path(line).parent.parent
    return None


def find_local_root():
    """Return (folder, how it was found), or (None, reason) when nothing was found."""
    env = os.environ.get("REVIEW_SKILLS_DIR")
    if env:
        p = Path(env).expanduser()
        if not p.is_dir():
            return None, f"REVIEW_SKILLS_DIR={env} is not a folder"
        return p.resolve(), "REVIEW_SKILLS_DIR"
    root = _chezmoi_root()
    if root:
        return root.resolve(), "chezmoi"
    for c in CANDIDATES:
        p = Path(c).expanduser()
        if (p / "review-pr-team" / "SKILL.md").is_file():
            return p.resolve(), f"found at {c}"
    return (
        None,
        "no local review-pr-team/SKILL.md found; ask the user where it is, then set REVIEW_SKILLS_DIR",
    )


LOCAL_ROOT = None  # set in main()


def guess_base(repo):
    """The commit on origin/main that set the local REVISION: the oldest commit with that value.

    Older is safer than newer: a too-new base would make upstream changes the local copy never
    got look like local deletions, and keep the stale local text.
    """
    rev_file = LOCAL_ROOT / "review-pr-team" / "REVISION"
    if not rev_file.is_file():
        print(
            "no local REVISION; ask the user which upstream commit their copy came from"
        )
        return 1
    want = rev_file.read_text().strip()
    path = "skills/review-pr-team/REVISION"
    shas = git(
        repo, "log", "--format=%H", "--reverse", "origin/main", "--", path
    ).split()
    for sha in shas:
        if git(repo, "show", f"{sha}:{path}", check=False).strip() == want:
            print(f"{sha}  (first origin/main commit with REVISION {want})")
            return 0
    print(f"no origin/main commit has REVISION {want}; ask the user")
    return 1


def git(repo, *args, check=True):
    return subprocess.run(
        ["git", "-C", str(repo), *args], capture_output=True, text=True, check=check
    ).stdout


def tree_files(repo, sha, skill):
    """Return {rel_path: content} for a skill at a commit."""
    for d in UPSTREAM_DIRS:
        prefix = f"{d}/{skill}/"
        names = git(
            repo, "ls-tree", "-r", "--name-only", sha, prefix, check=False
        ).split()
        if names:
            out = {}
            for n in names:
                blob = subprocess.run(
                    ["git", "-C", str(repo), "show", f"{sha}:{n}"], capture_output=True
                )
                out[n[len(prefix) :]] = blob.stdout.decode("utf-8", "replace")
            return out
    return {}


def _walk(root):
    """Files under root, minus OS and Python cache files."""
    return [
        p
        for p in root.rglob("*")
        if p.is_file()
        and p.name != ".DS_Store"
        and "__pycache__" not in p.parts
        and p.suffix != ".pyc"
    ]


def local_files(skill):
    root = LOCAL_ROOT / skill
    if not root.exists():
        return {}
    return {
        str(p.relative_to(root)): p.read_text(errors="replace") for p in _walk(root)
    }


def merge(local, base, upstream, tmp):
    paths = []
    for name, text in (("local", local), ("base", base), ("upstream", upstream)):
        p = tmp / name
        p.write_text(text)
        paths.append(str(p))
    r = subprocess.run(
        [
            "git",
            "merge-file",
            "-p",
            "-L",
            "local",
            "-L",
            "base",
            "-L",
            "upstream",
            *paths,
        ],
        capture_output=True,
        text=True,
    )
    return r.stdout, r.returncode  # returncode = number of conflicts


def plan(repo, base, out):
    repo, out = Path(repo), Path(out)
    # An unknown base makes every file look changed on both sides; stop instead.
    if not git(
        repo, "rev-parse", "--verify", "--quiet", f"{base}^{{commit}}", check=False
    ).strip():
        sys.exit(
            f"base {base!r} is not a commit in {repo}; check .last-sync or run git fetch"
        )
    head = git(repo, "rev-parse", "origin/main").strip()
    (out / "merged").mkdir(parents=True, exist_ok=True)
    tmp = out / ".tmp"
    tmp.mkdir(exist_ok=True)
    rows = []
    for skill in SKILLS:
        b = tree_files(repo, base, skill)
        u = tree_files(repo, head, skill)
        l = local_files(skill)
        for rel in sorted(set(b) | set(u) | set(l)):
            lb, bb, ub = l.get(rel), b.get(rel), u.get(rel)
            key = f"{skill}/{rel}"
            if lb == ub:
                continue  # same on both sides
            if key in UPSTREAM_OWNED:
                bucket = "upstream-owned"
            elif lb == bb:
                bucket = "upstream-deleted" if ub is None else "upstream-only"
            elif ub == bb:
                bucket = "local-deleted" if lb is None else "local-only"
            elif lb is None:
                bucket = "BOTH: deleted locally, changed upstream"
            elif ub is None:
                bucket = "BOTH: changed locally, deleted upstream"
            else:
                merged, conflicts = merge(lb, bb or "", ub, tmp)
                dest = out / "merged" / key
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_text(merged)
                bucket = (
                    f"BOTH: {conflicts} conflict(s)"
                    if conflicts
                    else "BOTH: clean merge"
                )
            rows.append((bucket, key))
    print(f"base {base[:10]}  upstream origin/main {head[:10]}")
    print("Renames show up as one deleted + one added path; pair them by name/content.")
    for bucket, key in sorted(rows):
        print(f"{bucket:45s} {key}")
    print(f"\nMerged files for BOTH rows: {out / 'merged'}")


# Identifiers that must not go upstream. Each entry: (label, regex). Matches are reported, never
# auto-fixed. This file is public, so it matches by shape and never names an internal thing.
# Anything a shape cannot catch (a cluster name, an internal site) is caught by reading every line.
LEAKS = [
    ("internal host", r"\b[\w.-]+\.nvidia\.com\b"),
    # The last label must not be a file extension, so `a.test.py:12` is not a host.
    (
        "host:port",
        r"\b[\w-]+\.[\w-]+(\.[\w-]+)*\.(?!(py|pyi|md|sh|txt|json|ya?ml|toml|cfg|ini|rst|html?|css|jsx?|tsx?|cu|cuh|cpp|cc|hpp|log|sub)\b)[a-z]{2,}:\d{2,5}\b",
    ),
    ("GitLab MR reference", r"\b[\w.-]+(/[\w.-]+)+ ?!\d+"),
    ("GitLab MR number", r"(?<![\w!])!\d{2,5}\b"),
    ("GitLab MR URL", r"/-/merge_requests/"),
    ("slack user id", r"<@U[A-Z0-9]{6,}"),
    ("home path", r"/(Users|home)/[a-z][\w.-]+"),
    ("email", r"\b[\w.+-]+@(?!example\.)[a-z][\w-]*(\.[a-z][\w-]*)*\.[a-z]{2,}\b"),
]
# Usernames that name no person (containers, CI runners).
GENERIC_USERS = {"root", "ubuntu", "runner", "admin", "user", "nobody"}


def _personal_handles():
    """The running user's own names: $USER, the git email's local part, the gh login."""
    names = {os.environ.get("USER", "")}
    email = subprocess.run(
        ["git", "config", "user.email"], capture_output=True, text=True
    ).stdout
    names.add(email.strip().split("@")[0])
    if shutil.which("gh"):
        try:
            names.add(
                subprocess.run(
                    ["gh", "api", "user", "--jq", ".login"],
                    capture_output=True,
                    text=True,
                    timeout=20,
                ).stdout.strip()
            )
        except (OSError, subprocess.TimeoutExpired):
            pass
    return sorted(n for n in names if len(n) >= 3 and n not in GENERIC_USERS)


def leak_patterns():
    # The running user's own home, wherever it is (/localhome/..., /lustre/...).
    home = (
        [("home path", re.escape(str(Path.home())))]
        if len(Path.home().parts) > 2
        else []
    )
    return (
        list(LEAKS)
        + home
        + [("personal handle", rf"\b{re.escape(n)}\b") for n in _personal_handles()]
    )


# Public NVIDIA hosts that are fine to reference.
ALLOW = re.compile(
    r"\b(docs|developer|forums\.developer|catalog\.ngc|ngc|build|research|blogs)\.nvidia\.com\b",
    re.I,
)


def scrub(paths):
    hits = 0
    files = []
    pats = leak_patterns()
    missing_paths = [p for p in paths if not Path(p).exists()]
    if missing_paths:
        print("no such file: " + ", ".join(missing_paths))
        return 2
    for p in map(Path, paths):
        files += _walk(p) if p.is_dir() else [p]
    for f in files:
        for i, line in enumerate(f.read_text(errors="replace").splitlines(), 1):
            seen = set()
            for label, pat in pats:
                for m in re.finditer(pat, line, re.I):
                    if label == "internal host" and ALLOW.fullmatch(m.group(0)):
                        continue
                    # A handle in a public GitHub Pages URL or repo path is a public link, not a leak.
                    if label == "personal handle" and any(
                        u.start() <= m.start() < u.end()
                        for u in re.finditer(
                            r"https?://[\w.-]*github\.(io|com)/\S*|[\w.-]+\.github\.io/\S*"
                            r"|gh repo fork \S+|`?[\w-]+/gh-pages-poc`?",
                            line,
                        )
                    ):
                        continue
                    # A placeholder project (`<project>/-/merge_requests/`) and this file's pattern list are fine.
                    if label == "GitLab MR URL" and (
                        re.search(r"(<[\w-]+>|\$\{?[A-Z_]+\}?)$", line[: m.start()])
                        or '("GitLab MR URL"' in line
                    ):
                        continue
                    if m.span() in seen:
                        continue
                    seen.add(m.span())
                    hits += 1
                    print(f"{f}:{i}: [{label}] {m.group(0)}")
    print(f"{hits} hit(s)" if hits else "CLEAN")
    return 1 if hits else 0


NOT_TAKEN = MEMORY_DIR / ".not-taken.txt"


def _lines(text):
    return {l.strip() for l in text.splitlines() if l.strip()}


def missing(repo, accept=False):
    """Print upstream lines (per file) that local lacks and that are not recorded as not taken.

    Line-level and order-blind on purpose: it answers "did any upstream rule get lost", not
    "are the files equal". --accept records every line it prints as a deliberate local choice.
    """
    head = git(repo, "rev-parse", "origin/main").strip()
    known = set()
    if NOT_TAKEN.exists():
        known = {
            tuple(l.split("\t", 1))
            for l in NOT_TAKEN.read_text().splitlines()
            if "\t" in l
        }
    new = []
    for skill in SKILLS:
        u = tree_files(repo, head, skill)
        l = local_files(skill)
        for rel, text in sorted(u.items()):
            key = f"{skill}/{rel}"
            if rel not in l:
                # "*" stands for the whole file, so --accept can record a file left out on purpose.
                if (key, "*") not in known:
                    new.append((key, "*"))
                continue
            gone = sorted(
                _lines(text) - _lines(l[rel]) - {t for f, t in known if f == key}
            )
            for line in gone:
                new.append((key, line))
    for key, line in new:
        print(f"MISSING FILE  {key}" if line == "*" else f"{key}: {line[:160]}")
    print(
        f"{len(new)} new missing line(s) vs origin/main {head[:10]}"
        if new
        else "NONE MISSING"
    )
    if accept and new:
        NOT_TAKEN.parent.mkdir(parents=True, exist_ok=True)
        with NOT_TAKEN.open("a") as fh:
            fh.writelines(f"{k}\t{t}\n" for k, t in new)
        print(f"recorded {len(new)} line(s) in {NOT_TAKEN}")
    return 1 if new and not accept else 0


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] in ("where", "guess-base", "plan", "missing"):
        LOCAL_ROOT, how = find_local_root()
        if LOCAL_ROOT is None:
            sys.exit(how)
    if len(sys.argv) == 2 and sys.argv[1] == "where":
        print(f"skills  {LOCAL_ROOT}  ({how})")
        print(
            f"memory  {MEMORY_DIR}  ({'REVIEW_MEMORY_DIR' if 'REVIEW_MEMORY_DIR' in os.environ else 'default'})"
        )
    elif len(sys.argv) == 3 and sys.argv[1] == "guess-base":
        sys.exit(guess_base(sys.argv[2]))
    elif len(sys.argv) >= 2 and sys.argv[1] == "plan" and len(sys.argv) == 5:
        plan(*sys.argv[2:])
    elif (
        len(sys.argv) >= 3
        and sys.argv[1] == "missing"
        and sys.argv[3:] in ([], ["--accept"])
    ):
        sys.exit(missing(sys.argv[2], accept=sys.argv[3:] == ["--accept"]))
    elif len(sys.argv) >= 3 and sys.argv[1] == "scrub":
        sys.exit(scrub(sys.argv[2:]))
    else:
        sys.exit(__doc__)
