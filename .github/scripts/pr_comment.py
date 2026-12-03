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

"""Post an untrusted submodule report from the expected PR workflow as plain data."""

import io
import json
import os
import stat
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile

MAX_ARCHIVE_BYTES = 1024 * 1024
MAX_COMMENT_BYTES = 60_000
PRODUCER_WORKFLOW = "automodel-submodule-checks.yml"


def read_comment(data: bytes) -> str:
    """Read one bounded regular comment.txt member without extracting any paths."""
    if len(data) > MAX_ARCHIVE_BYTES:
        raise ValueError("Comment archive exceeds the size limit")
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        members = archive.infolist()
        if len(members) != 1 or members[0].filename != "comment.txt":
            raise ValueError("Comment artifact must contain only comment.txt")
        member = members[0]
        mode = stat.S_IFMT(member.external_attr >> 16)
        if member.is_dir() or mode not in (0, stat.S_IFREG) or member.flag_bits & 1:
            raise ValueError(
                "Comment artifact member must be an unencrypted regular file"
            )
        if member.file_size > MAX_COMMENT_BYTES:
            raise ValueError("Comment exceeds the size limit")
        with archive.open(member) as stream:
            content = stream.read(MAX_COMMENT_BYTES + 1)
        if not content or len(content) > MAX_COMMENT_BYTES:
            raise ValueError("Comment must be nonempty and within the size limit")
        return content.decode("utf-8")


def is_expected_run(run: dict, *, workflow_id: int, pr: dict, head_sha: str) -> bool:
    """Match the producer, event, PR head repository, branch and exact commit."""
    if (
        run["workflow_id"] != workflow_id
        or run["path"] != f".github/workflows/{PRODUCER_WORKFLOW}"
        or run["event"] != "pull_request"
        or run["head_sha"] != head_sha
        or run["head_branch"] != pr["head"]["ref"]
        or run["head_repository"]["id"] != pr["head"]["repo"]["id"]
    ):
        return False
    # GitHub omits pull_requests for some fork runs; the head identity still binds them.
    associations = run["pull_requests"]
    return not associations or any(
        item["number"] == pr["number"] for item in associations
    )


class GitHub:
    def __init__(self, *, repo: str, token: str) -> None:
        self.base = f"https://api.github.com/repos/{repo}"
        self.token = token
        self.opener = urllib.request.build_opener(NoRedirect())

    def call(self, method: str, path: str, body: dict | None = None) -> dict | None:
        request = self.request(path, method=method, body=body)
        with self.opener.open(request, timeout=30) as response:
            data = response.read()
        return json.loads(data) if data else None

    def request(
        self, path: str, *, method: str, body: dict | None = None
    ) -> urllib.request.Request:
        return urllib.request.Request(
            self.base + path,
            method=method,
            data=json.dumps(body).encode() if body is not None else None,
            headers={
                "Authorization": f"Bearer {self.token}",
                "Accept": "application/vnd.github+json",
                "X-GitHub-Api-Version": "2026-03-10",
            },
        )

    def pages(self, path: str, key: str) -> list:
        results = []
        page = 1
        while True:
            separator = "&" if "?" in path else "?"
            data = self.call("GET", f"{path}{separator}per_page=100&page={page}")[key]
            results.extend(data)
            if len(data) < 100:
                return results
            page += 1

    def download(self, artifact_id: int) -> bytes:
        request = self.request(f"/actions/artifacts/{artifact_id}/zip", method="GET")
        try:
            response = self.opener.open(request, timeout=30)
        except urllib.error.HTTPError as error:
            if error.code != 302:
                raise
            location = error.headers["Location"]
            error.close()
            if urllib.parse.urlsplit(location).scheme != "https":
                raise ValueError("Artifact download must use HTTPS")
            # Signed blob URLs must not receive the API Authorization header.
            response = urllib.request.urlopen(location, timeout=30)
        with response:
            data = response.read(MAX_ARCHIVE_BYTES + 1)
        if len(data) > MAX_ARCHIVE_BYTES:
            raise ValueError("Comment archive exceeds the size limit")
        return data


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: object,
        code: int,
        msg: str,
        headers: object,
        newurl: str,
    ) -> None:
        return None


def post_comment(
    github: GitHub,
    *,
    pr_number: int,
    head_sha: str,
    artifact_name: str,
    max_retries: int,
    sleep_duration: int,
) -> None:
    """Wait for the expected report and publish it only for the current PR head."""
    pr = github.call("GET", f"/pulls/{pr_number}")
    if pr["state"] != "open" or pr["head"]["sha"] != head_sha:
        print("PR is closed or this event is stale; skipping comment.")
        return
    workflow = github.call("GET", f"/actions/workflows/{PRODUCER_WORKFLOW}")
    if workflow["path"] != f".github/workflows/{PRODUCER_WORKFLOW}":
        raise ValueError("Unexpected producer workflow path")
    for attempt in range(max_retries):
        runs = github.pages(
            f"/actions/workflows/{workflow['id']}/runs?event=pull_request&head_sha={head_sha}",
            "workflow_runs",
        )
        for run in runs:
            if not is_expected_run(
                run, workflow_id=workflow["id"], pr=pr, head_sha=head_sha
            ):
                continue
            if run["status"] != "completed":
                continue
            artifacts = github.pages(
                f"/actions/runs/{run['id']}/artifacts", "artifacts"
            )
            matches = [
                item
                for item in artifacts
                if item["name"] == artifact_name and not item["expired"]
            ]
            if len(matches) > 1:
                raise ValueError("Multiple matching comment artifacts")
            if not matches:
                print(
                    "Producer completed without a comment artifact; skipping comment."
                )
                return
            artifact = matches[0]
            if artifact["size_in_bytes"] > MAX_ARCHIVE_BYTES:
                raise ValueError("Comment archive exceeds the size limit")
            comment = read_comment(github.download(artifact["id"]))
            current = github.call("GET", f"/pulls/{pr_number}")
            if current["state"] != "open" or current["head"]["sha"] != head_sha:
                print("PR changed while waiting; skipping stale comment.")
                return
            github.call("POST", f"/issues/{pr_number}/comments", {"body": comment})
            return
        if attempt + 1 < max_retries:
            time.sleep(sleep_duration)
    print("No completed producer report found; skipping comment.")


def main() -> None:
    pr_number = int(os.environ["PR_NUMBER"])
    head_sha = os.environ["HEAD_SHA"]
    if (
        pr_number <= 0
        or len(head_sha) != 40
        or any(c not in "0123456789abcdef" for c in head_sha)
    ):
        raise ValueError("Invalid PR number or head SHA")
    retries = int(os.environ["MAX_RETRIES"])
    delay = int(os.environ["SLEEP_DURATION"])
    if not 1 <= retries <= 60 or not 0 <= delay <= 60:
        raise ValueError("Invalid polling limits")
    post_comment(
        GitHub(repo=os.environ["GITHUB_REPOSITORY"], token=os.environ["GITHUB_TOKEN"]),
        pr_number=pr_number,
        head_sha=head_sha,
        artifact_name=os.environ["ARTIFACT_NAME"],
        max_retries=retries,
        sleep_duration=delay,
    )


if __name__ == "__main__":
    main()
