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

import copy
import importlib.util
import io
import stat
import unittest
import urllib.error
import zipfile
from pathlib import Path
from unittest.mock import Mock, patch

SCRIPT = Path(__file__).parents[2] / ".github/scripts/pr_comment.py"
SPEC = importlib.util.spec_from_file_location("pr_comment", SCRIPT)
pr_comment = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(pr_comment)


def archive(
    entries: list[tuple[str, bytes]], *, mode: int = stat.S_IFREG | 0o644
) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as output:
        for name, content in entries:
            info = zipfile.ZipInfo(name)
            info.create_system = 3
            info.external_attr = mode << 16
            output.writestr(info, content, compress_type=zipfile.ZIP_DEFLATED)
    return buffer.getvalue()


class ReadCommentTest(unittest.TestCase):
    def test_regular_text_is_returned_unchanged(self) -> None:
        text = "report\nEOF\nANOTHER_OUTPUT=still data\n🟢"
        self.assertEqual(
            pr_comment.read_comment(archive([("comment.txt", text.encode())])), text
        )

    def test_implicit_regular_file_is_supported(self) -> None:
        self.assertEqual(
            pr_comment.read_comment(archive([("comment.txt", b"report")], mode=0o600)),
            "report",
        )

    def test_symlink_is_rejected_instead_of_reading_external_file(self) -> None:
        data = archive([("comment.txt", b"/etc/passwd")], mode=stat.S_IFLNK | 0o777)
        with self.assertRaisesRegex(ValueError, "regular file"):
            pr_comment.read_comment(data)

    def test_unexpected_paths_and_members_are_rejected(self) -> None:
        cases = [
            [],
            [("../comment.txt", b"x")],
            [("/comment.txt", b"x")],
            [("nested/comment.txt", b"x")],
            [("other.txt", b"x")],
            [("comment.txt", b"x"), ("extra.txt", b"x")],
            [("comment.txt", b"x"), ("comment.txt", b"y")],
        ]
        for entries in cases:
            with self.subTest(entries=entries), self.assertRaises(ValueError):
                pr_comment.read_comment(archive(entries))

    def test_non_regular_types_and_empty_files_are_rejected(self) -> None:
        for mode in [stat.S_IFDIR | 0o755, stat.S_IFIFO | 0o644]:
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                pr_comment.read_comment(archive([("comment.txt", b"x")], mode=mode))
        with self.assertRaises(ValueError):
            pr_comment.read_comment(archive([("comment.txt", b"")]))

    def test_oversized_comment_and_archive_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "size limit"):
            pr_comment.read_comment(
                archive([("comment.txt", b"x" * (pr_comment.MAX_COMMENT_BYTES + 1))])
            )
        with self.assertRaisesRegex(ValueError, "size limit"):
            pr_comment.read_comment(b"x" * (pr_comment.MAX_ARCHIVE_BYTES + 1))

    def test_invalid_zip_and_utf8_fail(self) -> None:
        with self.assertRaises(zipfile.BadZipFile):
            pr_comment.read_comment(b"not a zip")
        with self.assertRaises(UnicodeDecodeError):
            pr_comment.read_comment(archive([("comment.txt", b"\xff")]))


class ProducerTest(unittest.TestCase):
    def setUp(self) -> None:
        self.pr = {
            "number": 17,
            "state": "open",
            "head": {"sha": "a" * 40, "ref": "fork-branch", "repo": {"id": 22}},
        }
        self.run = {
            "id": 100,
            "workflow_id": 42,
            "path": ".github/workflows/automodel-submodule-checks.yml",
            "event": "pull_request",
            "head_sha": "a" * 40,
            "head_branch": "fork-branch",
            "head_repository": {"id": 22},
            "pull_requests": [],
            "status": "completed",
            "conclusion": "failure",
        }
        self.artifact = {
            "id": 200,
            "name": "submodule-check",
            "expired": False,
            "size_in_bytes": 100,
        }
        self.github = Mock(spec=pr_comment.GitHub)
        self.github.call.side_effect = [
            self.pr,
            {"id": 42, "path": self.run["path"]},
            self.pr,
            {},
        ]
        self.github.pages.side_effect = [[self.run], [self.artifact]]
        self.github.download.return_value = archive(
            [("comment.txt", b"negative report\nEOF\nnot-an-output=x")]
        )

    def post(self) -> None:
        pr_comment.post_comment(
            self.github,
            pr_number=17,
            head_sha="a" * 40,
            artifact_name="submodule-check",
            max_retries=1,
            sleep_duration=0,
        )

    def test_failed_producer_and_empty_fork_association_are_supported(self) -> None:
        self.post()
        self.github.call.assert_called_with(
            "POST",
            "/issues/17/comments",
            {"body": "negative report\nEOF\nnot-an-output=x"},
        )

    def test_wrong_provenance_never_downloads_or_posts(self) -> None:
        changes = [
            {"workflow_id": 43},
            {"path": ".github/workflows/attacker.yml"},
            {"event": "push"},
            {"head_sha": "b" * 40},
            {"head_branch": "other"},
            {"head_repository": {"id": 99}},
            {"pull_requests": [{"number": 18}]},
            {"status": "in_progress"},
        ]
        for changed in changes:
            with self.subTest(changed=changed):
                run = dict(self.run, **changed)
                self.github.reset_mock()
                self.github.call.side_effect = [
                    self.pr,
                    {"id": 42, "path": self.run["path"]},
                ]
                self.github.pages.side_effect = [[run]]
                self.post()
                self.github.download.assert_not_called()
                self.assertFalse(
                    any(
                        call.args[0] == "POST"
                        for call in self.github.call.call_args_list
                    )
                )

    def test_stale_event_does_not_poll(self) -> None:
        current = copy.deepcopy(self.pr)
        current["head"]["sha"] = "b" * 40
        self.github.call.side_effect = [current]
        self.post()
        self.github.pages.assert_not_called()

    def test_head_change_during_download_prevents_comment(self) -> None:
        current = copy.deepcopy(self.pr)
        current["head"]["sha"] = "b" * 40
        self.github.call.side_effect = [
            self.pr,
            {"id": 42, "path": self.run["path"]},
            current,
        ]
        self.post()
        self.assertFalse(
            any(call.args[0] == "POST" for call in self.github.call.call_args_list)
        )

    def test_missing_artifact_is_expected_no_change_skip(self) -> None:
        self.github.pages.side_effect = [[self.run], []]
        self.post()
        self.github.download.assert_not_called()

    def test_oversized_duplicate_or_malformed_artifact_is_rejected(self) -> None:
        for artifacts in [
            [dict(self.artifact, size_in_bytes=pr_comment.MAX_ARCHIVE_BYTES + 1)],
            [self.artifact, dict(self.artifact, id=201)],
        ]:
            with self.subTest(artifacts=artifacts):
                self.github.call.side_effect = [
                    self.pr,
                    {"id": 42, "path": self.run["path"]},
                ]
                self.github.pages.side_effect = [[self.run], artifacts]
                with self.assertRaises(ValueError):
                    self.post()
        self.github.call.side_effect = [self.pr, {"id": 42, "path": self.run["path"]}]
        self.github.pages.side_effect = [[self.run], [self.artifact]]
        self.github.download.return_value = b"malformed"
        with self.assertRaises(zipfile.BadZipFile):
            self.post()

    def test_api_failure_is_not_swallowed(self) -> None:
        self.github.call.side_effect = urllib.error.HTTPError(
            "https://api.github.com", 403, "Forbidden", {}, None
        )
        with self.assertRaises(urllib.error.HTTPError):
            self.post()


class DownloadTest(unittest.TestCase):
    def test_download_rejects_insecure_redirect_and_oversized_response(self) -> None:
        client = pr_comment.GitHub(repo="owner/repo", token="synthetic-token")
        client.opener = Mock()
        client.opener.open.side_effect = urllib.error.HTTPError(
            "https://api.github.com",
            302,
            "Found",
            {"Location": "http://blob.example.invalid/report"},
            None,
        )
        with patch.object(pr_comment.urllib.request, "urlopen") as download:
            with self.assertRaisesRegex(ValueError, "HTTPS"):
                client.download(200)
            download.assert_not_called()
        response = Mock()
        response.__enter__ = Mock(return_value=response)
        response.__exit__ = Mock(return_value=False)
        response.read.return_value = b"x" * (pr_comment.MAX_ARCHIVE_BYTES + 1)
        client.opener.open.side_effect = None
        client.opener.open.return_value = response
        with self.assertRaisesRegex(ValueError, "size limit"):
            client.download(200)

    def test_signed_blob_download_does_not_receive_api_authorization(self) -> None:
        client = pr_comment.GitHub(repo="owner/repo", token="synthetic-token")
        redirect = urllib.error.HTTPError(
            "https://api.github.com",
            302,
            "Found",
            {"Location": "https://blob.example.invalid/report"},
            None,
        )
        client.opener = Mock()
        client.opener.open.side_effect = redirect
        response = Mock()
        response.__enter__ = Mock(return_value=response)
        response.__exit__ = Mock(return_value=False)
        response.read.return_value = b"zip bytes"
        with patch.object(
            pr_comment.urllib.request, "urlopen", return_value=response
        ) as download:
            self.assertEqual(client.download(200), b"zip bytes")
        request = client.opener.open.call_args.args[0]
        self.assertEqual(request.get_header("Authorization"), "Bearer synthetic-token")
        download.assert_called_once_with(
            "https://blob.example.invalid/report", timeout=30
        )


if __name__ == "__main__":
    unittest.main()
