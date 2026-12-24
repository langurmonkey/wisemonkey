"""Tests for agent/tokens.py: announcing a tiktoken encoding download.

tiktoken caches its encodings under the system temp directory, so a reboot
wipes them and the next start-up re-downloads a few MB with no output at all.
`notice_downloads()` wraps `tiktoken.load.read_file` so that fetch says so.
"""

import contextlib
import io
import unittest
from unittest.mock import patch

from agent import tokens


class TestDownloadNotice(unittest.TestCase):
    def setUp(self) -> None:
        import tiktoken.load as tl

        self.tl = tl
        self.original = tl.read_file
        tokens._downloads_noticed = False

        def fake(blobpath: str) -> bytes:
            return b"x" * 2_000_000

        setattr(tl, "read_file", fake)

        # `notice_downloads` fetches URLs itself, so stubbing `read_file` is
        # not enough: without this the test hits the real network.
        class _FakeResponse:
            content = b"x" * 2_000_000

            def raise_for_status(self) -> None:
                pass

        requests_get = patch("requests.get", return_value=_FakeResponse())
        requests_get.start()
        self.addCleanup(requests_get.stop)
        self.addCleanup(self._restore)

    def _restore(self) -> None:
        setattr(self.tl, "read_file", self.original)
        tokens._downloads_noticed = False

    def _read(self, path: str) -> tuple[bytes, str]:
        """Call the installed read_file with stderr captured."""
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            data = self.tl.read_file(path)
        return data, err.getvalue()

    def test_a_url_blob_is_announced_before_and_after(self):
        tokens.notice_downloads()
        url = "https://openaipublic.blob.core.windows.net/encodings/o200k_base.tiktoken"
        _, err = self._read(url)
        self.assertIn("Fetching tiktoken encoding 'o200k_base'", err)
        self.assertIn("got 'o200k_base'", err)
        self.assertIn("2.0 MB", err)

    def test_a_local_blob_is_not_announced(self):
        tokens.notice_downloads()
        _, err = self._read("/some/local/file.tiktoken")
        self.assertEqual(err, "")

    def test_the_hook_is_installed_once(self):
        tokens.notice_downloads()
        installed = self.tl.read_file
        tokens.notice_downloads()
        self.assertIs(self.tl.read_file, installed)

    def test_the_notice_goes_to_stderr_not_stdout(self):
        tokens.notice_downloads()
        out = io.StringIO()
        err = io.StringIO()
        with contextlib.redirect_stderr(err), contextlib.redirect_stdout(out):
            self.tl.read_file("https://example.invalid/x.tiktoken")
        self.assertEqual(out.getvalue(), "")
        self.assertIn("Fetching", err.getvalue())


if __name__ == "__main__":
    unittest.main()
