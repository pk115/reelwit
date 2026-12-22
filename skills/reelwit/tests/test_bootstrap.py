"""First-use behavior with temporary paths, fake downloads and no network."""

import os
import sys
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import rw_runtime as rt
import rw_sam
import local_llm


class FirstUse(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        overrides = patch.dict(os.environ, REELWIT_HOME=tmp.name, REELWIT_OFFLINE="0")
        overrides.start()
        self.addCleanup(overrides.stop)

    def test_concurrent_readers_share_completed_setup(self):
        calls = []
        start = threading.Barrier(2)

        def prepare(folder):
            path = folder / "v411-test"
            calls.append(path)
            path.mkdir()
            time.sleep(0.1)
            (path / "ready").touch()
            return path

        def read():
            start.wait(timeout=10)
            return rt.cached("demo", prepare, lambda d: (d / "ready").is_file())

        with ThreadPoolExecutor(2) as pool:
            a, b = [pool.submit(read) for _ in range(2)]
            self.assertEqual(a.result(), b.result())
        self.assertEqual(len(calls), 1)

    def test_no_publish_on_failure(self):
        with self.assertRaises(RuntimeError):
            rt.cached("demo", lambda d: d, lambda d: False)
        self.assertFalse(list(self.root.rglob("ready.json")))

    def test_no_install_when_offline(self):
        with patch.dict(os.environ, REELWIT_OFFLINE="1"):
            with self.assertRaisesRegex(RuntimeError, "OFFLINE"):
                rt.cached(
                    "demo", lambda d: self.fail("download attempted"), lambda d: False
                )

    def test_speech_cannot_change_system_python(self):
        with self.assertRaises(RuntimeError):
            rt.ensure_speech(self.root)

    def test_sam_digest_rejects_wrong_file(self):
        import io

        with patch.object(rw_sam, "urlopen", return_value=io.BytesIO(b"wrong model")):
            with self.assertRaisesRegex(RuntimeError, "SHA-256"):
                rw_sam.download("unused", self.root / "model", "0" * 64)

    def test_custom_sam_is_not_replaced(self):
        with patch.dict(os.environ, REELWIT_SAM=str(self.root)), patch.object(
            rw_sam, "provision"
        ) as fetch:
            with self.assertRaisesRegex(RuntimeError, "REELWIT_SAM"):
                rw_sam.runtime("cpu")
            fetch.assert_not_called()

    def test_story_is_optional(self):
        with patch.object(local_llm.requests, "Session") as session:
            reply = session.return_value.__enter__.return_value.get.return_value
            reply.status_code = 200
            reply.json.return_value = {"models": [{"name": "example:latest"}]}
            self.assertTrue(local_llm.available("example"))
            self.assertFalse(local_llm.available("missing"))
            reply.status_code = 503
            self.assertFalse(local_llm.available("example"))
