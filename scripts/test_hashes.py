"""Regression checks: python -B scripts/test_hashes.py."""
import hashlib
from pathlib import Path
import tempfile
import unittest

from lab import digest


class HashTests(unittest.TestCase):
    def test_json_newlines_match_existing_crlf_lock(self):
        lf = b'{\n  "value": 1\n}'
        crlf = lf.replace(b"\n", b"\r\n")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "config.json"
            for data in (lf, crlf):
                path.write_bytes(data)
                self.assertEqual(digest(path), hashlib.sha256(crlf).hexdigest())

    def test_json_content_change_is_detected(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "config.json"
            path.write_bytes(b'{\n  "value": 1\n}')
            locked = digest(path)
            path.write_bytes(b'{\n  "value": 2\n}')
            self.assertNotEqual(digest(path), locked)

    def test_binary_hash_is_byte_exact(self):
        with tempfile.TemporaryDirectory() as folder:
            for suffix in (".jpg", ".pt"):
                path = Path(folder) / ("sample" + suffix)
                data = b"\x00\xff\r\n\n"
                path.write_bytes(data)
                self.assertEqual(digest(path), hashlib.sha256(data).hexdigest())
                path.write_bytes(data.replace(b"\r\n", b"\n"))
                self.assertNotEqual(digest(path), hashlib.sha256(data).hexdigest())


if __name__ == "__main__":
    unittest.main()
