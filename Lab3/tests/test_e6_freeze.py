"""冻结功能必须拒绝变化的源证据和模型快照。"""
import contextlib
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
import run_e6


class FreezeTests(unittest.TestCase):
    def fixture(self, directory):
        root = Path(directory)
        (root/'source.json').write_bytes(b'{"accuracy":0.919}')
        (root/'snapshot.pth').write_bytes(b'frozen checkpoint bytes')
        return root, dict(
            evidence_files=[dict(path='source.json', sha256=run_e6.digest(root/'source.json'))],
            models=[dict(checkpoint='snapshot.pth', checkpoint_sha256=run_e6.digest(root/'snapshot.pth'))])

    def test_verification_preserves_frozen_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root, manifest = self.fixture(directory)
            before = {path.name: path.read_bytes() for path in root.iterdir()}
            with patch.object(run_e6, 'ROOT', root), contextlib.redirect_stdout(io.StringIO()):
                run_e6.verify_frozen(manifest)
            self.assertEqual(before, {path.name: path.read_bytes() for path in root.iterdir()})

    def test_changed_source_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root, manifest = self.fixture(directory)
            (root/'source.json').write_bytes(b'{"accuracy":0.999}')
            with patch.object(run_e6, 'ROOT', root), self.assertRaisesRegex(ValueError, 'evidence changed'):
                run_e6.verify_frozen(manifest)

    def test_changed_snapshot_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root, manifest = self.fixture(directory)
            (root/'snapshot.pth').write_bytes(b'replaced checkpoint')
            with patch.object(run_e6, 'ROOT', root), self.assertRaisesRegex(ValueError, 'checkpoint changed'):
                run_e6.verify_frozen(manifest)


if __name__ == '__main__':
    unittest.main()
