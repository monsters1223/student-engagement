import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cmose_training_io as io

TEST_ROOT = (Path(__file__).resolve().parents[1] / 'data/cmose_cache/test_io_tmp').resolve()
assert TEST_ROOT.is_relative_to(Path(__file__).resolve().parents[1])
TEST_ROOT.mkdir(parents=True, exist_ok=True)


class AtomicIOTests(unittest.TestCase):
    def test_transient_permission_error_is_retried_then_replaced(self):
        with tempfile.TemporaryDirectory(dir=TEST_ROOT) as temporary:
            target = Path(temporary) / 'resume.json'
            target.write_text('old', encoding='utf-8')
            replace = Path.replace
            attempts = []
            def flaky(source, destination):
                attempts.append(1)
                if len(attempts) <= 2:
                    raise PermissionError('simulated transient file lock')
                return replace(source, destination)
            with patch.object(Path, 'replace', flaky), patch.object(io.time, 'sleep'):
                io.save_json_atomic(target, {'complete': True})
            self.assertEqual(len(attempts), 3)
            self.assertIn('true', target.read_text(encoding='utf-8'))

    def test_persistent_lock_is_bounded_and_preserves_old_target(self):
        with tempfile.TemporaryDirectory(dir=TEST_ROOT) as temporary:
            target = Path(temporary) / 'resume.json'
            target.write_text('old', encoding='utf-8')
            with patch.object(Path, 'replace', side_effect=PermissionError('persistent')) as replace, patch.object(io.time, 'sleep'):
                with self.assertRaises(PermissionError):
                    io.save_json_atomic(target, {'complete': True})
            self.assertEqual(replace.call_count, 8)
            self.assertEqual(target.read_text(encoding='utf-8'), 'old')


if __name__ == '__main__':
    unittest.main()
