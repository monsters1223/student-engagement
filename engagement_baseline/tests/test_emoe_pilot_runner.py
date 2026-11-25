import hashlib
import importlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

runner = importlib.import_module('27_train_cmose_emoe_pilot')


class PilotRunnerTests(unittest.TestCase):
    def test_two_budgets_and_order(self):
        train = runner.inputs.rows(runner.PROTOCOL, 'train')
        val = runner.inputs.rows(runner.PROTOCOL, 'validation')
        rows, validation, batch_size = runner.select_rows(train, val, smoke=False)
        indices = np.random.default_rng(42).permutation(len(train))[:1024]
        self.assertEqual(rows, [train[i] for i in indices])
        self.assertEqual(batch_size, 32)
        self.assertEqual(validation, val)
        rows, validation, batch_size = runner.select_rows(train, val, smoke=True)
        self.assertEqual(len(rows), 2 * batch_size)
        self.assertEqual(len(validation), 16)
        for subset in (rows, validation):
            groups = {(r['label_id'], r['audio_mask'], r['text_mask']) for r in subset}
            self.assertEqual(len(groups), 8)
            self.assertTrue(all(a == t for _, a, t in groups))

    def test_reject_damaged_completed_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            signature = {'version': 'v1', 'mode': 'balance'}
            for name in runner.ARTIFACTS:
                (folder / name).write_text(name, encoding='utf-8')
            report = {'status': 'complete', 'signature': signature,
                      'artifact_sha256': {n: runner.sha256(folder/n) for n in runner.ARTIFACTS}}
            report['summary_sha256'] = runner.json_digest(report)
            (folder/'validation.json').write_text(json.dumps(report), encoding='utf-8')
            self.assertTrue(runner.completed(folder, signature))
            (folder/'final.pt').write_bytes(b'damaged')
            with self.assertRaises(ValueError):
                runner.completed(folder, signature)
            report['artifact_sha256']['final.pt'] = hashlib.sha256(b'damaged').hexdigest()
            (folder/'validation.json').write_text(json.dumps(report), encoding='utf-8')
            with self.assertRaises(ValueError):
                runner.completed(folder, signature)
