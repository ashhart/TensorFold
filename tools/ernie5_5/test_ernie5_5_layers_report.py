"""The reference model's JSON names the layers it ran, including --layers 0 (embeddings straight to the head)."""
import importlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))


class Logits:
    def __getitem__(self, index):
        return 0.5

    def __neg__(self):
        return self


class Ernie55LayersReportTests(unittest.TestCase):
    def report(self, *extra):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'config.json').write_text(json.dumps({'num_hidden_layers': 61}), encoding='utf-8')
            (root / 'ids.json').write_text('[7]', encoding='utf-8')
            out = root / 'report.json'
            with mock.patch.dict(sys.modules, {'numpy': sys.modules.get('numpy') or mock.MagicMock()}):
                model = importlib.import_module('ernie5_5_ref_model')
                with mock.patch.object(model, 'Checkpoint'), \
                        mock.patch.object(model, 'logits', return_value=Logits()) as run, \
                        mock.patch.object(model, 'teacher_forced', return_value=[]), \
                        mock.patch.object(model, 'np') as np:
                    np.argsort.return_value.__getitem__.return_value = [[0]]
                    self.assertEqual(model.main([tmp, str(root / 'ids.json'), '--out', str(out), *extra]), 0)
            return run.call_args.args[3], json.loads(out.read_text(encoding='utf-8'))['layers']

    def test_report_names_the_layers_run(self):
        self.assertEqual(self.report('--layers', '0'), (0, 0))
        self.assertEqual(self.report('--layers', '2'), (2, 2))
        self.assertEqual(self.report(), (None, 61))


if __name__ == '__main__':
    unittest.main()
