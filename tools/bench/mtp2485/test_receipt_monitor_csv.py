import unittest
from unittest.mock import patch

import receipt_monitor


class ComputeAppsCsvTests(unittest.TestCase):
    def test_quoted_process_names_preserve_memory_and_identity(self):
        output = '123, "/opt/Model, Tools/server", 512\n456, "/opt/A ""quoted"" server", 64\n'
        with patch.object(receipt_monitor, "nvidia", return_value=output):
            self.assertEqual(receipt_monitor.compute_apps(), [
                {"pid": "123", "process": "/opt/Model, Tools/server", "used_mib": 512},
                {"pid": "456", "process": '/opt/A "quoted" server', "used_mib": 64},
            ])

    def test_plain_names_unavailable_memory_and_short_lines(self):
        output = '7, /opt/server, 256\n8, [Not Found], [N/A]\n\nshort\n'
        with patch.object(receipt_monitor, "nvidia", return_value=output):
            self.assertEqual(receipt_monitor.compute_apps(), [
                {"pid": "7", "process": "/opt/server", "used_mib": 256},
                {"pid": "8", "process": "[Not Found]", "used_mib": None},
            ])


if __name__ == "__main__":
    unittest.main()
