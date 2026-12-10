from pathlib import Path
import sys
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


class MappingProtocolTests(unittest.TestCase):
    def test_layer_order_types_and_ranges(self):
        from scripts.mapping_protocol import validate_layers
        self.assertEqual(validate_layers(["double:4", "double:7", "single:12"]), ["double:4", "double:7", "single:12"])
        for bad in (["double:7", "double:4", "single:12"], ["double:4", "double:4", "single:12"],
                    ["double:4", "double:8", "single:12"], ["double:4", "double:7", "single:24"]):
            with self.assertRaises(ValueError):
                validate_layers(bad)
