"""Binary repair regression checks; no simulator or navigation is launched."""
import importlib.util
from pathlib import Path
import struct
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
RECIPE = ROOT/'third_party/carla_air_patches/apply_shipping_shutdown_fix.py'
with patch.object(sys, 'path', [str(RECIPE.parent), *sys.path]):
    spec = importlib.util.spec_from_file_location('shipping_shutdown_recipe', RECIPE)
    repair = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(repair)


class ShippingShutdownTests(unittest.TestCase):
    @unittest.skipUnless(repair.SOURCE.is_file(), 'Pinned local Shipping package is not installed')
    def test_both_physics_variants_only_change_dump_memory(self):
        for source, source_sha, target_sha in repair.VARIANTS:
            with self.subTest(source=source.name):
                original=source.read_bytes()
                updated, changes=repair.prepare(original,source_sha,target_sha)
                ranges=[(int(r['file_offset'],16),len(bytes.fromhex(r['before']))) for r in changes]
                cursor=0
                for start,length in ranges:
                    self.assertEqual(original[cursor:start],updated[cursor:start])
                    cursor=start+length
                self.assertEqual(original[cursor:],updated[cursor:])
                self.assertEqual(len(original),len(updated))
                self.assertEqual(repair.digest(source.read_bytes()),source_sha)
                self.assertEqual(repair.digest(updated),target_sha)
                # Existing terrain correction and all flight code are untouched.
                self.assertEqual(original[0x29b5de3:0x29b5deb],updated[0x29b5de3:0x29b5deb])

    def test_guard_branches_return_to_original_loop_and_count_check(self):
        guard=bytes.fromhex(repair.REPAIRS[0][2]);entry=bytes.fromhex(repair.REPAIRS[1][2])
        self.assertEqual(0x4929680+5+struct.unpack_from('<i',entry,1)[0],0x4929662)
        self.assertEqual(0x4929662+5+struct.unpack_from('<b',guard,4)[0],0x4929670)
        self.assertEqual(0x4929662+14+struct.unpack_from('<b',guard,13)[0],0x4929687)

    def test_unknown_binary_is_rejected(self):
        with self.assertRaisesRegex(ValueError,'fingerprint'):
            repair.prepare(b'unknown release',repair.SOURCE_SHA,repair.VARIANTS[0][2])


if __name__ == '__main__':
    unittest.main()
