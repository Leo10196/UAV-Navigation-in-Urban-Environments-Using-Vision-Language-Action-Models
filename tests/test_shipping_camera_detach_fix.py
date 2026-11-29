"""Offline ABI/branch tests only; these do not validate an actual UE camera."""
import ctypes
import importlib.util
import mmap
from pathlib import Path
import platform
import struct
import unittest

ROOT = Path(__file__).resolve().parents[1]
RECIPE = ROOT / 'third_party/carla_air_patches/apply_shipping_camera_detach_fix.py'
spec = importlib.util.spec_from_file_location('repair', RECIPE)
repair = importlib.util.module_from_spec(spec)
spec.loader.exec_module(repair)


class ShippingCameraDetachTests(unittest.TestCase):
    @unittest.skipUnless(all(v[0].is_file() for v in repair.VARIANTS), 'Pinned local Shipping variants are not installed')
    def test_pinned_variants_only_modify_the_two_detach_blocks(self):
        for source, source_sha, target_sha in repair.VARIANTS:
            with self.subTest(source=source.name):
                original = source.read_bytes()
                updated, changes = repair.prepare(original, source_sha, target_sha)
                cursor = 0
                for change in changes:
                    offset = int(change['file_offset'], 16)
                    size = len(bytes.fromhex(change['before']))
                    self.assertEqual(original[cursor:offset], updated[cursor:offset])
                    cursor = offset + size
                self.assertEqual(original[cursor:], updated[cursor:])
                self.assertEqual(len(original), len(updated))
                # Ground ray and shutdown fixes stay byte-identical.
                for start, end in ((0x29b5de3, 0x29b5deb), (0x4729662, 0x4729cb4)):
                    self.assertEqual(original[start:end], updated[start:end])
                self.assertEqual(repair.digest(source.read_bytes()), source_sha)
                self.assertEqual(repair.digest(updated), target_sha)

    def test_unknown_input_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'fingerprint'):
            repair.prepare(b'unknown release', repair.VARIANTS[0][1], repair.VARIANTS[0][2])

    @unittest.skipUnless(platform.machine() == 'x86_64', 'Actual pinned code is x86-64')
    def test_both_real_instruction_blocks_detach_even_without_previous_parent(self):
        """Run the exact replacement instructions against small ABI fixture actors.

        Only rel32 call destinations/continuations are relocated to local test
        callbacks and an ABI-equivalent return epilogue. This is not a UE test.
        """
        callback_type = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p,
                                        ctypes.c_void_p, ctypes.c_uint64)
        for address, end, _, inline, _ in repair.BLOCKS:
            for attached, old_parent in ((True, False), (True, True), (False, False)):
                with self.subTest(inline=inline, attached=attached, old_parent=old_parent):
                    director = ctypes.create_string_buffer(0x300)
                    actor = ctypes.create_string_buffer(0x150)
                    root = ctypes.create_string_buffer(0x100)
                    spring = ctypes.create_string_buffer(8)
                    previous = ctypes.create_string_buffer(8)
                    unrelated = ctypes.create_string_buffer(8)
                    calls = []

                    def pointer(buffer, offset, value):
                        ctypes.c_void_p.from_buffer(buffer, offset).value = value

                    pointer(director, 0x220, ctypes.addressof(spring))
                    pointer(director, 0x228, ctypes.addressof(actor))
                    pointer(director, 0x250, ctypes.addressof(previous) if old_parent else None)
                    pointer(actor, 0x130, ctypes.addressof(root))
                    pointer(root, 0xc0, ctypes.addressof(spring if attached else unrelated))

                    @callback_type
                    def detach(actor_ptr, rules, unused, name):
                        calls.append(('detach', actor_ptr, rules))
                        pointer(root, 0xc0, None)

                    @callback_type
                    def attach(actor_ptr, parent, rules, name):
                        calls.append(('attach', actor_ptr, parent, rules, name))
                        pointer(root, 0xc0, parent)

                    # Push the one live callee-saved register, preserving call alignment.
                    prefix = bytes.fromhex('41 57 49 89 ff' if inline else '53 48 89 fb')
                    body = bytearray(repair.replacement(address, end, end, inline=inline))
                    suffix = bytes.fromhex('41 5f c3' if inline else '5b c3')
                    stubs_at = 512
                    for target, stub_offset in ((0x50632e0, stubs_at), (0x5063020, stubs_at + 14)):
                        found = []
                        for index in range(len(body) - 4):
                            if body[index] == 0xe8 and address + index + 5 + struct.unpack_from('<i', body, index + 1)[0] == target:
                                found.append(index)
                        self.assertEqual(len(found), 1)
                        struct.pack_into('<i', body, found[0] + 1,
                                         stub_offset - (len(prefix) + found[0] + 5))
                    code = prefix + bytes(body) + suffix
                    code += b'\xcc' * (stubs_at - len(code))
                    for callback in (detach, attach):
                        code += b'\xff\x25\x00\x00\x00\x00' + struct.pack(
                            '<Q', ctypes.cast(callback, ctypes.c_void_p).value)
                    with mmap.mmap(-1, 4096, prot=mmap.PROT_READ | mmap.PROT_WRITE | mmap.PROT_EXEC) as page:
                        page.write(code)
                        location = ctypes.addressof(ctypes.c_char.from_buffer(page))
                        run = ctypes.CFUNCTYPE(None, ctypes.c_void_p)(location)
                        run(ctypes.addressof(director))
                    if not attached:
                        self.assertEqual(calls, [])
                        self.assertEqual(ctypes.c_void_p.from_buffer(root, 0xc0).value, ctypes.addressof(unrelated))
                    else:
                        self.assertEqual(calls[0], ('detach', ctypes.addressof(actor), 0x72837ec))
                        self.assertEqual(len(calls), 2 if old_parent else 1)
                        self.assertEqual(ctypes.c_void_p.from_buffer(root, 0xc0).value,
                                         ctypes.addressof(previous) if old_parent else None)
                        if old_parent:
                            self.assertEqual(calls[1], ('attach', ctypes.addressof(actor),
                                                       ctypes.addressof(previous), 0x72837dc, 0))


if __name__ == '__main__':
    unittest.main()
