"""Create a hash-pinned local Shipping variant; never overwrite the release.

This changes one function-local RIP reference, not either shared float constant.
It implements only the ray-start correction, not bounded-ground-clamp.patch.
Run without --apply to verify the source and predicted result without writing.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import stat
import struct

PATCH_ID = 'shipping-ground-ray-start-5cm-v1'
SOURCE = Path(os.environ.get('CARLA_AIR_ROOT', Path.home()/'CarlaAir-v0.1.7'))/'CarlaUE4/Binaries/Linux/CarlaUE4-Linux-Shipping'
TARGET = SOURCE.with_name(SOURCE.name + '-ground-ray-fix')
SOURCE_SHA = 'cbc11fed19fd3cbf70b927aee3540ddafafda400016f4de8c5c8959c6b3c6ef3'
TARGET_SHA = 'c8ba01210047c3a56a84f7ab80f228c0e529e285e83456bbece8e6dcc94ffbd9'
OFFSET, ADDRESS = 0x29b5de3, 0x2bb6de3
BEFORE = bytes.fromhex('f3 0f 10 1d 2d 76 eb fd')
AFTER = bytes.fromhex('f3 0f 10 1d d9 78 eb fd')


def digest(data):
    return hashlib.sha256(data).hexdigest()


def file_offset(data, address):
    if data[:6] != b'\x7fELF\x02\x01':
        raise ValueError('Expected little-endian ELF64')
    start = struct.unpack_from('<Q', data, 32)[0]
    size, count = struct.unpack_from('<HH', data, 54)
    for index in range(count):
        kind, _, offset, virtual, _, length, _, _ = struct.unpack_from('<IIQQQQQQ', data, start + index * size)
        if kind == 1 and virtual <= address < virtual + length:
            return offset + address - virtual
    raise ValueError('Address outside a file-backed LOAD segment')


def prepare():
    if SOURCE.is_symlink() or not SOURCE.is_file():
        raise ValueError('Expected the original regular release binary')
    original = SOURCE.read_bytes()
    if len(original) != 115298704 or digest(original) != SOURCE_SHA:
        raise ValueError('Release fingerprint differs; this recipe must not be applied')
    if file_offset(original, ADDRESS) != OFFSET or original[OFFSET:OFFSET + 8] != BEFORE:
        raise ValueError('Instruction address or bytes differ')
    for instruction, expected_address, expected_value in ((BEFORE, 0xa6e418, 10000.), (AFTER, 0xa6e6c4, 5.)):
        referenced = ADDRESS + 8 + struct.unpack_from('<i', instruction, 4)[0]
        if referenced != expected_address or struct.unpack_from('<f', original, file_offset(original, referenced))[0] != expected_value:
            raise ValueError('Unexpected instruction reference or shared constant')
    patched = bytearray(original)
    patched[OFFSET:OFFSET + 8] = AFTER
    changed = [index for index, (old, new) in enumerate(zip(original, patched)) if old != new]
    if changed != [0x29b5de7, 0x29b5de8] or digest(patched) != TARGET_SHA:
        raise ValueError('Unexpected binary difference or result fingerprint')
    return original, patched, changed


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--apply', action='store_true', help='Create the distinct sibling executable; retain the original')
    args = parser.parse_args(argv)
    original, patched, changed = prepare()
    created = False
    if TARGET.exists() or TARGET.is_symlink():
        if TARGET.is_symlink() or SOURCE.samefile(TARGET) or digest(TARGET.read_bytes()) != TARGET_SHA:
            raise ValueError('An unexpected destination exists; refusing to overwrite it')
    elif args.apply:
        try:
            with TARGET.open('xb') as handle:
                created = True
                handle.write(patched)
            TARGET.chmod(stat.S_IMODE(SOURCE.stat().st_mode))
            if digest(TARGET.read_bytes()) != TARGET_SHA or digest(SOURCE.read_bytes()) != SOURCE_SHA:
                raise ValueError('Post-write integrity verification failed')
        except BaseException:
            if created:
                TARGET.unlink()
            raise
    result = {'patch_id': PATCH_ID, 'applied': args.apply, 'created': created,
              'source': str(SOURCE), 'source_sha256': SOURCE_SHA,
              'target': str(TARGET), 'target_sha256': TARGET_SHA,
              'source_unchanged': digest(SOURCE.read_bytes()) == SOURCE_SHA,
              'instruction_address': hex(ADDRESS), 'instruction_file_offset': hex(OFFSET),
              'before': BEFORE.hex(' '), 'after': AFTER.hex(' '),
              'changed_bytes': [{'offset': hex(i), 'before': original[i], 'after': patched[i]} for i in changed],
              'scope': 'Function-local ray start +10000cm to +5cm; all other binary bytes retained.',
              'limitations': 'Not the full bounded source patch; deep terrain penetration and near-surface correction need regression tests.',
              'physics_validation_passed': False, 'official_release': False}
    if args.apply:
        path = Path(__file__).with_name('provenance.json')
        provenance = json.loads(path.read_text())
        provenance['shipping_binary_fix'] = result
        path.write_text(json.dumps(provenance, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()
