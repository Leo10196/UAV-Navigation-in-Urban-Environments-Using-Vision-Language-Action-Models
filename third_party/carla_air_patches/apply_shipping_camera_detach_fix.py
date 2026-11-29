"""Prepare the pinned external-display detach repair; original files stay intact.

CameraDirector::attachSpringArm(false) and its setMode inlining both omit
detachment when ExternalCamera had no prior parent.  Replace these two local
detach blocks with: if attached to SpringArm, detach KeepWorld, then restore
the prior parent KeepWorld only if it exists. No tick-time camera writes.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import stat
import struct


DIRECTORY = Path(os.environ.get('CARLA_AIR_ROOT', Path.home()/'CarlaAir-v0.1.7'))/'CarlaUE4/Binaries/Linux'
NAME = 'CarlaUE4-Linux-Shipping'
PATCH_ID = 'shipping-external-camera-detach-v1'
VARIANTS = (
    (DIRECTORY / (NAME + '-shutdown-fix'),
     'c729f155837970f52e6ec149fb1ddb5b74df3246f95fc170ba41c16a94555c90',
     '7c9ac741b55c805fbd9ff7fcc5a0b3c5b048134cdc27b948a4beb8d09599f483'),
    (DIRECTORY / (NAME + '-ground-ray-fix-shutdown-fix'),
     '6e2e6443a35c0e30bfa4185a5e9d78cda225762d4cddca459addb3ad3e15244f',
     '650205b279c61029fb0a6714cc6a6f5cf27d7dd164bc8acb5bf06817c915d4f4'),
)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def file_offset(data, address):
    if data[:6] != b'\x7fELF\x02\x01':
        raise ValueError('Expected little-endian ELF64')
    start = struct.unpack_from('<Q', data, 32)[0]
    size, count = struct.unpack_from('<HH', data, 54)
    for index in range(count):
        kind, _, offset, virtual, _, length, _, _ = struct.unpack_from(
            '<IIQQQQQQ', data, start + index * size)
        if kind == 1 and virtual <= address < virtual + length:
            return offset + address - virtual
    raise ValueError('Address outside a file-backed LOAD segment')


def replacement(address, end, continuation, *, inline):
    """Same-register ABI, same stack, no new calls or code caves."""
    body = bytearray()

    def emit(value):
        body.extend(bytes.fromhex(value))

    def relative(opcode, target):
        body.extend(opcode)
        body.extend(struct.pack('<i', target - (address + len(body) + 4)))

    def branch(short_opcode, long_opcode):
        if inline:
            body.append(short_opcode)
            body.extend(struct.pack('<b', continuation - (address + len(body) + 1)))
        else:
            relative(long_opcode, continuation)

    # r15 / rbx is the original function's live CameraDirector pointer.
    emit('49 8b bf 28 02 00 00' if inline else '48 8b bb 28 02 00 00')
    emit('48 8b 87 30 01 00 00')  # ExternalCamera->RootComponent
    emit('48 8b 80 c0 00 00 00')  # GetAttachParent()
    emit('49 3b 87 20 02 00 00' if inline else '48 3b 83 20 02 00 00')
    branch(0x75, b'\x0f\x85')  # Not on SpringArm: unchanged.
    emit('be ec 37 28 07')  # FDetachmentTransformRules::KeepWorldTransform
    relative(b'\xe8', 0x50632e0)  # AActor::DetachFromActor
    emit('49 8b b7 50 02 00 00' if inline else '48 8b b3 50 02 00 00')
    emit('48 85 f6')  # Prior parent may legitimately be null.
    branch(0x74, b'\x0f\x84')
    emit('49 8b bf 28 02 00 00' if inline else '48 8b bb 28 02 00 00')
    emit('ba dc 37 28 07')  # FAttachmentTransformRules::KeepWorldTransform
    emit('31 c9')  # NAME_None
    relative(b'\xe8', 0x5063020)  # AActor::AttachToComponent
    branch(0xeb, b'\xe9')
    if len(body) > end - address:
        raise ValueError('Repair does not fit the original detach block')
    body.extend(b'\x90' * (end - address - len(body)))
    return bytes(body)


BLOCKS = (
    (0x2b77d53, 0x2b77dae, 0x2b77f45, False,
     '48 83 bb 50 02 00 00 00 0f 84 e4 01 00 00 48 8b bb 28 02 00 00 '
     '48 8b 87 30 01 00 00 48 8b 80 c0 00 00 00 48 3b 83 20 02 00 00 '
     '0f 85 c2 01 00 00 be e8 37 28 07 e8 53 b5 4e 02 48 8b bb 28 02 '
     '00 00 48 8b b3 50 02 00 00 ba d8 37 28 07 31 c9 48 83 c4 18 5b '
     '41 5e e9 72 b2 4e 02'),
    (0x2b77f8d, 0x2b77fd9, 0x2b77fd9, True,
     '49 83 bf 50 02 00 00 00 74 73 49 8b bf 28 02 00 00 48 8b 87 '
     '30 01 00 00 48 8b 80 c0 00 00 00 49 3b 87 20 02 00 00 75 55 '
     'be e8 37 28 07 e8 21 b3 4e 02 49 8b bf 28 02 00 00 49 8b b7 '
     '50 02 00 00 ba d8 37 28 07 31 c9 e8 47 b0 4e 02'),
)


def prepare(original, source_sha, target_sha):
    if len(original) != 115298704 or digest(original) != source_sha:
        raise ValueError('Source fingerprint differs; refusing this binary recipe')
    patched = bytearray(original)
    changes = []
    for address, end, continuation, inline, preimage in BLOCKS:
        offset = file_offset(original, address)
        before = bytes.fromhex(preimage)
        if len(before) != end - address or original[offset:offset + len(before)] != before:
            raise ValueError('Instruction preimage differs at ' + hex(address))
        after = replacement(address, end, continuation, inline=inline)
        patched[offset:offset + len(after)] = after
        changes.append({'address': hex(address), 'file_offset': hex(offset),
                        'before': before.hex(' '), 'after': after.hex(' '),
                        'function': 'setMode inline' if inline else 'attachSpringArm(false)'})
    if digest(patched) != target_sha:
        raise ValueError('Result fingerprint differs')
    return patched, changes


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--apply', action='store_true')
    args = parser.parse_args(argv)
    results = []
    for source, source_sha, target_sha in VARIANTS:
        if source.is_symlink() or not source.is_file() or source.stat().st_nlink != 1:
            raise ValueError('Expected an unlinked regular source executable')
        original = source.read_bytes()
        updated, changes = prepare(original, source_sha, target_sha)
        target = source.with_name(source.name + '-camera-detach-fix')
        created = False
        if target.exists() or target.is_symlink():
            if target.is_symlink() or not target.is_file() or target.stat().st_nlink != 1 or digest(target.read_bytes()) != target_sha:
                raise ValueError('Unexpected destination; refusing overwrite: ' + str(target))
        elif args.apply:
            try:
                with target.open('xb') as handle:
                    created = True
                    handle.write(updated)
                target.chmod(stat.S_IMODE(source.stat().st_mode))
                if digest(target.read_bytes()) != target_sha or digest(source.read_bytes()) != source_sha:
                    raise ValueError('Post-write fingerprint mismatch')
            except BaseException:
                if created:
                    target.unlink()
                raise
        results.append({'source': str(source), 'source_sha256': source_sha,
                        'target': str(target), 'target_sha256': target_sha,
                        'created': created, 'source_unchanged': digest(source.read_bytes()) == source_sha,
                        'instructions': changes})
    report = {'patch_id': PATCH_ID, 'applied': args.apply, 'official_release': False,
              'scope': 'ExternalCamera presentation attachment only; model cameras and flight code unchanged.',
              'real_view_switch_verified': False, 'variants': results}
    if args.apply:
        path = Path(__file__).with_name('provenance.json')
        provenance = json.loads(path.read_text())
        provenance['shipping_camera_detach_fix'] = report
        path.write_text(json.dumps(provenance, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(report, ensure_ascii=False))


if __name__ == '__main__':
    main()
