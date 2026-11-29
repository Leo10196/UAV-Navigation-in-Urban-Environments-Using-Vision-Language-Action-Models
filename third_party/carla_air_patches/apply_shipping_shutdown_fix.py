"""Repair two verified UE4.26 Vulkan DumpMemory faults in pinned Shipping files.

The original release and ground-ray-only training binary remain immutable.
This recipe changes only DumpMemory: skip heaps already freed during Deinit,
and use the current heap (r13), not its bucket index (rsi), for PageSuffix.
The 14-byte guard occupies existing alignment padding; code layout is unchanged.
No signal handler, forced exit, renderer disable or cleanup bypass is installed.
"""
import argparse
import json
from pathlib import Path
import stat

from apply_shipping_ray_fix import SOURCE, SOURCE_SHA, TARGET, TARGET_SHA, digest, file_offset

PATCH_ID = 'shipping-vulkan-dump-memory-v1'
VARIANTS = (
    (SOURCE, SOURCE_SHA, 'c729f155837970f52e6ec149fb1ddb5b74df3246f95fc170ba41c16a94555c90'),
    (TARGET, TARGET_SHA, '6e2e6443a35c0e30bfa4185a5e9d78cda225762d4cddca459addb3ad3e15244f'),
)
REPAIRS = (
    (0x4929662, '66 2e 0f 1f 84 00 00 00 00 00 0f 1f 40 00',
     '48 85 c0 74 09 48 63 a8 d8 00 00 00 eb 17'),
    (0x4929680, '48 63 a8 d8 00 00 00', 'e9 dd ff ff ff 90 90'),
    (0x4929cb0, '48 8b 04 f0', '4a 8b 04 e8'),
)


def prepare(original, expected_source, expected_target):
    if len(original) != 115298704 or digest(original) != expected_source:
        raise ValueError('Source fingerprint differs; refusing this binary recipe')
    patched = bytearray(original)
    changes = []
    for address, before, after in REPAIRS:
        before, after = bytes.fromhex(before), bytes.fromhex(after)
        offset = file_offset(original, address)
        if len(before) != len(after) or original[offset:offset + len(before)] != before:
            raise ValueError('Instruction preimage differs at ' + hex(address))
        patched[offset:offset + len(after)] = after
        changes.append({'address': hex(address), 'file_offset': hex(offset),
                        'before': before.hex(' '), 'after': after.hex(' ')})
    if digest(patched) != expected_target:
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
        data, changes = prepare(source.read_bytes(), source_sha, target_sha)
        target = source.with_name(source.name + '-shutdown-fix')
        created = False
        if target.exists() or target.is_symlink():
            if (target.is_symlink() or not target.is_file() or target.stat().st_nlink != 1
                    or digest(target.read_bytes()) != target_sha):
                raise ValueError('Unexpected existing destination; refusing overwrite: ' + str(target))
        elif args.apply:
            try:
                with target.open('xb') as handle:
                    created = True
                    handle.write(data)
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
                        'instructions': changes, 'changed_bytes': 22})
    report = {'patch_id': PATCH_ID, 'applied': args.apply, 'official_release': False,
              'scope': 'VulkanRHI::FMemoryManager::DumpMemory diagnostics only; allocation and cleanup retained.',
              'variants': results}
    if args.apply:
        path = Path(__file__).with_name('provenance.json')
        provenance = json.loads(path.read_text())
        provenance['shipping_shutdown_fix'] = report
        path.write_text(json.dumps(provenance, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(report, ensure_ascii=False))


if __name__ == '__main__':
    main()
