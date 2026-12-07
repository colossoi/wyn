"""Check stable indexed radix sorting across scan launch boundaries."""
import json
import os
from pathlib import Path
import struct
import subprocess
import tempfile

from test_collective_launch_gpu import flatten

ROOT = Path(__file__).resolve().parents[1]
WYN = os.environ.get('WYN', str(ROOT / 'target/debug/wyn'))
VIZ = os.environ.get('VIZ', str(ROOT / 'extra/viz/target/release/viz'))


def main():
    with tempfile.TemporaryDirectory(prefix='wyn_radix_') as temp:
        directory = Path(temp)
        source = directory / 'sort.wyn'
        source.write_text((ROOT / 'pkg/sort/src/radix_sort.wyn').read_text() + '''
entry sorted(keys:[]u32,ids:[]i32) []i32=radix_sort(30,|bit,i|u32.get_bit(bit,keys[i]),ids)
entry step(keys:[]u32,ids:[]i32) []i32=radix_sort_step(ids,|bit,i|u32.get_bit(bit,keys[i]),0)
''')
        cases = 0
        for target in ['wgsl', 'spirv']:
            shader = directory / ('sort.wgsl' if target == 'wgsl' else 'sort.spv')
            subprocess.run([WYN, 'build', str(source), '--subgroups', '-t', target, '-o', str(shader)],
                           check=True, timeout=120)
            for n in [0, 1, 31, 32, 33, 255, 256, 257, 8193]:
                keys = [(i * 17) % 13 for i in range(n)]
                ids = list(reversed(range(n)))
                (directory / 'keys.bin').write_bytes(struct.pack('<' + 'I' * n, *keys))
                (directory / 'ids.bin').write_bytes(struct.pack('<' + 'i' * n, *ids))
                output = directory / 'output.json'
                for entry, mask in [('sorted', (1 << 30) - 1), ('step', 3)]:
                    result = subprocess.run([VIZ, 'pipeline', str(shader), '--entry', entry, '--headless', '--no-config',
                                             '--input', f'keys:{directory / "keys.bin"}',
                                             '--input', f'ids:{directory / "ids.bin"}',
                                             '--output', f'{entry}:{output}'],
                                            capture_output=True, text=True, timeout=60)
                    assert result.returncode == 0, (target, entry, n, result.stderr)
                    assert flatten(json.loads(output.read_text())) == sorted(ids, key=lambda i: keys[i] & mask), (target, entry, n)
                    cases += 1
        print(f'{cases} stable radix GPU cases passed')


if __name__ == '__main__':
    main()
