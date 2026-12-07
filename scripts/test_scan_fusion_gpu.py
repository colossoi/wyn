"""Check fused and unfused gathers feeding scans against CPU results."""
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
    with tempfile.TemporaryDirectory(prefix='wyn_scan_fusion_') as temp:
        directory = Path(temp)
        source = directory / 'scan.wyn'
        source.write_text((ROOT / 'tests/compiler/cases/repeated_read_fusion.wyn').read_text()
                          .replace('[8193]', '[]') + '\n' +
                          (ROOT / 'tests/compiler/cases/scan_scatter_completed_inputs.wyn').read_text()
                          .replace('[8193]', '[]').replace('[16]', '[]')
                          .replace('replicate(8193,-1)', 'replicate(length(ids),-1)'))
        cases = 0
        for target in ['wgsl', 'spirv']:
            shader = directory / ('scan.wgsl' if target == 'wgsl' else 'scan.spv')
            subprocess.run([WYN, 'build', str(source), '--subgroups', '-O', '-t', target, '-o', str(shader)],
                           check=True, timeout=120)
            for n in [0, 1, 17, 31, 32, 33, 255, 256, 257, 8193]:
                keys = [i % 11 - 5 for i in range(n + 1)]
                ids = list(reversed(range(n)))
                for name, values in [('keys', keys), ('ids', ids)]:
                    (directory / f'{name}.bin').write_bytes(struct.pack('<' + 'i' * len(values), *values))
                prefix, total = [], 0
                for i in ids:
                    total += keys[i] * 2 + 1
                    prefix.append(total)
                for entry in ['same', 'different']:
                    reduction = sum(keys[i + (entry == 'different')] * 2 + 1 for i in ids)
                    output = directory / 'prefix.json'
                    scalar = directory / 'total.json'
                    result = subprocess.run([VIZ, 'pipeline', str(shader), '--entry', entry, '--headless', '--no-config',
                                             '--input', f'keys:{directory / "keys.bin"}',
                                             '--input', f'ids:{directory / "ids.bin"}',
                                             '--output', f'result_0:{output}', '--output', f'result_1:{scalar}'],
                                            capture_output=True, text=True, timeout=60)
                    assert result.returncode == 0, (target, entry, n, result.stderr)
                    assert flatten(json.loads(output.read_text())) == prefix, (target, entry, n)
                    assert flatten(json.loads(scalar.read_text())) == [reduction], (target, entry, n)
                    cases += 1
                (directory / 'keys.bin').write_bytes(struct.pack('<' + 'i' * (n + 1), *([1] * (n + 1))))
                for entry in ['routed', 'initialized', 'small', 'retained']:
                    output = directory / 'output.json'
                    prefix_output = directory / 'prefix.json'
                    outputs = ['--output', f'result_0:{prefix_output}', '--output', f'result_1:{output}'] if entry == 'retained' else ['--output', f'{entry}:{output}']
                    result = subprocess.run([VIZ, 'pipeline', str(shader), '--entry', entry, '--headless', '--no-config',
                                             '--input', f'keys:{directory / "keys.bin"}',
                                             '--input', f'ids:{directory / "ids.bin"}', *outputs],
                                            capture_output=True, text=True, timeout=60)
                    assert result.returncode == 0, (target, entry, n, result.stderr)
                    assert flatten(json.loads(output.read_text())) == ids, (target, entry, n)
                    if entry == 'retained':
                        assert flatten(json.loads(prefix_output.read_text())) == list(range(1, n + 1)), (target, entry, n)
                    cases += 1
            fixed = ROOT / 'tests/compiler/cases/repeated_read_fusion.wyn'
            subprocess.run([WYN, 'build', str(fixed), '--subgroups', '-O', '-t', target,
                            '-o', str(shader)], check=True, timeout=120)
            keys = [i % 9 - 4 for i in range(8193)]
            ids = [i % 8192 for i in reversed(range(8193))]
            for name, values in [('keys', keys), ('ids', ids)]:
                (directory / f'{name}.bin').write_bytes(struct.pack('<8193i', *values))
            total, prefix = 0, []
            for i in ids:
                total += keys[i] * 2 + 1
                prefix.append(total)
            for entry, shift in [('same', 0), ('different', 1)]:
                subprocess.run([VIZ, 'pipeline', str(shader), '--entry', entry, '--headless', '--no-config',
                                '--input', f'keys:{directory / "keys.bin"}', '--input', f'ids:{directory / "ids.bin"}',
                                '--output', f'result_0:{output}', '--output', f'result_1:{scalar}'],
                               check=True, capture_output=True, timeout=60)
                assert flatten(json.loads(output.read_text())) == prefix, (target, entry)
                assert flatten(json.loads(scalar.read_text())) == [sum(keys[i+shift]*2+1 for i in ids)], (target, entry)
                cases += 1
            fixed = ROOT / 'tests/compiler/cases/scan_scatter_completed_inputs.wyn'
            subprocess.run([WYN, 'build', str(fixed), '--subgroups', '-t', target, '-o', str(shader)],
                           check=True, timeout=120)
            for entry in ['small', 'routed', 'initialized', 'retained']:
                size = 16 if entry == 'small' else 8193
                ids = list(reversed(range(size)))
                keys_path, ids_path = directory / 'keys.bin', directory / 'ids.bin'
                keys_path.write_bytes(struct.pack(f'<{size}i', *([1] * size)))
                ids_path.write_bytes(struct.pack(f'<{size}i', *ids))
                outputs = (['--output', f'result_0:{prefix_output}', '--output', f'result_1:{output}']
                           if entry == 'retained' else ['--output', f'{entry}:{output}'])
                run = subprocess.run([VIZ, 'pipeline', str(shader), '--entry', entry, '--headless',
                                      '--no-config', '--input', f'keys:{keys_path}', '--input', f'ids:{ids_path}',
                                      *outputs], capture_output=True, text=True, timeout=60)
                assert run.returncode == 0, (target, entry, run.stderr)
                assert flatten(json.loads(output.read_text())) == ids, (target, entry)
                if entry == 'retained':
                    assert flatten(json.loads(prefix_output.read_text())) == list(range(1, size + 1)), (target, entry)
                cases += 1
        print(f'{cases} scan fusion GPU cases passed')


if __name__ == '__main__':
    main()
