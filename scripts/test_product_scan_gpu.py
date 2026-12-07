"""Check product scans and coupled-reducer fallback across dispatch boundaries."""
from itertools import accumulate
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
    with tempfile.TemporaryDirectory(prefix='wyn_product_scan_') as temp:
        directory = Path(temp)
        source = directory / 'scan.wyn'
        source.write_text('''
entry pair(xs:[]i32) []i32=map(|(a,b)|a+b,scan(|(a,b),(c,d)|(a+c,b+d),(0,0),map(|x|(x,2*x),xs)))
entry record(xs:[]i32) []i32=map(|p|p.a+p.b,scan(|a,b|{a=a.a+b.a,b=a.b+b.b},{a=0,b=0},map(|x|{a=x,b=2*x},xs)))
entry nested(xs:[]i32) []i32=map(|(a,(b,c))|a+b+c,scan(|(a,(b,c)),(d,(e,f))|(a+d,(b+e,c+f)),(0,(0,0)),map(|x|(x,(x,x)),xs)))
entry coupled(xs:[]i32) []i32=map(|(a,b)|b,scan(|(a,b),(c,d)|(a*c,b*c+d),(1,0),map(|x|(1,3*x),xs)))
entry shared(xs:[]i32) []i32=let t=reduce((+),0,xs) in map(|(a,b)|a+b+t,scan(|(a,b),(c,d)|(a+c,b+d),(0,0),map(|x|(x,x),xs)))
entry distinct(xs:[]i32) []i32=let t=reduce((+),0,xs) in map(|(a,b)|a+b+t,scan(|(a,b),(c,d)|(a+c,b+d),(0,0),map(|x|(x,2*x),xs)))
''')
        cases = 0
        for target in ['wgsl', 'spirv']:
            shader = directory / ('scan.wgsl' if target == 'wgsl' else 'scan.spv')
            subprocess.run([WYN, 'build', str(source), '--subgroups', '-t', target, '-o', str(shader)], check=True, timeout=120)
            for n in [0, 1, 31, 32, 33, 255, 256, 257, 8193]:
                values = [i % 11 - 5 for i in range(n)]
                expected, total = [], 0
                for value in values:
                    total += 3 * value
                    expected.append(total)
                input_path = directory / 'input.bin'
                input_path.write_bytes(struct.pack('<' + 'i' * n, *values))
                for entry in ['pair', 'record', 'nested', 'coupled', 'shared', 'distinct']:
                    output = directory / 'output.json'
                    result = subprocess.run([VIZ, 'pipeline', str(shader), '--entry', entry, '--headless', '--no-config',
                                             '--input', f'xs:{input_path}', '--output', f'{entry}:{output}'],
                                            capture_output=True, text=True, timeout=60)
                    assert result.returncode == 0, (target, entry, n, result.stderr)
                    wanted = expected
                    if entry in ['shared', 'distinct']:
                        factor = 2 if entry == 'shared' else 3
                        wanted = [value // 3 * factor + sum(values) for value in expected]
                    assert flatten(json.loads(output.read_text())) == wanted, (target, entry, n)
                    cases += 1
            fixed = ROOT / 'tests/compiler/cases/shared_fold_components.wyn'
            subprocess.run([WYN, 'build', str(fixed), '--subgroups', '-O', '-t', target,
                            '-o', str(shader)], check=True, timeout=120)
            fixed_values = [i % 11 - 5 for i in range(8193)]
            input_path.write_bytes(struct.pack('<8193i', *fixed_values))
            sums = list(accumulate(fixed_values))
            for entry, factor in [('shared', 1), ('distinct', 2)]:
                scalar = directory / 'total.json'
                subprocess.run([VIZ, 'pipeline', str(shader), '--entry', entry, '--headless', '--no-config',
                                '--input', f'xs:{input_path}', '--output', f'result_0:{output}',
                                '--output', f'result_1:{scalar}'], check=True, capture_output=True, timeout=60)
                assert flatten(json.loads(output.read_text())) == [word for x in sums for word in (x, factor*x)], (target, entry)
                assert flatten(json.loads(scalar.read_text())) == [sum(fixed_values)], (target, entry)
                cases += 1
        print(f'{cases} product scan GPU cases passed')


if __name__ == '__main__':
    main()
