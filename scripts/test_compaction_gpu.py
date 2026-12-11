"""Check stable compaction, count publication, and post-maps across chunk boundaries."""
import json
import os
from pathlib import Path
import struct
import subprocess
import tempfile

from test_collective_launch_gpu import flatten

ROOT = Path(__file__).resolve().parents[1]
EXE = '.exe' if os.name == 'nt' else ''
WYN = os.environ.get('WYN', str(ROOT / f'target/release/wyn{EXE}'))
VIZ = os.environ.get('VIZ', str(ROOT / f'extra/viz/target/release/viz{EXE}'))


def shader_check(directory, shader):
    def check(entry, buffers, scalars, outputs):
        command = [VIZ, 'pipeline', str(shader), '--entry', entry, '--headless', '--no-config']
        for name, values in buffers.items():
            path = directory / f'{name}.bin'
            path.write_bytes(struct.pack(f'<{len(values)}i', *values))
            command.extend(['--input', f'{name}:{path}'])
        for name, value in scalars.items():
            command.extend(['--push-constant', f'{name}:i32={value}'])
        paths = []
        for index in range(len(outputs)):
            name = entry if len(outputs) == 1 else f'result_{index}'
            path = directory / f'{name}.json'
            path.unlink(missing_ok=True)
            command.extend(['--output', f'{name}:{path}'])
            paths.append(path)
        run = subprocess.run(command, capture_output=True, text=True, timeout=60)
        assert run.returncode == 0, (shader.suffix, entry, buffers, scalars, run.stderr)
        for path, expected in zip(paths, outputs):
            actual = json.loads(path.read_text())
            if isinstance(actual, dict) and 'backing_buffer' in actual:
                actual = actual['backing_buffer']
            if not isinstance(actual, list):
                actual = [actual]
            assert actual == expected, (shader.suffix, entry, buffers, scalars, actual, expected)

    return check


def check_loop_results(check):
    for xs, ys in (([13], [2, -4, 8]), ([1, 2, 3], [])):
        for trips in (0, 1, 4):
            a, b = xs, ys
            for _ in range(trips):
                a, b = b, [x + 1 for x in b]
            buffers, scalars = {'xs': xs, 'ys': ys}, {'trips': trips}
            check('previous', buffers, scalars, [a, b])
            check('previous_count', buffers, scalars, [a, b, [trips]])
            check('previous_twice', buffers, scalars, [a, b, a])
    for xs, flags in (([-7], [True, False, True]), ([3, -2, 1], [])):
        for trips in (0, 1, 2, 5):
            ints, bools = xs, flags
            for _ in range(trips):
                ints, bools = [2 if flag else 1 for flag in bools], [x > 0 for x in ints]
            inputs, counts = {'xs': xs, 'flags': flags}, {'trips': trips}
            check('exchange_lengths', inputs, counts, [ints, bools])
            signed = [trips-1 if flag else 1-trips for flag in flags] if trips else xs
            check('from_flags', inputs, counts, [signed, [trips]])
            limit = min(2, len(flags))
            check('captured_slice', inputs, {'n': trips, 'm': limit}, [signed[:limit] if trips else xs, [trips]])
    for flags in ([True, False, True], []):
        rows = [3, 5]
        for n in (0, 2):
            pairs = [[n-1, 1 if flag else 2] for flag in flags] if n else [rows]
            check('pair_rows', {'xs': rows, 'flags': flags}, {'n': n}, [pairs, [n]])
            row = [10, 20, 30]
            expected = [[x + (n-1 if flag else 1-n) for x in row] for flag in flags] if n else [rows]
            check('mixed_axes', {'xs': rows, 'flags': flags, 'row': row}, {'n': n}, [[x for r in expected for x in r], [len(expected)], [len(expected[0]) if expected else 0]])
    for n, m in ((0, 0), (0, 2), (1, 0), (2, 3)):
        xs, ys = [9], [4, 5, 6]
        a, b = xs, ys
        for _ in range(n):
            a, b = b, [x + 1 for x in b]
        for _ in range(m):
            a, b = b, [x - 2 for x in b]
        check('consecutive', {'xs': xs, 'ys': ys}, {'n': n, 'm': m}, [a, b])


def check_loop_selection(directory, shader):
    source = ROOT / 'tests/compiler/cases/loop_buffer_selection.wyn'
    target = 'wgsl' if shader.suffix == '.wgsl' else 'spirv'
    subprocess.run([WYN, 'build', str(source), '-t', target, '-o', str(shader)],
                   check=True, timeout=120)
    if target == 'wgsl':
        code = shader.read_text()
        # Row traversal, seed copy, counted loop, map, and final publication.
        # Returning the full view must not add another copy traversal.
        for entry in ('step_rows', 'step_rows_forward'):
            body = code.split(f'fn {entry}_compute(', 1)[1].split('\n}', 1)[0]
            assert body.count('loop {') == 5, f'unexpected traversals in {entry}'
    check = shader_check(directory, shader)
    for xs, ys in (([3, -2], [11]), ([], [4, 5])):
        for trips in (0, 1, 2, 3, 4):
            a, b = xs, ys
            for i in range(trips):
                if i % 2:
                    a, b = b, a
            check('alternate', {'xs': xs, 'ys': ys}, {'trips': trips}, [a, b])
            a, b, last = xs, ys, 0
            for _ in range(trips):
                last = a[0] if a else last
                a, b = b, [x + 1 for x in b]
            check('read_after_writer', {'xs': xs, 'ys': ys}, {'trips': trips}, [a, b, [last]])
    for xs, ys in (([3, -2], [11]), ([], [4, 5]), ([], [])):
        for trips in (0, 1, 2, 5, 11):
            inputs, counts = {'xs': xs, 'ys': ys}, {'trips': trips}
            a, b, c = xs, ys, xs
            for i in range(trips):
                if i % 4 == 0:
                    a, c = b, b
                b = [x + 1 for x in b]
            check('keep_history', inputs, counts, [a, b, c])
            a, b, c = xs, ys, xs
            for _ in range(trips):
                u = [x + 1 for x in b]
                a, b, c = u, [x - 2 for x in a], u
            check('two_writers', inputs, counts, [a, b, c])
    for xs, ys in (([7], list(range(139))), ([3, 5], [])):
        for trips in (-1, 0, 1, 2, 5):
            a, b = xs, ys
            for i in range(trips):
                a, b = b, [x+i+1 for x in b]
            inputs, counts = {'xs': xs, 'ys': ys}, {'trips': trips}
            check('previous_indexed', inputs, counts, [a, b])
            check('previous_only', inputs, counts, [a])
            for second in (0, 1, 2, 3):
                u, v = a, b
                for j in range(second):
                    u, v = v, [x-j-2 for x in u]
                check('dependent_loops', inputs, {'first': trips, 'second': second}, [u, v])
            prior = ys if trips <= 0 else [v-trips+1 for v in xs]
            check('independent_loops', inputs, counts, [a, prior])
            check('after_previous', inputs, counts, [[2*v for v in a]])
            a, b, c = xs, ys, [8, 4, 2]
            for i in range(trips):
                a, b, c = [v+i+1 for v in c], a, b
            check('rotate_sizes', {**inputs, 'zs': [8, 4, 2]}, counts, [a, b])
            a, b = xs, ys
            for i in range(trips):
                a, b = [x+i+1 for x in a], [y-i-2 for y in b]
            check('step_both', {'xs': xs, 'ys': ys}, {'trips': trips}, [a, b])
            a, b = xs, ys
            for i in range(trips):
                a = [x+i+1 for x in a]
                b = [x-2 for x in a]
            check('use_previous_stage', {'xs': xs, 'ys': ys}, {'trips': trips}, [a, b])
    rows = [[3, 2, -1], [7, -5, 0], [-2, 1, 9]]
    for trips in (0, 1, 2, 5):
        expected = rows
        for _ in range(trips):
            expected = [[x + row[0] for x in row] for row in expected]
        for entry in ('step_rows', 'step_rows_forward'):
            check(entry, {'xs': [x for row in rows for x in row]}, {'trips': trips}, [expected])
        expected = rows
        for i in range(trips):
            expected = [[x + (row[0] if i % 2 == 0 else -row[0]) for x in row] for row in expected]
        check('step_rows_branch', {'xs': [x for row in rows for x in row]}, {'trips': trips}, [expected])


def check_collective_results(directory, shader):
    source = ROOT / 'tests/compiler/cases/collective_result_values.wyn'
    target = 'wgsl' if shader.suffix == '.wgsl' else 'spirv'
    subprocess.run([WYN, 'build', str(source), '-t', target, '-o', str(shader)],
                   check=True, timeout=120)

    check = shader_check(directory, shader)
    check_loop_results(check)
    for xs in ([], [0, -2], [0, 4, -2, 1, 3, 2, 7]):
        live = [x for x in xs if x > 0]
        check('postmap', {'xs': xs}, {}, [[x + 3 for x in live]])
        check('guarded', {'xs': xs}, {'zero': 0},
              [[sum(100 // x for x in xs if x > bound)] for bound in range(4)])
        check('epilogue', {'xs': xs}, {}, [[sum(xs) + 1]])
        check('packed_count', {'xs': xs}, {}, [live, [2 * len(live)]])
        ys = [8, -1, 9]
        expected = [x + 4 for x in xs] if len(xs) > 2 else [2*y + 3 for y in ys]
        check('consume', {'xs': xs, 'ys': ys}, {}, [expected])
        a = [x + 1 for x in xs] if len(xs) > 2 else [2*y for y in ys]
        for n in (0, 2):
            result = a.copy()
            for k in range(n):
                result = [x + 1 for x in result] + [k]
            check('branch_loop', {'xs': xs, 'ys': ys}, {'n': n}, [result])
            check('shrinking', {'xs': xs}, {'n': n}, [[x for x in xs if x >= n]])
            check('grew_length', {'xs': xs}, {'n': n}, [[len(xs) + n]])
    for n in (0, 2):
        rows = [[4, 9]] + [[i, i+1] for i in range(n) for _ in range(2)]
        check('grew_rows', {'xs': [4, 9]}, {'n': n}, [rows])
    for i in (0, 1):
        xs = list(range(17, 154))
        check('selected', {'xs': xs}, {'i': i}, [[xs[0] + i + 1]])
    filter_source = ROOT / 'tests/compiler/cases/filter_helpers.wyn'
    subprocess.run([WYN, 'build', str(filter_source), '--graphics', '-t', target, '-o', str(shader)],
                   check=True, timeout=120)
    for xs in ([], [-2, 3, 0, 1]):
        positive = [x for x in xs if x > 0]
        check('compaction_0_kept', {'xs': xs}, {}, [[x*x + 17 for x in xs]])
        check('compaction_1_kept', {'xs': xs}, {}, [[{'x': x, 'y': x*3 + 1} for x in positive]])
        check('compaction_2_kept', {'xs': xs}, {}, [[{'x': x, 'keep': True} for x in positive]])

    library = ROOT / 'tests/compiler/library'
    source = library / 'runtime_array_joins_wait_for_producers_in_branch_arms_additional.wyn'
    subprocess.run([WYN, 'build', str(source), '-t', target, '-o', str(shader)], check=True, timeout=120)
    for n in (3, 7, 11):
        xs = list(range(9, 9+n))
        expected = [] if n > 10 else [xs[0], xs[0]] if n > 5 else xs
        check('main', {'xs': xs}, {}, [expected])

    source = library / 'device_computed_trip_counts_are_published_before_the_loop.wyn'
    subprocess.run([WYN, 'build', str(source), '-t', target, '-o', str(shader)], check=True, timeout=120)
    check('main', {'xs': [2, 3, -1]}, {}, [[65], [26]])


def main():
    fixtures = ROOT / 'tests/compiler/cases'
    with tempfile.TemporaryDirectory(prefix='wyn_compaction_') as temporary:
        directory = Path(temporary)
        source = directory / 'compaction.wyn'
        source.write_text((fixtures / 'parallel_compaction.wyn').read_text() + '\n'
                          + (fixtures / 'collective_backend_contracts.wyn').read_text())
        for target in ['wgsl', 'spirv']:
            shader = directory / ('filter.wgsl' if target == 'wgsl' else 'filter.spv')
            subprocess.run([WYN, 'build', str(source), '-t', target, '-o', str(shader)],
                           check=True, timeout=120)
            for n in [0, 1, 127, 128, 129, 257, 8193, 65537]:
                for pattern in range(4):
                    values = [i + 1 if pattern == 0 or (pattern == 2 and i % 2 == 0)
                              or (pattern == 3 and (i * 17 + 11) % 101 < 7)
                              else -(i + 1) for i in range(n)]
                    expected = [x * 2 + 1 for x in values if x > 0]
                    input_path = directory / 'input.bin'
                    input_path.write_bytes(struct.pack('<' + 'i' * max(1, n), *(values or [0])))
                    count_path, values_path = directory / 'count.json', directory / 'values.json'
                    result = subprocess.run(
                        [VIZ, 'pipeline', str(shader), '--entry', 'main', '--headless', '--no-config',
                         '--input', f'xs:{input_path}', '--push-constant', f'n:i32={n}',
                         '--output', f'result_0:{count_path}', '--output', f'result_1:{values_path}'],
                        capture_output=True, text=True, timeout=60)
                    assert result.returncode == 0, (target, n, pattern, result.stderr)
                    actual = flatten(json.loads(values_path.read_text()))
                    count = flatten(json.loads(count_path.read_text()))
                    assert count == [len(expected)], (target, n, pattern, count, len(expected))
                    assert actual[:len(expected)] == expected, (target, n, pattern)
            for entry, size in [('small', 31), ('large', 8193)]:
                sample = [i if i % 5 else -i for i in range(size)]
                fixed_input = directory / 'fixed.bin'
                fixed_input.write_bytes(struct.pack(f'<{size}i', *sample))
                subprocess.run([VIZ, 'pipeline', str(shader), '--entry', entry, '--headless', '--no-config',
                                '--input', f'xs:{fixed_input}', '--output', f'{entry}:{values_path}'],
                               check=True, capture_output=True, timeout=60)
                assert flatten(json.loads(values_path.read_text())) == [x for x in sample if x > 0], (target, entry)
            values_for_scan = [i % 5 for i in range(8193)]
            fixed_input.write_bytes(struct.pack('<8193i', *values_for_scan))
            prefix, total = [], 0
            for value in values_for_scan:
                total += value
                prefix.append(total)
            for entry, expected in [('prefix_scan', prefix), ('compact_filter', [x for x in values_for_scan if x % 3 == 1])]:
                subprocess.run([VIZ, 'pipeline', str(shader), '--entry', entry, '--headless', '--no-config',
                                '--input', f'xs:{fixed_input}', '--output', f'{entry}:{values_path}'],
                               check=True, capture_output=True, timeout=60)
                assert flatten(json.loads(values_path.read_text())) == expected, (target, entry)
            outputs = [directory / f'pair{i}.json' for i in range(4)]
            subprocess.run(
                [VIZ, 'pipeline', str(shader), '--entry', 'pair', '--headless', '--no-config',
                 '--input', f'xs:{input_path}', '--push-constant', f'n:i32={n}',
                 *[arg for i, path in enumerate(outputs) for arg in ('--output', f'result_{i}:{path}')]],
                check=True, capture_output=True, timeout=60)
            for offset, expected in [(0, [x for x in values if x > 0]),
                                     (2, [x for x in values if x < 0])]:
                assert flatten(json.loads(outputs[offset].read_text())) == [len(expected)], target
                assert flatten(json.loads(outputs[offset + 1].read_text()))[:len(expected)] == expected, target
            check_collective_results(directory, shader)
            check_loop_selection(directory, shader)
            print(f'{target}: compaction, collective, and loop GPU checks passed', flush=True)


if __name__ == '__main__':
    main()
