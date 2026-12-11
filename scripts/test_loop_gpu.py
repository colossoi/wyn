"""Run loop storage regressions independently on WGSL and SPIR-V."""
from pathlib import Path
import subprocess
import tempfile

from test_compaction_gpu import ROOT, WYN, shader_check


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
            row = xs
            kept, last = xs, 0
            for i in range(trips):
                row = [x + 1 for x in row] + [i]
                last = kept[0] if kept else last
                kept = [x + 1 for x in kept]
            check('grow_row', {'xs': xs}, {'trips': trips}, [row, [len(row)]])
            check('keep_field', {'xs': xs, 'ys': ys}, {'trips': trips}, [kept, ys, [last]])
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
        grown = rows
        for i in range(trips):
            grown = [[x + 1 for x in row] + [i] for row in grown]
        check('row_edges', {'xs': [x for row in rows for x in row]}, {'trips': trips},
              [[[row[0], row[-1], len(row)] for row in grown]])
        expected = rows
        for _ in range(trips):
            expected = [[x + row[0] for x in row] for row in expected]
        for entry in ('step_rows', 'step_rows_forward'):
            check(entry, {'xs': [x for row in rows for x in row]}, {'trips': trips}, [expected])
        inputs = {'xs': [x for row in rows for x in row]}
        check('step_rows_index', inputs, {'trips': trips}, [[row[1] for row in expected]])
        check('step_rows_map', inputs, {'trips': trips}, [[[x-1 for x in row] for row in expected]])
        expected = rows
        for i in range(trips):
            expected = [[x + (row[0] if i % 2 == 0 else -row[0]) for x in row] for row in expected]
        check('step_rows_branch', {'xs': [x for row in rows for x in row]}, {'trips': trips}, [expected])


if __name__ == '__main__':
    with tempfile.TemporaryDirectory(prefix='wyn_loop_') as temporary:
        directory = Path(temporary)
        for extension in ('wgsl', 'spv'):
            check_loop_selection(directory, directory / f'loops.{extension}')
            print(f'{extension}: loop GPU checks passed', flush=True)
