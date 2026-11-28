"""Check clock debt/pause/reset and equal physics time at different render rates."""
import importlib.util
import json
import math
from pathlib import Path
import subprocess
import tempfile

from gpu import ROOT, WYN, VIZ, flatten, run


def module(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / 'fluid-simulation' / f'{name}.py')
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def close(actual, expected, tolerance=2e-5):
    assert len(actual) == len(expected), (len(actual), len(expected))
    for a, e in zip(actual, expected):
        assert math.isfinite(a) and math.isclose(a, e, rel_tol=2e-5, abs_tol=tolerance), (a, e)


def frame_run(shader, frames, delta=None, running=True):
    command = module('launch').command(shader)
    command[0] = str(VIZ)
    command += ['--headless', '--max-frames', str(frames), '--push-constant',
                'preset:i32=0', '--push-constant', f'running:i32={int(running)}']
    if delta is not None:
        command += ['--push-constant', f'delta_time:f32={delta}']
    result = subprocess.run(command, capture_output=True, text=True, timeout=120)
    if result.returncode:
        raise RuntimeError(result.stderr)
    return json.loads(result.stdout)


if __name__ == '__main__':
    with tempfile.TemporaryDirectory(prefix='fluid-clock-') as directory:
        directory = Path(directory)
        for target in ('spirv', 'wgsl'):
            cadence, cases = run(ROOT / 'fluid-simulation/test/clock.wyn', directory, target)
            # f32 elapsed-time accumulation allows less than 1.2 microseconds of drift.
            close(cadence, [450, 0, 450, 0, 450, 0], tolerance=1e-4)
            close(cases, [82, 1, 0, 8, 0, 1, 0, 2,
                          .25, 0, 0, 0, .25, 1, 0, 0,
                          .25, 1, 0, 3, 0, 1, 0, 0, .25+3, 1, 1, 0])
            shader, _ = module('build').build(WYN, directory / target, particles=8, target=target)
            # Two initial reset frames; then six ticks at either render cadence.
            slow = frame_run(shader, 4, 1/30)
            fast = frame_run(shader, 6, 1/60)
            for name in ('result_0', 'result_1', 'result_2'):
                close(flatten(slow[name]), flatten(fast[name]))
            assert slow['result_3'] is False and fast['result_3'] is False
            close(flatten(slow['result_4']), [0, 1, 0, 3])
            close(flatten(fast['result_4']), [0, 1, 0, 2])
            initial = frame_run(shader, 2)
            paused = frame_run(shader, 6, running=False)
            for name in ('result_0', 'result_1', 'result_2'):
                close(flatten(initial[name]), flatten(paused[name]))
            close(flatten(paused['result_4']), [0, 0, 0, 0])
            assert flatten(slow['result_0']) != flatten(initial['result_0']), 'physics must advance'
            print(f'{target}: clock cases pass; 30/60 FPS produce identical six-tick states; pause preserves state')
