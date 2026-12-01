"""Check the fixed three-tick render cadence, pause, and reset."""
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
            cases = run(ROOT / 'fluid-simulation/test/clock.wyn', directory, target)
            assert flatten(cases) == [3, 0, 0, 0], cases
            shader, _ = module('build').build(WYN, directory / target, particles=8, target=target)
            # Two initial reset frames; every later running frame advances three ticks.
            advanced = frame_run(shader, 4)
            assert advanced['result_3'] is False
            close(flatten(advanced['result_4']), [0, 0, 0, 3])
            initial = frame_run(shader, 2)
            paused = frame_run(shader, 6, running=False)
            for name in ('result_0', 'result_1', 'result_2'):
                close(flatten(initial[name]), flatten(paused[name]))
            close(flatten(paused['result_4']), [0, 0, 0, 0])
            assert flatten(advanced['result_0']) != flatten(initial['result_0']), 'physics must advance'
            print(f'{target}: three fixed ticks per running frame; reset and pause preserve state')
