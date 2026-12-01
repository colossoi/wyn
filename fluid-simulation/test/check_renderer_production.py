"""Exercise actual renderer culling and depth with visible/hidden sphere images."""
from pathlib import Path
import subprocess
import tempfile

from PIL import Image
from gpu import ROOT, WYN, VIZ


if __name__ == '__main__':
    with tempfile.TemporaryDirectory(prefix='fluid-renderer-') as tmp:
        directory = Path(tmp)
        for target, suffix in (('spirv', 'spv'), ('wgsl', 'wgsl')):
            shader = directory / f'renderer.{suffix}'
            subprocess.run([str(WYN), 'build', str(ROOT / 'fluid-simulation/test/renderer_production.wyn'),
                            '-t', target, '--graphics', '-o', str(shader)], check=True, timeout=300)
            images = []
            for mode in range(3):
                picture = directory / f'{target}-{mode}.png'
                subprocess.run([str(VIZ), 'pipeline', str(shader), '--headless', '--size', '64x64',
                                '--max-frames', '1', '--push-constant', f'mode:i32={mode}',
                                '--dump-texture', f'screen:{picture}'], check=True,
                               capture_output=True, text=True, timeout=120)
                with Image.open(picture) as image:
                    images.append(image.convert('RGB').tobytes())
            assert images[0] == images[1], 'occluded far sphere must not change any pixel'
            assert images[0] != images[2], 'visible sphere must draw pixels'
            background = images[2][:3]
            assert images[2] == background * (64 * 64), 'culled spheres must draw nothing'
            assert images[0][:3] == background, 'sphere must not cover image corners'
            print(f'{target}: production renderer visibility, culling and occlusion passed')
