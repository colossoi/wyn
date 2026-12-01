"""Check capped BFS order through the production packed/tiled spatial pipeline."""
from pathlib import Path
import tempfile

from gpu import ROOT, run
from spatial_check import encode


if __name__ == '__main__':
    with tempfile.TemporaryDirectory(prefix='fluid-order-') as tmp:
        for target in ('spirv', 'wgsl'):
            p, v, tree, neighbors, counts, overflow = run(
                ROOT / 'fluid-simulation/test/prepare_order.wyn', Path(tmp), target)
            keys = [encode([int(x * 1024 / 16) for x in p[i:i+3]])
                    for i in range(0, len(p), 4)]
            assert keys == sorted(keys)
            # Breadth-first traversal visits leaves by depth, then Hilbert key.
            # Radius 32 contains the entire scene, so no leaf or particle is culled.
            leaves = []
            for lo, hi in zip(tree, tree[1:]):
                if lo == 1 << 30:
                    break
                depth = 10 - ((hi - lo).bit_length() - 1) // 3
                leaves.append((depth, lo, hi))
            assert len({d for d, _, _ in leaves}) > 1, 'must exercise mixed depths'
            ordered = [i for _, lo, hi in sorted(leaves)
                       for i, key in enumerate(keys) if lo <= key < hi]
            assert sorted(ordered) == list(range(129))
            assert counts == [96] * 129 and overflow == [False], (counts, overflow)
            assert neighbors == ordered[:96] * 129, (target, neighbors[:96], ordered[:96])
            ids = [int(x) for x in v[::4]]
            assert sorted(ids) == list(range(129))
            assert all(keys[i] != keys[i+1] or ids[i] < ids[i+1] for i in range(128))
            print(f'{target}: exact BFS order, stable equal keys, 96-neighbor cap and partial tile passed')
