"""Find nearest valid switch programs using path-based integer programming."""
from itertools import product

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csc_matrix


def nearest(n, strides, target, masks):
    """Return the minimum number of switch flips and a witness.

    Enumerate possible paths for each input independently. Covering every
    stage position once forces the two lanes incident to a switch to agree
    on its setting. Each changed switch is charged twice, once per lane.
    """
    index = [{i: j for j, i in enumerate(k for k in range(n) if not k & d)}
             for d in strides]
    paths, costs, rows, cols = [], [], [], []
    for bits in product((0, 1), repeat=len(strides)):
        offset = 0
        for bit, d in zip(bits, strides):
            if bit:
                offset ^= d
        for dest, src in enumerate(target):
            if src ^ offset != dest:
                continue
            pos = src
            switches = []
            for layer, (bit, d) in enumerate(zip(bits, strides)):
                rows.append(layer * n + pos)
                cols.append(len(paths))
                switches.append((layer, index[layer][pos & ~d], str(bit)))
                if bit:
                    pos ^= d
            paths.append(switches)
            costs.append(sum(masks[i][j] != b for i, j, b in switches))
    cover = csc_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(strides)*n, len(paths)))
    result = milp(costs, integrality=1, bounds=Bounds(0, 1),
                  constraints=LinearConstraint(cover, 1, 1), options={"mip_rel_gap": 0})
    if not result.success:
        raise RuntimeError(result.message)
    witness = [list(mask) for mask in masks]
    for chosen, path in zip(result.x, paths):
        if chosen > 0.5:
            for i, j, b in path:
                witness[i][j] = b
    repairs = [(i, j) for i, mask in enumerate(witness)
               for j, bit in enumerate(mask) if masks[i][j] != bit]
    if abs(result.fun - 2 * len(repairs)) > 1e-6:
        raise AssertionError("inconsistent assignment")
    return repairs, ["swap " + "".join(s) for s in witness]
