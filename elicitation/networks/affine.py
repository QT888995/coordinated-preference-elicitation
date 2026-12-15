import numpy as np


def seed_solutions(rows, k):
    basis = {}
    for c, b in rows:
        c = int(c)
        b = int(b)
        while c:
            p = c.bit_length() - 1
            if p in basis:
                c ^= basis[p][0]
                b ^= basis[p][1]
            else:
                basis[p] = (c, b)
                break
        if not c and b:
            return np.empty(0, dtype=np.uint32)
    order = sorted(basis)
    part = 0
    for p in order:
        c, b = basis[p]
        if (c & part).bit_count() & 1 ^ b:
            part ^= 1 << p
    seeds = np.array([part], dtype=np.uint32)
    for f in range(k):
        if f in basis:
            continue
        v = 1 << f
        for p in order:
            if (basis[p][0] & v).bit_count() & 1:
                v ^= 1 << p
        seeds = np.concatenate((seeds, seeds ^ v))
    return seeds


def route(codes, flips, seed):
    z = codes & np.uint32(seed)
    z ^= z >> 16
    z ^= z >> 8
    z ^= z >> 4
    z ^= z >> 2
    z ^= z >> 1
    return (z & 1 ^ flips).astype(np.int8)


def affine_basis(rows):
    basis = {}
    for c, b in rows:
        c, b = (int(c), int(b))
        while c:
            pivot = c.bit_length() - 1
            if pivot in basis:
                c ^= basis[pivot][0]
                b ^= basis[pivot][1]
            else:
                basis[pivot] = (c, b)
                break
        if not c and b:
            return None
    return list(basis.values())


def walsh(values):
    out = values.copy()
    h = 1
    while h < len(out):
        rows = out.reshape(-1, 2 * h)
        left = rows[:, :h].copy()
        right = rows[:, h:].copy()
        rows[:, :h] = left + right
        rows[:, h:] = left - right
        h *= 2
    return out
