"""Existing exact Gaussian solver copied from round13 symmetric_frontier.py."""
from fractions import Fraction


def solve_fraction(matrix, values):
    a = [[Fraction(x) for x in row] + [Fraction(b)] for row, b in zip(matrix, values)]
    cols = len(matrix[0]); row = 0
    for col in range(cols):
        pivot = next((i for i in range(row, len(a)) if a[i][col]), None)
        assert pivot is not None, 'Supported columns must be independent.'
        a[row], a[pivot] = a[pivot], a[row]
        scale = a[row][col]; a[row] = [x / scale for x in a[row]]
        for i in range(len(a)):
            if i != row:
                scale = a[i][col]; a[i] = [x - scale * y for x, y in zip(a[i], a[row])]
        row += 1
    assert all(any(r[:-1]) or not r[-1] for r in a)
    return [a[i][-1] for i in range(cols)]
