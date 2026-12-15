import numpy as np

from .arrays import PERMUTATIONS, choices, loads


def improve(table, ids, columns, permutations, rng):
    columns = columns.copy()
    permutations = permutations.copy()
    omitted = choices(table, columns, permutations)
    current = loads(omitted, ids)
    contacts = np.count_nonzero(current, axis=1)
    n = len(table)
    accepted = 0
    for _ in range(500):
        cc = columns.copy()
        pp = permutations.copy()
        t = int(rng.integers(len(ids)))
        changed = [t]
        move = rng.random()
        if move < 0.5:
            options = PERMUTATIONS[np.any(PERMUTATIONS != pp[t], axis=1)]
            pp[t] = options[int(rng.integers(len(options)))]
        elif move < 0.75:
            u = int(rng.integers(len(ids) - 1))
            u += u >= t
            cc[t], cc[u] = (cc[u], cc[t])
            changed.append(u)
        else:
            cc[t] = rng.choice(np.setdiff1d(np.arange(table.shape[1]), columns))
        proposed = choices(table, cc[changed], pp[changed])
        affected = np.unique(ids[changed])
        block = current[:, affected].copy()
        for j, t in enumerate(changed):
            block[np.arange(n), np.searchsorted(affected, ids[t, omitted[:, t]])] += 1
            block[np.arange(n), np.searchsorted(affected, ids[t, proposed[:, j]])] -= 1
        updated = (
            contacts
            + np.count_nonzero(block, axis=1)
            - np.count_nonzero(current[:, affected], axis=1)
        )
        if (int(updated.max()), int(updated.sum())) <= (
            int(contacts.max()),
            int(contacts.sum()),
        ):
            columns, permutations = (cc, pp)
            omitted[:, changed] = proposed
            current[:, affected] = block
            contacts = updated
            accepted += 1
    assert np.array_equal(current, loads(choices(table, columns, permutations), ids))
    return (columns, permutations, accepted)
