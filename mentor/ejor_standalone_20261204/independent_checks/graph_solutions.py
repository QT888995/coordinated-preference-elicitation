def solutions(equations, k):
    mask, basis = (1 << k) - 1, {}
    for code, bit in equations:
        row = int(code) | (int(bit) << k)
        while row & mask:
            pivot = ((row & mask) & -(row & mask)).bit_length() - 1
            if pivot in basis:
                row ^= basis[pivot]
            else:
                basis[pivot] = row
                break
        else:
            if row:
                return []
    part = 0
    for p in sorted(basis, reverse=True):
        row = basis[p]
        if ((row >> k) & 1) ^ ((row & mask & part).bit_count() & 1):
            part |= 1 << p
    answer = [part]
    for free in range(k):
        if free in basis:
            continue
        vector = 1 << free
        for p in sorted(basis, reverse=True):
            if (basis[p] & mask & vector).bit_count() & 1:
                vector |= 1 << p
        answer += [v ^ vector for v in answer]
    return answer
