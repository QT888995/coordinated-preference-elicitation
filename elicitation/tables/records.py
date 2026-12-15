import csv
from fractions import Fraction as F

from elicitation.paths import DATA, OUTPUT


def avg(values):
    values = list(values)
    assert values
    return sum(values, F(0)) / len(values)


def export(key, headers, rows):
    if not rows or any((len(row) != len(headers) for row in rows)):
        raise ValueError(f"Invalid table {key}")
    file = OUTPUT / (key + ".csv")
    with file.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow([h.replace("\n", " ") for h in headers])
        writer.writerows(rows)
    with (DATA / "tables" / file.name).open(encoding="utf-8-sig", newline="") as stream:
        reference = list(csv.reader(stream))
    with file.open(encoding="utf-8-sig", newline="") as stream:
        actual = list(csv.reader(stream))
    assert actual[0] == reference[0] and len(actual) == len(reference)
    for a, b in zip(actual[1:], reference[1:]):
        assert a[0] == b[0] and len(a) == len(b)
        for x, y in zip(a[1:], b[1:]):
            assert x == y or abs(F(x) - F(y)) <= F(1, 10**10), (key, x, y)
    print(key, len(rows))
