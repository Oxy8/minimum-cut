from pathlib import Path


def read_grid(path):
    values = list(map(int, Path(path).read_text().split()))
    w, h = values[:2]
    if min(w, h) < 1 or len(values) != 2 + 4 * w * h:
        raise ValueError("invalid grid")
    return w, h, [tuple(values[i:i + 4]) for i in range(2, len(values), 4)]


def verify(width, height, cells, output):
    lines = output.splitlines()
    if len(lines) != 1 + width * height:
        raise ValueError("wrong output length")
    header = lines[0].split()
    if len(header) != 2 or header[0] != "value":
        raise ValueError("invalid value line")
    value = int(header[1])
    rows = [tuple(map(int, line.split())) for line in lines[1:]]
    balance = [0] * len(cells)
    cut = incoming = outgoing = 0
    for u, (row, caps) in enumerate(zip(rows, cells)):
        side, fs, ft, fr, fd = row
        a, b, right, down = caps
        if side not in (0, 1) or not (0 <= fs <= a and 0 <= ft <= b):
            raise ValueError("invalid terminal flow or label")
        incoming += fs
        outgoing += ft
        balance[u] += fs - ft
        cut += b if side else a
        for v, exists, cap, flow in ((u + 1, u % width + 1 < width, right, fr),
                                     (u + width, u // width + 1 < height, down, fd)):
            if abs(flow) > cap or (not exists and flow):
                raise ValueError("invalid grid flow")
            if exists:
                balance[u] -= flow
                balance[v] += flow
                if rows[v][0] != side:
                    cut += cap
    if any(balance) or value != incoming or value != outgoing or value != cut:
        raise ValueError("flow and cut do not certify the claimed value")
    return value
