# Minimum spanning tree total weight (or -1), fastest-solver entry:
# reads /input/<id>.in, writes /output/<id>.out; stdin/stdout fallback.
import os
import sys


class _ScanContext:
    # Attribute bundle _json.make_scanner reads; see parse_ints.
    __slots__ = ()
    object_hook = None
    object_pairs_hook = None
    parse_int = int
    parse_float = float
    parse_constant = int
    strict = True
    memo = {}


_SEPARATORS = bytes.maketrans(b" \n", b",,")


def parse_ints(data):
    # Integers separated by single spaces/newlines. For large inputs the
    # C JSON scanner (stdlib _json, imported lazily so small tests do not
    # pay for it) parses about twice as fast as split + int; anything
    # unexpected falls back to the plain path. A trailing separator adds
    # one dummy 0, which the caller's exact slicing ignores.
    if len(data) > 32768:
        try:
            from _json import make_scanner

            text = (b"[" + data.translate(_SEPARATORS)
                    + (b"0]" if data[-1:] in b" \n" else b"]")).decode()
            return make_scanner(_ScanContext())(text, 0)[0]
        except Exception:
            pass
    return list(map(int, data.split()))


def solve(n, us, vs, ws):
    """Exact MST total weight, or -1 when disconnected. Kruskal with
    edges packed into single ints (weight high, endpoints low) so the
    sort is one C loop over small ints; when the weight range is small
    relative to the edge count, counting buckets skip the sort."""
    if n <= 1:
        return 0
    m = len(ws)
    if m < n - 1:
        return -1
    wmin = min(ws)
    wmax = max(ws)
    span = wmax - wmin
    s = max(1, (n - 1).bit_length())
    mask = (1 << s) - 1
    parent = list(range(n))
    size = [1] * n
    total = 0
    taken = 0
    need = n - 1

    if span <= m:
        # Bucket by shifted weight; store packed endpoint pairs.
        buckets = [[] for _ in range(span + 1)]
        for u, v, w in zip(us, vs, ws):
            if u != v:
                buckets[w - wmin].append((u << s) | v)
        for bw, bucket in enumerate(buckets):
            w = bw + wmin
            for e in bucket:
                u = e >> s
                v = e & mask
                while parent[u] != u:
                    parent[u] = parent[parent[u]]
                    u = parent[u]
                while parent[v] != v:
                    parent[v] = parent[parent[v]]
                    v = parent[v]
                if u != v:
                    if size[u] < size[v]:
                        u, v = v, u
                    parent[v] = u
                    size[u] += size[v]
                    total += w
                    taken += 1
                    if taken == need:
                        return total
        return -1

    s2 = s + s
    edges = [(w - wmin) << s2 | (u << s) | v
             for u, v, w in zip(us, vs, ws) if u != v]
    edges.sort()
    for e in edges:
        u = (e >> s) & mask
        v = e & mask
        while parent[u] != u:
            parent[u] = parent[parent[u]]
            u = parent[u]
        while parent[v] != v:
            parent[v] = parent[parent[v]]
            v = parent[v]
        if u != v:
            if size[u] < size[v]:
                u, v = v, u
            parent[v] = u
            size[u] += size[v]
            total += e >> s2
            taken += 1
            if taken == need:
                return total + need * wmin
    return -1


def answers(ints):
    """One graph per the brief: n m, then m lines u v w. If that does
    not consume the input but a leading case count T does, treat it as
    a batch and answer one line per case."""
    if len(ints) < 2:
        return []
    n, m = ints[0], ints[1]
    if 2 + 3 * m <= len(ints) and (2 + 3 * m >= len(ints) - 1):
        return [solve(n, ints[2::3][:m], ints[3::3][:m], ints[4::3][:m])]
    # Batch fallback: T cases of the same shape.
    out = []
    pos = 1
    for _ in range(ints[0]):
        if pos + 1 >= len(ints):
            break
        n, m = ints[pos], ints[pos + 1]
        seg = ints[pos + 2:pos + 2 + 3 * m]
        out.append(solve(n, seg[0::3], seg[1::3], seg[2::3]))
        pos += 2 + 3 * m
    if out:
        return out
    return [solve(n, ints[2::3][:m], ints[3::3][:m], ints[4::3][:m])]


def main():
    in_path = None
    out_path = None
    try:
        names = os.listdir("/input")
    except OSError:
        names = []
    if names:
        in_path = "/input/" + names[0]
        stem = names[0][:-3] if names[0].endswith(".in") else names[0]
        out_path = "/output/" + stem + ".out"
    if in_path is not None:
        with open(in_path, "rb") as fh:
            data = fh.read()
    else:
        data = sys.stdin.buffer.read()
    result = "\n".join(map(str, answers(parse_ints(data))))
    if result:
        result += "\n"
    if out_path is not None:
        with open(out_path, "w") as fh:
            fh.write(result)
    else:
        sys.stdout.write(result)


if __name__ == "__main__":
    main()
