"""B, C and D for analyze.py: the pre-registered rules and the logistic landing model (pure Python)."""
import math

def logit(p): p = min(max(p, 1e-6), 1 - 1e-6); return math.log(p / (1 - p))

def features(t, ch, i, state, p):
    """Node i's features at a decision: chance, index, depth 1, last end, recent acceptance, fan, own gap, position."""
    roots = [j for j in range(len(t["par"])) if t["par"][j] < 0]
    ro = sorted((t["own"][j] for j in roots), reverse=True)
    gap = ro[0] - ro[1] if len(ro) > 1 else 5.0
    acc = state["acc"][-4:]
    return [1.0, logit(ch[i]), i / 15, 1.0 if t["par"][i] < 0 else 0.0, 1.0 if state["last"] == "miss" else 0.0,
            (sum(acc) / len(acc) if acc else 3.0) / 8, len(roots) / 15, min(gap, 5.0) / 5, p / 256]

def landed(t, answer, p):
    """Each node's landing: its whole chain from the root is the answer from p."""
    out = []
    for i in range(len(t["ids"])):
        chain, j = [], i
        while j >= 0: chain.append(j); j = t["par"][j]
        chain.reverse()
        out.append(all(p + d < len(answer) and t["ids"][c] == answer[p + d] for d, c in enumerate(chain)))
    return out

def fit_logistic(X, y, l2=1e-3, iters=30):
    k = len(X[0]); w = [0.0] * k
    for _ in range(iters):
        g = [0.0] * k; H = [[0.0] * k for _ in range(k)]
        for x, t in zip(X, y):
            z = sum(a * b for a, b in zip(w, x)); q = 1 / (1 + math.exp(-max(min(z, 30), -30)))
            for a in range(k):
                g[a] += (q - t) * x[a]
                for b in range(a, k): H[a][b] += q * (1 - q) * x[a] * x[b]
        for a in range(k):
            g[a] += l2 * w[a]; H[a][a] += l2
            for b in range(a): H[a][b] = H[b][a]
        step = solve(H, g)
        w = [a - b for a, b in zip(w, step)]
        if max(abs(v) for v in step) < 1e-8: break
    return w

def solve(A, b):
    n = len(b); M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for c in range(n):
        piv = max(range(c, n), key=lambda r: abs(M[r][c])); M[c], M[piv] = M[piv], M[c]
        for r in range(n):
            if r != c and M[c][c]:
                f = M[r][c] / M[c][c]
                for k in range(c, n + 1): M[r][k] -= f * M[c][k]
    return [M[i][n] / M[i][i] for i in range(n)]

def predict(w, x):
    z = sum(a * b for a, b in zip(w, x)); return 1 / (1 + math.exp(-max(min(z, 30), -30)))
