#!/usr/bin/env python3
"""C9 (optional): Hessian-aware mixed precision with an integer linear program.
Omega_t(b) = sum_ij h_j (W_ij - Q_b(W)_ij)^2, h = imatrix in_sum2/counts (diag of GPTQ Hessian X^T X / N).
ILP (scipy milp): one type per blk tensor, minimize sum Omega, total bytes <= reference Q4_K_M bytes."""
import argparse, json, sys, os, time
import numpy as np
sys.path.insert(0, os.path.expanduser("~/llama.cpp/gguf-py"))
from gguf import GGUFReader
from gguf.constants import GGML_QUANT_SIZES, GGMLQuantizationType as T
CHOICES = {"q3_K": (T.Q3_K, 3), "q4_K": (T.Q4_K, 4), "q5_K": (T.Q5_K, 5), "q6_K": (T.Q6_K, 6), "q8_0": (T.Q8_0, 8)}
PROXY_BITS = {T.Q3_K: 3, T.Q4_K: 4, T.Q5_K: 5, T.Q6_K: 6, T.Q8_0: 8, T.Q4_0: 4, T.Q5_0: 5}
def nbytes(q, n):
    bs, ts = GGML_QUANT_SIZES[q]; return n // bs * ts
def proxy_err(w, h, bits, g=32):
    o, i = w.shape; x = w.reshape(o, i // g, g)
    mx, mn = x.max(-1, keepdims=True), x.min(-1, keepdims=True)
    sc = np.maximum(mx - mn, 1e-8) / (2 ** bits - 1)
    d = (np.clip(np.round((x - mn) / sc), 0, 2 ** bits - 1) * sc + mn - x).reshape(o, i)
    return float(((d * d) * h[None, :]).sum())
ap = argparse.ArgumentParser()
for k in ("--f16", "--imatrix", "--ref", "--out"): ap.add_argument(k, required=True)
a = ap.parse_args(); t0 = time.time()
im = {t.name: np.asarray(t.data, dtype=np.float64).ravel() for t in GGUFReader(a.imatrix).tensors}
ref = {t.name: t.tensor_type for t in GGUFReader(a.ref).tensors}
def hvec(name):
    s, c = im.get(name + ".in_sum2"), im.get(name + ".counts")
    if s is None: raise SystemExit(f"imatrix key for {name} not found; examples: {list(im)[:4]}")
    return s / max(float(c[0]) if c is not None else 1.0, 1.0)
rows, budget = [], 0
for t in GGUFReader(a.f16).tensors:
    if t.name not in ref or not t.name.startswith("blk.") or len(t.shape) < 2: continue
    n = int(np.prod(t.shape)); w = np.asarray(t.data, dtype=np.float32).reshape(-1, int(t.shape[0])); h = hvec(t.name)
    rb = ref[t.name]; budget += nbytes(rb, n)
    rows.append({"name": t.name, "ref": rb.name, "errs": {k: proxy_err(w, h, b) for k, (q, b) in CHOICES.items()},
                 "sizes": {k: nbytes(q, n) for k, (q, b) in CHOICES.items()}, "ref_err": proxy_err(w, h, PROXY_BITS.get(rb, 4)),
                 "trace_h": float(h.sum())})
print(f"{len(rows)} tensors scored in {time.time()-t0:.0f}s; budget {budget/2**30:.4f} GiB")
from scipy.optimize import milp, LinearConstraint, Bounds
keys = list(CHOICES); n, k = len(rows), len(keys); scale = sum(r["ref_err"] for r in rows) or 1.0
c = np.array([r["errs"][q] / scale for r in rows for q in keys])
A1 = np.zeros((n, n * k)); As = np.zeros((1, n * k))
for i, r in enumerate(rows): A1[i, i*k:(i+1)*k] = 1; As[0, i*k:(i+1)*k] = [r["sizes"][q] for q in keys]
res = milp(c, constraints=[LinearConstraint(A1, 1, 1), LinearConstraint(As, 0, budget)], integrality=np.ones(n*k), bounds=Bounds(0, 1))
if not res.success: raise SystemExit(f"ILP failed: {res.message}")
x = res.x.reshape(n, k).round().astype(int); pick = [keys[int(np.argmax(x[i]))] for i in range(n)]
e_ilp = sum(r["errs"][p] for r, p in zip(rows, pick)); e_ref = sum(r["ref_err"] for r in rows)
size = sum(r["sizes"][p] for r, p in zip(rows, pick)); hist = {q: pick.count(q) for q in keys}
print(f"ILP: weighted error {e_ilp:.4g} vs Q4_K_M {e_ref:.4g} ({100*(1-e_ilp/e_ref):.1f}% lower); size {size/2**30:.4f}/{budget/2**30:.4f} GiB; types {hist}")
with open(a.out, "w") as f:
    for r, p in zip(rows, pick):
        if p.lower() != r["ref"].lower(): f.write(f"--tensor-type {r['name'].replace('.', chr(92)+'.')}={p}\n")
json.dump({"budget": budget, "size": size, "err_ilp": e_ilp, "err_ref": e_ref, "types": hist,
           "per_tensor": [{"name": r["name"], "ref": r["ref"], "pick": p, "trace_h": r["trace_h"]} for r, p in zip(rows, pick)]},
          open(a.out + ".json", "w"), indent=1)
print("recipe ->", a.out, sum(1 for r, p in zip(rows, pick) if p.lower() != r["ref"].lower()), "tensors changed")
