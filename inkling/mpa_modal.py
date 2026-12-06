"""Multipole attention (MPA) for Inkling 2 Mini: capture, offline lab, end-to-end checks and decode timing on Modal.

    modal run --detach mpa_modal.py::cap      # real LongBench v2 question queries + K/V of the 8 full visits
    modal run --detach mpa_modal.py::labrun   # offline comparison vs dense / SSA / top-k on the captures
"""

import modal

from sm90_image import image as _img

app = modal.App("inkling-mpa")
vol = modal.Volume.from_name("inkling-workspace")
image = _img.add_local_python_source("sm90_image", "mpa_lab")
CAP = "/vol/mpa/cap"
OUT = "/vol/results/mpa"
FULL_VISITS = (5, 11, 17, 23, 29, 35, 41, 47)


@app.function(image=image, gpu="H100!", cpu=8, memory=65536, volumes={"/vol": vol}, timeout=30 * 60)
def capture(n_docs: int = 2, min_ctx: int = 100000, max_q: int = 512, skip: int = 0) -> dict:
    """Prefill a LongBench v2 prompt (context dense, then the question as one chunk) and save, for every full
    visit: the question tokens' queries / bias tables / sinks, the full K and V, and the second moment of the
    context's own queries (the metric used to cluster keys)."""
    import json
    import os
    import sys
    import time

    sys.path.insert(0, "/vol/repos/skylight-research/inkling")
    import torch
    from transformers import StaticCache

    import inkling_fa as FA
    import inkling_static as ist
    import lb2_local as L

    os.makedirs(CAP, exist_ok=True)
    t0 = time.time()
    log = lambda *a: print(f"[{time.time() - t0:7.1f}s]", *a, flush=True)  # noqa: E731
    model, tok = L.load_model()
    data_dir = L._data_dir(120000, "high")
    metas = [m for m in L._stratified_order(json.load(open(f"{data_dir}/meta.json")), seed=42)
             if m["n_ctx"] >= min_ctx][skip:skip + n_docs]
    out = {"docs": []}
    dev = "cuda"
    for m in metas:
        ids, n_ctx = L.prompt_ids(tok, m, "low", data_dir)
        n = len(ids)
        x = torch.tensor(ids, device=dev)[None]
        st = {}

        def spy(module, query, key, value, lb, sinks, scaling):
            v = module._sah_visit_idx
            q = query[0].float() * scaling                                       # [24, Qc, 128]
            if lb.rd.q_off < n_ctx:                                              # context chunk: metric stats
                s = st.setdefault(v, {"Sqq": torch.zeros(24, 128, 128, device=dev), "nS": 0})
                s["Sqq"] += torch.einsum("hqd,hqe->hde", q[:, ::2], q[:, ::2])
                s["nS"] += q[:, ::2].shape[1]
            else:                                                                 # question chunk: test queries
                Qn = query.shape[2]
                keep = min(Qn, max_q)
                s = st[v]
                s.update(q=query[0, :, -keep:].transpose(0, 1).float().cpu(),
                         table=lb.table[0, :, -keep:].transpose(0, 1).float().cpu(),
                         sinks=sinks[0, :, -keep:, 0].transpose(0, 1).float().cpu(),
                         p0=int(lb.rd.q_off + Qn - keep), n=int(lb.rd.q_off + Qn),
                         k=key[0, :, :lb.rd.q_off + Qn].cpu(), v=value[0, :, :lb.rd.q_off + Qn].cpu(),
                         scaling=float(scaling))
            return None

        FA.set_mode(model, "prefill")
        ist.set_experts(model, "grouped_mm")
        cache = StaticCache(config=model.config, max_cache_len=n + 64)
        FA.STATE["row_hook"] = spy
        try:
            with torch.no_grad():
                for s0 in range(0, n_ctx, 8192):
                    model(x[:, s0:min(s0 + 8192, n_ctx)], past_key_values=cache, use_cache=True, logits_to_keep=1)
                lg = model(x[:, n_ctx:], past_key_values=cache, use_cache=True, logits_to_keep=1).logits[0, -1]
        finally:
            FA.STATE["row_hook"] = None
        del cache
        torch.cuda.empty_cache()
        for v, s in st.items():
            s["Sqq"] = (s["Sqq"] / max(s["nS"], 1)).cpu()
            torch.save(s, f"{CAP}/{m['_id']}_v{v}.pt")
        out["docs"].append({"id": m["_id"], "n_ctx": n_ctx, "n": n, "n_q": n - n_ctx, "domain": m["domain"],
                            "length": m["length"], "answer": m["answer"],
                            "visits": sorted(st), "top_letter_logit": int(lg.argmax())})
        log("captured", m["_id"], n_ctx, n - n_ctx)
        vol.commit()
    with open(f"{CAP}/index.json", "w") as f:
        json.dump(out, f, indent=1)
    vol.commit()
    return out


@app.function(image=image, gpu="H100!", cpu=4, memory=32768, volumes={"/vol": vol}, timeout=45 * 60)
def lab(cfg_json: str = "", max_t: int = 128, visits: str = "", docs: str = "", rnd: int = 2) -> dict:
    """Offline comparison on the captures: multipole variants vs dense, the branch's SSA selector, exact top-k."""
    import json
    import os
    import sys
    import time

    sys.path.insert(0, "/vol/repos/skylight-research/inkling")
    import torch

    import inkling_ssa as SS
    import mpa_lab as ML

    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    log = lambda *a: print(f"[{time.time() - t0:7.1f}s]", *a, flush=True)  # noqa: E731
    cfg = {
        "clusterings": {"E64": (64, False, 0), "Q64": (64, True, 0), "Q32": (32, True, 0), "Q128": (128, True, 0),
                        "Qs64": (64, True, 8192)},
        "variants": {"Q64": ("M0", "M2n", "M2", "M2f"), "E64": ("M0", "M2"), "Q32": ("M0", "M2"),
                     "Q128": ("M0", "M2"), "Qs64": ("M0", "M2")},
        "full_for": ("Q64",), "rules": ("mass", "err", "bound", "oracle"),
        "budgets": (0.0025, 0.005, 0.01, 0.02),
        "thresholds": {"err": (1e-2, 3e-3, 1e-3, 3e-4), "bound": (1e-1, 3e-2, 1e-2, 3e-3)},
        "topk": (0.005, 0.01, 0.02), "ssa": (0.01, 0.02, 0.04), "r": 8, "tc": 16,
    }
    if rnd == 2:
        allv = ("M0", "Mdp", "Mdp_M", "Mdw_M", "Mf_M", "Mf")
        cfg = {
            "clusterings": {"Q16": (16, True, 0), "Q32": (32, True, 0), "Q64": (64, True, 0), "E32": (32, False, 0)},
            "variants": {"Q16": ("M0", "Mdw_M"), "Q32": allv, "Q64": allv, "E32": ("M0", "Mdw_M")},
            "rules": {"M0": ("err",), "Mdw_M": ("err", "mass", "oracle"), "Mf": ("err", "oracle")},
            "budgets": (0.0025, 0.005, 0.01, 0.02),
            "thresholds": {"Mdw_M": (3e-2, 1e-2, 3e-3, 1e-3), "Mdp_M": (1e-2, 3e-3)},
            "tree": {"Q32": 32, "Q64": 16}, "tree_variant": "Mdw_M", "tree_expand": (0.05, 0.1, 0.2),
            "tree_open": (0.0025, 0.005, 0.01),
            "topk": (0.01, 0.02), "ssa": (0.01, 0.02, 0.04), "tc": 16,
        }
    if cfg_json:
        cfg.update(json.loads(cfg_json))
    idx = json.load(open(f"{CAP}/index.json"))
    tag = time.strftime("%m%d_%H%M%S")
    res = {"cfg": {k: (list(v) if isinstance(v, tuple) else v) for k, v in cfg.items()}, "visits": {}, "diag": {}}
    glob = ML.Acc()
    vis = [int(v) for v in visits.split(",")] if visits else list(FULL_VISITS)
    for d in idx["docs"]:
        if docs and d["id"] not in docs.split(","):
            continue
        for v in vis:
            cap = torch.load(f"{CAP}/{d['id']}_v{v}.pt")
            T = cap["q"].shape[0]
            sel = torch.linspace(0, T - 1, min(T, max_t)).round().long().unique()
            cap["pos"] = cap["p0"] + sel
            cap["q"], cap["table"], cap["sinks"] = cap["q"][sel], cap["table"][sel], cap["sinks"][sel]
            acc = ML.Acc()
            with torch.no_grad():
                res["diag"][f"{d['id']}_v{v}"] = (ML.run_visit2 if rnd == 2 else ML.run_visit)(cap, cfg, acc, log=log, ssa_mod=SS)
            acc.merge_into(glob)
            sm = acc.summary()
            res["visits"][f"{d['id']}_v{v}"] = sm
            keyv = ["topk_exact_0.02", "ssa_0.02", "Q32|Mdp_M|err|b0.005", "Q32|Mdw_M|err|b0.005", "Q64|Mdw_M|err|t0.01", "Q64|Mf|err|b0.005", "tree:Q64|Mdw_M|e0.1|b0.005"]
            log(d["id"], v, {k: (sm[k]["mean"], sm[k]["median"], sm[k]["layer_mean"]) for k in keyv if k in sm})
            del cap
            torch.cuda.empty_cache()
            res["overall"] = glob.summary()
            with open(f"{OUT}/lab_{tag}.json", "w") as f:
                json.dump(res, f, indent=1)
            vol.commit()
    res["overall"] = glob.summary()
    res["total_s"] = round(time.time() - t0)
    with open(f"{OUT}/lab_{tag}.json", "w") as f:
        json.dump(res, f, indent=1)
    vol.commit()
    return {"tag": tag, "overall": res["overall"], "diag": res["diag"]}


@app.local_entrypoint()
def labrun(cfg_json: str = "", max_t: int = 128, visits: str = "", docs: str = "", rnd: int = 2):
    import json
    r = lab.remote(cfg_json=cfg_json, max_t=max_t, visits=visits, docs=docs, rnd=rnd)
    print("TAG", r["tag"])
    ov = r["overall"]
    for k in sorted(ov):
        print(f"{k:40s} mean={ov[k]['mean']:.4f} med={ov[k]['median']:.4f} p90={ov[k]['p90']:.4f} "
              f"layer={ov[k]['layer_mean']:.4f} open={ov[k].get('opened_frac', '')} B/key={ov[k].get('bytes_per_key', '')}")
    print(json.dumps(r["diag"], indent=0)[:6000])


@app.local_entrypoint()
def cap(n_docs: int = 2, min_ctx: int = 100000, max_q: int = 512, skip: int = 0):
    import json
    print(json.dumps(capture.remote(n_docs=n_docs, min_ctx=min_ctx, max_q=max_q, skip=skip), indent=1))


@app.function(image=image.add_local_python_source("mpa"), gpu="H100!", cpu=4, memory=32768,
              volumes={"/vol": vol}, timeout=20 * 60)
def check_ref(doc: str = "672864b4bb02136c067d916c", visits: str = "11,23,29", max_t: int = 128,
              taus: str = "0.01,0.03", nbar: int = 64) -> dict:
    """mpa.MPAState (the reference used in the LongBench rows) on the captures: error vs dense."""
    import sys

    import torch

    import mpa as MP
    import mpa_lab as ML
    out = {}
    for v in [int(x) for x in visits.split(",")]:
        cap = torch.load(f"{CAP}/{doc}_v{v}.pt")
        T = cap["q"].shape[0]
        sel = torch.linspace(0, T - 1, min(T, max_t)).round().long().unique()
        pos = (cap["p0"] + sel).cuda()
        q, tab, snk = cap["q"][sel].cuda(), cap["table"][sel].cuda(), cap["sinks"][sel].cuda()
        K, V = cap["k"].cuda(), cap["v"].cuda()
        Sk = cap["Sqq"].cuda().view(8, 3, 128, 128).sum(1)
        st = MP.MPAState(K, V, int(pos.min()), Sk, nbar=nbar)
        od = ML._dense(q * cap["scaling"], K.float(), V.float(), tab, snk, pos, 3)
        for tau in [float(t) for t in taus.split(",")]:
            st.tau = tau
            o = st.attend(q, pos, tab, snk, K, V, cap["scaling"])
            rel = (o - od).norm(dim=-1) / od.norm(dim=-1)
            lay = ((o - od).norm(dim=(-1, -2)) / od.norm(dim=(-1, -2)))
            out[f"v{v}_tau{tau}"] = {"mean": round(float(rel.mean()), 4), "median": round(float(rel.median()), 4),
                                     "layer": round(float(lay.mean()), 4), "opened": round(st.stats["opened_frac"][-1], 4)}
            print(v, tau, out[f"v{v}_tau{tau}"], flush=True)
    return out


EXCLUDE = ("66f2c44e821e116aacb2b826", "672864b4bb02136c067d916c")       # the two captured (tuning) documents


@app.function(image=image.add_local_python_source("mpa", "mpa_rows"), gpu="H100!", cpu=8, memory=65536,
              volumes={"/vol": vol}, timeout=100 * 60)
def lb2_eval(shard: int = 0, nshard: int = 2, n_q: int = 100, tag: str = "main", taus: str = "0.01,0.03",
             nbar: int = 64, budget: float = 0.02, time_budget_s: int = 5400, check: bool = True,
             rows_spec: str = "") -> dict:
    """Paired LongBench v2 (direct answer, effort low): one dense context prefill per question, then rows
    [dense, SSA 2%, MPA tau...] on the question + forced answer prefix; letter log-probs per row, plus the in-place
    operator error of every sparse row at every full visit. Resumable: questions already in the shard file are
    skipped."""
    import json
    import os
    import sys
    import time

    sys.path.insert(0, "/vol/repos/skylight-research/inkling")
    import torch
    from transformers import StaticCache

    import inkling_fa as FA
    import inkling_rows as RW
    import inkling_static as ist
    import lb2_local as L
    import mpa_rows as MR

    os.makedirs(OUT, exist_ok=True)
    path = f"{OUT}/lb2_{tag}_s{shard}.jsonl"
    done = {json.loads(l)["_id"] for l in open(path)} if os.path.exists(path) else set()
    t00 = time.time()
    log = lambda *a: print(f"[{time.time() - t00:7.1f}s]", *a, flush=True)  # noqa: E731
    model, tok = L.load_model()
    data_dir = L._data_dir(120000, "high")
    metas = [m for m in L._stratified_order(json.load(open(f"{data_dir}/meta.json")), seed=42)
             if m["_id"] not in EXCLUDE][:n_q][shard::nshard]
    modes = (rows_spec.split(",") if rows_spec else
             ["dense", "ssa"] + [f"mpa{t}" for t in taus.split(",")])
    prefix, letters = L.answer_tokens(tok)
    hdr = tok.encode("<|message_model|><|content_text|>", add_special_tokens=False)
    lid = torch.tensor([letters[c] for c in "ABCD"], device="cuda")
    dev, R = "cuda", len(modes)
    n_new = 0
    for m in metas:
        if m["_id"] in done:
            continue
        if time.time() - t00 > time_budget_s:
            log("time budget reached")
            break
        ids, n_ctx = L.prompt_ids(tok, m, "low", data_dir)
        forced = ids[n_ctx:] + hdr + prefix
        max_len = ((n_ctx + len(forced) + 64 + 15) // 16) * 16
        x = torch.tensor(ids[:n_ctx], device=dev)[None]
        rec = {k: m[k] for k in ("_id", "domain", "difficulty", "length", "answer")}
        rec.update(n_ctx=n_ctx, n_forced=len(forced), modes=modes)
        torch.manual_seed(0)
        with torch.no_grad():
            FA.set_mode(model, "prefill")
            ist.set_experts(model, "grouped_mm")
            cache = StaticCache(config=model.config, max_cache_len=max_len)
            spy = MR.SqqSpy()
            FA.STATE["row_hook"] = spy
            t = time.time()
            try:
                for s in range(0, n_ctx, 8192):
                    model(x[:, s:min(s + 8192, n_ctx)], past_key_values=cache, use_cache=True, logits_to_keep=1)
            finally:
                FA.STATE["row_hook"] = None
            torch.cuda.synchronize()
            rec["prefill_s"] = round(time.time() - t, 2)
            t = time.time()
            cR = RW.repeat_cache(cache, R)
            rows = MR.MPARows(cR, modes, L0=n_ctx, n_prompt=n_ctx + len(forced), Sqq=spy.per_kv(8), nbar=nbar,
                              check=check, max_new=8, scaling=128 ** -0.5, budget=budget, seed=0, fast="v3")
            torch.cuda.synchronize()
            rec["build_s"] = round(time.time() - t, 2)
            t = time.time()
            rows.install()
            try:
                fx = torch.tensor(forced, device=dev)[None].expand(R, -1)
                for a in range(0, fx.shape[1], 1024):
                    lg = model(fx[:, a:a + 1024], past_key_values=cR, use_cache=True,
                               logits_to_keep=1).logits[:, -1].float()
            finally:
                RW.Rows.uninstall()
            torch.cuda.synchronize()
            rec["direct_s"] = round(time.time() - t, 2)
            lpV = torch.log_softmax(lg, -1)
            lp4 = torch.log_softmax(lg[:, lid], -1)
            rec["direct"] = {}
            for b, md in enumerate(modes):
                pred = "ABCD"[int(lp4[b].argmax())]
                rec["direct"][md] = {
                    "pred": pred, "judge": pred == m["answer"], "logp": [round(float(u), 4) for u in lp4[b]],
                    "kl4": round(float((lp4[0].exp() * (lp4[0] - lp4[b])).sum()), 5),
                    "klV": round(float((lpV[0].exp() * (lpV[0] - lpV[b])).sum()), 5),
                    "top1V_same": bool(int(lg[b].argmax()) == int(lg[0].argmax())),
                }
            rec["err"] = {md: {str(v): [round(a[0] / a[2], 5), round(a[1] / a[2], 5)] for v, a in e.items()}
                          for md, e in rows.err.items()}
            rec["opened"] = {md: {str(v): round(sum(o) / len(o), 5) for v, o in e.items()}
                             for md, e in rows.opened.items()}
            del rows, cR, cache
        torch.cuda.empty_cache()
        with open(path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        vol.commit()
        n_new += 1
        mean_err = {md: round(sum(x[1] for x in e.values()) / max(len(e), 1), 4) for md, e in rec["err"].items()}
        log(m["_id"], m["length"], n_ctx, {k: rec[k] for k in ("prefill_s", "build_s", "direct_s")},
            {md: (r["pred"], r["judge"], r["kl4"]) for md, r in rec["direct"].items()}, "ans", m["answer"],
            "layer_err", mean_err, "opened", {md: round(sum(e.values()) / len(e), 4) for md, e in rec["opened"].items()})
    return {"shard": shard, "new": n_new, "path": path, "s": round(time.time() - t00)}


@app.local_entrypoint()
def lb2(nshard: int = 2, n_q: int = 100, tag: str = "main", taus: str = "0.01,0.03", time_budget_s: int = 5400,
        only: int = -1, rows_spec: str = ""):
    shards = [only] if only >= 0 else list(range(nshard))
    for r in lb2_eval.starmap([(s, nshard, n_q, tag, taus, 64, 0.02, time_budget_s, True, rows_spec)
                               for s in shards]):
        print(r)


def _err_stats(a, b) -> dict:
    rel = (a - b).norm(dim=-1) / b.norm(dim=-1).clamp_min(1e-9)
    lay = (a - b).norm(dim=(-1, -2)) / b.norm(dim=(-1, -2)).clamp_min(1e-9)
    return {"mean": round(float(rel.mean()), 5), "median": round(float(rel.median()), 5),
            "layer": round(float(lay.mean()), 5)}


@app.function(image=image.add_local_python_source("mpa", "mpa_kernels"), gpu="H100!", cpu=4, memory=32768,
              volumes={"/vol": vol}, timeout=25 * 60)
def kcheck(doc: str = "672864b4bb02136c067d916c", visits: str = "5,11,23,29,41", n_t: int = 48,
           taus: str = "0.01,0.03", nbar: int = 64, builds: str = "0:0,0:128,16:128", dcfg: str = "") -> dict:
    """Fused decode kernels vs the PyTorch reference vs dense, one real question token at a time (L = pos + 1), on
    the captured K/V; plus graphed kernel time for 8 visits at this real length."""
    import json
    import os
    import time

    import torch

    import mpa as MP
    import mpa_kernels as MK
    import mpa_lab as ML

    bf = torch.bfloat16
    res = {"doc": doc, "visits": {}, "timing": {}}
    dcfgs = json.loads(dcfg) if dcfg else [{}, {"ko": 2}, {"ko": 4}, {"cps": 64, "ko": 2}]
    tag = time.strftime("%m%d_%H%M%S")
    for v in [int(x) for x in visits.split(",")]:
        cap = torch.load(f"{CAP}/{doc}_v{v}.pt")
        T = cap["q"].shape[0]
        sel = torch.linspace(0, T - 1, min(T, n_t)).round().long().unique()
        pos = (cap["p0"] + sel).cuda()
        q = cap["q"][sel].cuda().to(bf).float()
        tab, snk = cap["table"][sel].cuda(), cap["sinks"][sel].cuda()
        K, V = cap["k"].cuda(), cap["v"].cuda()
        sc = cap["scaling"]
        Sk = cap["Sqq"].cuda().view(8, 3, 128, 128).sum(1)
        L0 = int(cap["p0"])
        od = ML._dense(q * sc, K.float(), V.float(), tab, snk, pos, 3)
        for bld in builds.split(","):
            sub, nmax = (int(x) for x in bld.split(":"))
            torch.cuda.synchronize()
            t = time.time()
            st = MP.MPAState(K, V, L0, Sk, nbar=nbar, max_open=1.0, sub=sub, nmax=nmax)
            torch.cuda.synchronize()
            build_s = round(time.time() - t, 3)
            Kc, Vc = K.clone(), V.clone()
            kst = MK.MPAKernelState.from_ref(st, Kc, Vc, permute=True)
            dec = MK.MPADecoder(8, 24, 128, kst.C)
            out = torch.empty(24, 128, dtype=bf, device="cuda")
            Lt = torch.zeros(1, dtype=torch.long, device="cuda")
            qb = q.to(bf)
            for tau in [float(x) for x in taus.split(",")]:
                st.tau = tau
                oref = st.attend(q, pos, tab, snk, K, V, sc)
                ok, opn = [], []
                for i in range(len(sel)):
                    Lt.fill_(int(pos[i]) + 1)
                    dec(kst, qb[i].contiguous(), Kc, Vc, tab[i].contiguous(), snk[i].contiguous(), Lt, sc, out, tau)
                    ok.append(out.float().clone())
                    opn.append(float(dec.opened_keys().sum() / kst.n.sum()))
                ok = torch.stack(ok)
                r = {"kernel_vs_dense": _err_stats(ok, od), "ref_vs_dense": _err_stats(oref, od),
                     "kernel_vs_ref": _err_stats(ok, oref), "opened_kernel": round(sum(opn) / len(opn), 5),
                     "opened_ref": round(st.stats["opened_frac"][-1], 5), "build_s": build_s, "C": kst.C,
                     "n": int(K.shape[1]), "n_max": int(kst.n.max()),
                     "n_p99": float(kst.n[kst.n > 0].quantile(0.99))}
                res["visits"][f"v{v}_b{bld}_tau{tau}"] = r
                print(v, bld, tau, json.dumps(r), flush=True)
                if v == 23:
                    # graphed time of 8 visits' kernels (this state reused) at the last question position, for each
                    # decoder config; per-part times and the per-head opened fractions at that query
                    Lt.fill_(int(pos[-1]) + 1)
                    q1, t1, s1 = qb[-1].contiguous(), tab[-1].contiguous(), snk[-1].contiguous()
                    for dc in dcfgs:
                        d2 = MK.MPADecoder(8, 24, 128, kst.C, **dc)
                        tr = {}
                        for parts in ("som", "s", "o", "m"):
                            def f(parts=parts):
                                d2(kst, q1, Kc, Vc, t1, s1, Lt, sc, out, tau, 0, parts)
                            for _ in range(3):
                                f()
                            torch.cuda.synchronize()
                            gr = torch.cuda.CUDAGraph()
                            with torch.cuda.graph(gr):
                                for _ in range(8):
                                    f()
                            for _ in range(5):
                                gr.replay()
                            torch.cuda.synchronize()
                            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                            e0.record()
                            for _ in range(100):
                                gr.replay()
                            e1.record()
                            torch.cuda.synchronize()
                            tr[parts] = round(e0.elapsed_time(e1) * 10, 1)
                        d2(kst, q1, Kc, Vc, t1, s1, Lt, sc, out, tau)
                        ph = (d2.opened_keys().float() / kst.n.sum(1)).tolist()
                        tr.update(NSPLIT=d2.NSPLIT, NE=d2.NE, opened_per_head=[round(x, 4) for x in ph],
                                  max_cluster_opened_per_prog=int(d2.CNT.max()))
                        key = f"b{bld}_tau{tau}_" + "_".join(f"{k}{x}" for k, x in dc.items())
                        res["timing"][key] = tr
                        print("timing", key, tr, flush=True)
            del st, kst, dec, Kc, Vc
            torch.cuda.empty_cache()
        os.makedirs(OUT, exist_ok=True)
        with open(f"{OUT}/kcheck_{tag}.json", "w") as f:
            json.dump(res, f, indent=1)
        vol.commit()
    return res


@app.local_entrypoint()
def kc(doc: str = "672864b4bb02136c067d916c", visits: str = "5,11,23,29,41", n_t: int = 48, taus: str = "0.01,0.03",
       builds: str = "0:0,0:128,16:128", dcfg: str = ""):
    import json
    r = kcheck.remote(doc=doc, visits=visits, n_t=n_t, taus=taus, builds=builds, dcfg=dcfg)
    print(json.dumps(r, indent=1)[:12000])


@app.function(image=image.add_local_python_source("mpa", "mpa_kernels"), gpu="H100!", cpu=4, memory=32768,
              volumes={"/vol": vol}, timeout=20 * 60)
def kprof(contexts: str = "131072,524288,1048576", configs: str = "", force: int = 38) -> dict:
    """Per-kernel graphed time (8 calls = 8 visits per graph) on synthetic summaries with a forced opened
    fraction (1/force of the clusters), for several launch configs; dense FlashDecode at the same length."""
    import json
    import sys

    import torch

    sys.path.insert(0, "/vol/repos/skylight-research/inkling")
    import inkling_fa as FA
    import mpa_kernels as MK

    cfgs = json.loads(configs) if configs else [{"cps": 128}, {"cps": 128, "stages_s": 1, "stages_o": 1},
                                                    {"cps": 128, "stages_o": 1, "bc": 128}, {"cps": 64, "stages_o": 1},
                                                    {"cps": 256, "stages_s": 1, "stages_o": 1, "bc": 128}]
    bf = torch.bfloat16
    res = {}

    def gt(fn, it=50):
        for _ in range(3):
            fn()
        torch.cuda.synchronize()
        gr = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gr):
            for _ in range(8):
                fn()
        for _ in range(3):
            gr.replay()
        torch.cuda.synchronize()
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        for _ in range(it):
            gr.replay()
        e1.record()
        torch.cuda.synchronize()
        return round(e0.elapsed_time(e1) * 1000 / it, 1)           # us for 8 visits

    for n in [int(c) for c in contexts.split(",")]:
        L0 = n - 64
        A_end = L0 - 1023
        g = torch.Generator(device="cuda").manual_seed(0)
        K = (torch.randn(8, n + 64, 128, device="cuda", generator=g) * 0.3).to(bf)
        V = (torch.randn(8, n + 64, 128, device="cuda", generator=g) * 0.3).to(bf)
        st = MK.MPAKernelState.synthetic(8, A_end - 128, 128, A_end, 64)
        q = (torch.randn(24, 128, device="cuda", generator=g)).to(bf)
        tb = (torch.randn(24, 1024, device="cuda", generator=g) * 0.1).to(bf)
        sk = torch.randn(24, device="cuda", generator=g).to(bf)
        L = torch.tensor([n], device="cuda")
        out = torch.empty(24, 128, dtype=bf, device="cuda")
        row = {"C": st.C}
        fd = FA.FlashDecode([0], 24, 128, "cuda")
        pb = torch.zeros(1, 24, n + 64, dtype=bf, device="cuda")
        try:
            row["dense_fd"] = gt(lambda: fd(q[None], K[None], V[None], pb, L, sk[None], out[None], 128 ** -0.5))
        except Exception as e:  # noqa: BLE001
            row["dense_fd"] = repr(e)[:300]
        for cf in cfgs:
            dec = MK.MPADecoder(8, 24, 128, st.C, **cf)
            key = "_".join(f"{k}{v}" for k, v in cf.items())
            r = {"NSPLIT": dec.NSPLIT, "NP": dec.NP}
            for parts in ("s", "o", "m", "som"):
                r[parts] = gt(lambda: dec(st, q, K, V, tb, sk, L, 128 ** -0.5, out, 0.01, force, parts))
            r["o_none"] = gt(lambda: dec(st, q, K, V, tb, sk, L, 128 ** -0.5, out, 0.01, 10 ** 9, "o"))
            r["opened_clusters_per_head"] = float(dec.opened_clusters().float().mean())
            r["opened_key_frac"] = round(float(dec.opened_keys().sum()) / float(st.n.sum()), 4)
            row[key] = r
            print(n, key, r, flush=True)
        row["bytes_ideal_us_8"] = round(8 * st.bytes_per_step(1.0 / force) / 3.0e6, 1)
        res[str(n)] = row
        print(n, row, flush=True)
        del K, V, st, pb
        torch.cuda.empty_cache()
    return res


@app.local_entrypoint()
def kp(contexts: str = "131072,524288,1048576", configs: str = "", force: int = 38):
    import json
    print(json.dumps(kprof.remote(contexts=contexts, configs=configs, force=force), indent=1))


@app.function(image=image, cpu=1, memory=2048, volumes={"/vol": vol}, timeout=5 * 60)
def lb2_analyze(tag: str = "main") -> dict:
    """Paired LongBench v2 summary: accuracy, agreement with dense, KL, McNemar vs dense, in-place operator error,
    opened fraction; overall and by length."""
    import glob
    import json
    import math

    recs = []
    for f in sorted(glob.glob(f"{OUT}/lb2_{tag}_s*.jsonl")):
        recs += [json.loads(l) for l in open(f)]
    modes = recs[0]["modes"]

    def binom_two_sided(b, c):
        n, k = b + c, min(b, c)
        if n == 0:
            return 1.0
        p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
        return min(1.0, 2 * p)

    def summarize(rs):
        out = {"n": len(rs)}
        for m in modes:
            acc = sum(r["direct"][m]["judge"] for r in rs) / len(rs)
            agree = sum(r["direct"][m]["pred"] == r["direct"]["dense"]["pred"] for r in rs) / len(rs)
            b = sum(r["direct"]["dense"]["judge"] and not r["direct"][m]["judge"] for r in rs)
            c = sum(r["direct"][m]["judge"] and not r["direct"]["dense"]["judge"] for r in rs)
            kl4 = sorted(r["direct"][m]["kl4"] for r in rs)
            o = {"acc": round(100 * acc, 1), "agree_dense": round(100 * agree, 1),
                 "kl4_mean": round(sum(kl4) / len(kl4), 4), "kl4_median": kl4[len(kl4) // 2],
                 "klV_mean": round(sum(r["direct"][m]["klV"] for r in rs) / len(rs), 4),
                 "top1V_same": round(100 * sum(r["direct"][m]["top1V_same"] for r in rs) / len(rs), 1),
                 "dense_only_right": b, "mode_only_right": c, "mcnemar_p": round(binom_two_sided(b, c), 3)}
            if m in rs[0].get("err", {}):
                lay = [x[1] for r in rs for x in r["err"][m].values()]
                hd = [x[0] for r in rs for x in r["err"][m].values()]
                o["layer_err"] = round(sum(lay) / len(lay), 4)
                o["head_err"] = round(sum(hd) / len(hd), 4)
                per_visit = {}
                for r in rs:
                    for v, x in r["err"][m].items():
                        per_visit.setdefault(v, []).append(x[1])
                o["layer_err_by_visit"] = {v: round(sum(x) / len(x), 4) for v, x in sorted(per_visit.items(), key=lambda t: int(t[0]))}
            if m in rs[0].get("opened", {}):
                op = [x for r in rs for x in r["opened"][m].values()]
                o["opened"] = round(sum(op) / len(op), 4)
            out[m] = o
        out["prefill_s"] = round(sum(r["prefill_s"] for r in rs) / len(rs), 1)
        out["build_s"] = round(sum(r["build_s"] for r in rs) / len(rs), 2)
        out["n_ctx_mean"] = round(sum(r["n_ctx"] for r in rs) / len(rs))
        return out

    res = {"all": summarize(recs)}
    for L in ("short", "medium", "long"):
        rs = [r for r in recs if r["length"] == L]
        if rs:
            res[L] = summarize(rs)
    for D in ("easy", "hard"):
        rs = [r for r in recs if r["difficulty"] == D]
        if rs:
            res[D] = summarize(rs)
    with open(f"{OUT}/lb2_{tag}_summary.json", "w") as f:
        json.dump(res, f, indent=1)
    vol.commit()
    return res


@app.local_entrypoint()
def lb2sum(tag: str = "main"):
    import json
    print(json.dumps(lb2_analyze.remote(tag=tag), indent=1))


@app.function(image=image.add_local_python_source("mpa", "mpa_kernels"), gpu="H100!", cpu=8, memory=65536,
              volumes={"/vol": vol}, timeout=45 * 60)
def dbench(contexts: str = "131072,524288,1048576", max_new: int = 1024, build: bool = True) -> dict:
    """Full graphed decode step of Inkling 2 Mini on the pd/inkling fast path (bench harness of the SSA blog / the
    certified-head run: fake cache at length L, CUDA graph of one step, 40 replays): dense, SSA 2% (v6), and MPA
    with synthetic summaries and forced opening patterns.  Plus the MPA build (k-means + moments) time per visit."""
    import json
    import os
    import sys
    import time
    import traceback

    sys.path.insert(0, "/vol/repos/skylight-research/inkling")
    import torch
    from transformers import StaticCache

    import inkling_fa as FA
    import inkling_fast as IF
    import inkling_rows as RW
    import lb2_local as L
    import mpa as MP
    import mpa_kernels as MK

    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    log = lambda *a: print(f"[{time.time() - t0:7.1f}s]", *a, flush=True)  # noqa: E731
    tag = time.strftime("%m%d_%H%M%S")
    res = {"gpu": torch.cuda.get_device_name(0), "build_s_per_visit": {}, "decode_ms": {}}

    def save():
        with open(f"{OUT}/dbench_{tag}.json", "w") as f:
            json.dump(res, f, indent=1, default=str)
        vol.commit()

    dev = "cuda"
    ctxs = [int(c) for c in contexts.split(",")]
    if build:
        for n in ctxs:
            g = torch.Generator(device=dev).manual_seed(0)
            K = torch.randn(8, n, 128, device=dev, generator=g).to(torch.bfloat16)
            V = torch.randn(8, n, 128, device=dev, generator=g).to(torch.bfloat16)
            X = torch.randn(8, 128, 128, device=dev, generator=g)
            Sqq = X @ X.transpose(1, 2) / 128
            for sub, nmax in ((0, 128), (16, 128)):
                try:
                    torch.cuda.synchronize()
                    t = time.time()
                    st = MP.MPAState(K, V, n - 64, Sqq, nbar=64, sub=sub, nmax=nmax)
                    torch.cuda.synchronize()
                    res["build_s_per_visit"][f"{n}_sub{sub}"] = round(time.time() - t, 2)
                    del st
                except Exception:  # noqa: BLE001
                    res["build_s_per_visit"][f"{n}_sub{sub}"] = traceback.format_exc()[-500:]
                torch.cuda.empty_cache()
            log("build", n, res["build_s_per_visit"])
            del K, V
            torch.cuda.empty_cache()
        save()

    model, tok = L.load_model()
    IF.install_fast(model)
    vol.commit()
    dummy = torch.randint(10, 50000, (1, 1024), device=dev)
    head_strides = [29, 24, 38, 79, 770, 625, 41, 53]       # real per-head opened fractions (doc 2, visit 23)
    variants = [("dense", None), ("ssa", None), ("mpa_heads", -1), ("mpa_u64", 64), ("mpa_u32", 32)]
    for L_ctx in ctxs:
        try:
            max_len = ((L_ctx + max_new + 15) // 16) * 16
            with torch.no_grad():
                IF.set_fast_decode(model, None, False)
                cache = StaticCache(config=model.config, max_cache_len=max_len)
                model(dummy, past_key_values=cache, use_cache=True, logits_to_keep=1)

                def reset():
                    for lyr in cache.layers:
                        if hasattr(lyr, "cumulative_length") and lyr.keys.shape[2] >= L_ctx:
                            lyr.cumulative_length.fill_(L_ctx)
                            lyr.cumulative_length_int = L_ctx

                reset()
                L0 = L_ctx - 64
                A_end = L0 - 1023
                states = {v: MK.MPAKernelState.synthetic(8, A_end - 128, 128, A_end, 64, seed=v)
                          for v in RW.FULL_VISITS}
                dec = MK.MPADecoder(8, 24, 128, states[RW.FULL_VISITS[0]].C)
                dec.FSTR.copy_(torch.tensor(head_strides, dtype=torch.int32))
                row = {"C": dec.C, "NSPLIT": dec.NSPLIT, "KO": dec.KO}
                for name, force in variants:
                    RW.Rows.uninstall()
                    rows = RW.Rows(cache, ["ssa" if name == "ssa" else "dense"], L0=L0, n_prompt=L_ctx,
                                   max_new=max_new, scaling=128 ** -0.5, budget=0.02, heavy_share=1.0 / 3.0,
                                   seed=42, fast="v6")
                    rows.install()
                    if force is not None:
                        hook = MK.MPAHook(cache, states, dec, tau=0.01, force=force)
                        hook.warm()
                        FA.STATE["decode_hook"] = hook
                    IF.set_fast_decode(model, cache, True)
                    g = RW.GraphedRowsDecode(model, cache, torch.tensor([[42]], device=dev), L_ctx, 64, 0.0)
                    for _ in range(4):
                        g.graph.replay()
                    torch.cuda.synchronize()
                    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    e0.record()
                    for _ in range(40):
                        g.graph.replay()
                    e1.record()
                    torch.cuda.synchronize()
                    ms = e0.elapsed_time(e1) / 40
                    row[name] = round(ms, 3)
                    row[name + "_tok_s"] = round(1000 / ms, 1)
                    if force is not None:
                        row[name + "_opened"] = round(float(dec.opened_keys().sum()) / float(states[47].n.sum()), 4)
                    del g, rows
                    RW.Rows.uninstall()
                    IF.linearize_ring_cache(cache, L_ctx + 48)
                    reset()
                    log("decode", L_ctx, name, row[name], row[name + "_tok_s"])
                row["peak_GB"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 1)
                res["decode_ms"][str(L_ctx)] = row
                log("decode", L_ctx, row)
                del cache, states, dec
                IF.set_fast_decode(model, None, False)
                torch.cuda.empty_cache()
                save()
        except Exception:  # noqa: BLE001
            RW.Rows.uninstall()
            IF.set_fast_decode(model, None, False)
            res["decode_ms"][f"{L_ctx}_error"] = traceback.format_exc()[-2500:]
            log(res["decode_ms"][f"{L_ctx}_error"])
            torch.cuda.empty_cache()
            save()
    res["total_s"] = round(time.time() - t0)
    save()
    return res


@app.local_entrypoint()
def db(contexts: str = "131072,524288,1048576", build: bool = True):
    import json
    print(json.dumps(dbench.remote(contexts=contexts, build=build), indent=1, default=str)[:20000])
