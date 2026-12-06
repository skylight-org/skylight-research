"""Dense LongBench v2 on Inkling 2 Mini (H100, pd/inkling fast graphed decode), run the official way
(THUDM/LongBench commit 2e00731, pred.py + prompts/0shot.txt), to reproduce the model card's 66.9% before
comparing sparse methods.

Official settings kept as is: prompts/0shot.txt (byte-identical), middle truncation of the filled prompt to
120,000 tokens (model2maxlen.json value for every open model), one user message and no system prompt (the chat
template then adds its default "Thinking effort level: 0.9", the same as effort "high"), temperature 0.1, answer
parsed from the answer text with the official extract_answer.  Thinking models "natively use CoT" on the official
leaderboard, with a 16K thinking budget for Qwen3: max_new = 16384 + 128 (128 = pred.py's answer tokens).
Unparseable or unfinished answers score 0, as in result.py.  One JSON line per question, resumable; questions
in a fixed stratified order, so any prefix is representative and a later run extends it to all 503.

    modal run --detach dense_lb2_modal.py::dr --order official --n 150 --shards 4 --tag official
    modal run dense_lb2_modal.py::drsum --tag official
"""

import modal

from sm90_image import image as _img

app = modal.App("inkling-dense-lb2")
vol = modal.Volume.from_name("inkling-workspace")
image = _img.add_local_python_source("sm90_image")
OUT = "/vol/results/lb2_dense"
EOS = 200006


@app.function(image=image, gpu="H100!", cpu=8, memory=65536, volumes={"/vol": vol}, timeout=40 * 60)
def dense_reason(shard: int, nshard: int, n: int, tag: str, effort: str = "high", max_new: int = 16384 + 128,
                 temperature: float = 0.1, ctx: int = 120000, deadline_s: int = 37 * 60, seed: int = 0,
                 order: str = "pick") -> dict:
    import json
    import os
    import sys
    import time
    import traceback

    sys.path.insert(0, "/vol/repos/skylight-research/inkling")
    import torch
    from transformers import StaticCache

    import inkling_fast as IF
    import inkling_rows as RW
    import lb2_local as L

    t00 = time.time()
    log = lambda *a: print(f"[{time.time() - t00:7.1f}s]", *a, flush=True)  # noqa: E731
    os.makedirs(OUT, exist_ok=True)
    path = f"{OUT}/{tag}_s{shard}.jsonl"
    done = {json.loads(l)["_id"] for l in open(path)} if os.path.exists(path) else set()
    data_dir = L._data_dir(ctx, "high")
    if order == "official":
        metas = L._stratified_order(json.load(open(f"{data_dir}/meta.json")), seed=42)[:n][shard::nshard]
    else:
        metas = L._pick(data_dir, n, seed=seed)[shard::nshard]
    model, tok = L.load_model()
    IF.install_fast(model)
    dev = "cuda"
    n_new = 0
    for i, m in enumerate(metas):
        if m["_id"] in done:
            continue
        nt0 = m["n_ctx"] + m["n_q"]
        worst = 30 + nt0 / 4000 + max_new / (60 if nt0 > 500000 else 100 if nt0 > 200000 else 150)
        if time.time() - t00 + worst > deadline_s:
            log("deadline: skip", m["_id"], nt0)
            continue
        rec = {k: m[k] for k in ("_id", "domain", "difficulty", "length", "answer")}
        try:
            ids, n_ctx = L.prompt_ids(tok, m, effort, data_dir)
            nt = len(ids)
            rec.update(n_prompt=nt, n_ctx=n_ctx, effort=effort, max_new=max_new, temperature=temperature, ctx=ctx)
            torch.manual_seed(seed * 1000 + i)
            with torch.no_grad():
                IF.set_fast_decode(model, None, False)
                RW.Rows.uninstall()
                cache = StaticCache(config=model.config, max_cache_len=((nt + max_new + 64 + 15) // 16) * 16)
                x = torch.tensor(ids, device=dev)[None]
                torch.cuda.synchronize()
                t = time.time()
                for s in range(0, n_ctx, 8192):
                    model(x[:, s:min(s + 8192, n_ctx)], past_key_values=cache, use_cache=True, logits_to_keep=1)
                torch.cuda.synchronize()
                rec["prefill_s"] = round(time.time() - t, 2)
                rows = RW.Rows(cache, ["dense"], L0=n_ctx, n_prompt=nt, max_new=max_new, scaling=128 ** -0.5,
                               budget=0.02, heavy_share=1.0 / 3.0, seed=0, fast="v6")
                rows.install()
                for a in range(n_ctx, nt, 1024):
                    lg = model(x[:, a:min(a + 1024, nt)], past_key_values=cache, use_cache=True,
                               logits_to_keep=1).logits[:, -1]
                first = RW.sample_first(lg, temperature)
                IF.set_fast_decode(model, cache, True)
                g = RW.GraphedRowsDecode(model, cache, first, nt, max_new, temperature)
                torch.cuda.synchronize()
                t = time.time()
                steps = g.run_until([EOS], burst=64)
                torch.cuda.synchronize()
                rec["decode_s"] = round(time.time() - t, 2)
                rec["decode_steps"] = steps
                rec["tok_s"] = round(steps / max(rec["decode_s"], 1e-6), 1)
                toks = g.tokens[0, :steps].tolist()
                r = L.parse(tok, toks)
                r["judge"] = r["pred"] == m["answer"]
                cut = toks.index(EOS) if EOS in toks else len(toks)
                r["tail"] = tok.decode(toks[max(0, cut - 400):cut], skip_special_tokens=False)[-1500:]
                rec["dense"] = r
                del g, rows, cache
            RW.Rows.uninstall()
            IF.set_fast_decode(model, None, False)
            torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            RW.Rows.uninstall()
            IF.set_fast_decode(model, None, False)
            torch.cuda.empty_cache()
            rec["error"] = traceback.format_exc()[-2500:]
            log("ERROR", rec["error"][-1200:])
        with open(path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        vol.commit()
        n_new += 1
        d = rec.get("dense", {})
        log(m["_id"], m["length"], rec.get("n_prompt"), {k: rec.get(k) for k in ("prefill_s", "decode_s", "tok_s")},
            "pred", d.get("pred"), "ans", m["answer"], "n_gen", d.get("n_gen"), "n_think", d.get("n_think"),
            "finished", d.get("finished"))
    return {"shard": shard, "new": n_new, "path": path, "s": round(time.time() - t00)}


@app.function(image=image, cpu=1, memory=2048, volumes={"/vol": vol}, timeout=5 * 60)
def dense_summary(tag: str) -> dict:
    import glob
    import json

    recs = [json.loads(l) for f in sorted(glob.glob(f"{OUT}/{tag}_s*.jsonl")) for l in open(f)]
    ok = [r for r in recs if "dense" in r]

    def summ(rs):
        if not rs:
            return {"n": 0}
        d = [r["dense"] for r in rs]
        gens = sorted(x["n_gen"] for x in d)
        return {"n": len(rs), "acc": round(100 * sum(x["judge"] for x in d) / len(d), 1),
                "finished": sum(x["finished"] for x in d), "no_answer": sum(x["pred"] is None for x in d),
                "n_gen_median": gens[len(gens) // 2], "n_gen_max": gens[-1],
                "n_gen_mean": round(sum(gens) / len(gens)),
                "gpu_s_mean": round(sum(r["prefill_s"] + r["decode_s"] for r in rs) / len(rs), 1),
                "tok_s_mean": round(sum(r["tok_s"] for r in rs) / len(rs), 1)}

    res = {"all": summ(ok), "errors": len(recs) - len(ok)}
    for k in ("short", "medium", "long"):
        res[k] = summ([r for r in ok if r["length"] == k])
    res["per_q"] = [(r["_id"], r["length"], r["n_prompt"], r["dense"]["pred"], r["answer"], r["dense"]["n_gen"],
                     r["dense"]["finished"]) for r in ok]
    return res


@app.local_entrypoint()
def dr(n: int = 12, shards: int = 3, tag: str = "pilot_high", effort: str = "high", max_new: int = 16384 + 128,
       temperature: float = 0.1, ctx_len: int = 120000, order: str = "pick"):
    for r in dense_reason.starmap([(s, shards, n, tag, effort, max_new, temperature, ctx_len, 37 * 60, 0, order)
                                   for s in range(shards)]):
        print(r)


@app.local_entrypoint()
def drsum(tag: str = "pilot_high"):
    import json
    print(json.dumps(dense_summary.remote(tag), indent=1, default=str))
