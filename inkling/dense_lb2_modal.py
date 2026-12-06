"""Dense LongBench v2 on Inkling 2 Mini (H100, pd/inkling fast graphed decode), run the official way
(THUDM/LongBench commit 2e00731, pred.py + prompts/0shot.txt), to reproduce the model card's 66.9% before
comparing sparse methods.

Official settings kept as is: prompts/0shot.txt (byte-identical), middle truncation of the filled prompt to
120,000 tokens (model2maxlen.json value for every open model), one user message and no system prompt (the chat
template then adds its default "Thinking effort level: 0.9", the same as effort "high"), temperature 0.1, answer
parsed from the answer text with the official extract_answer.  Thinking models "natively use CoT" on the official
leaderboard, with a 16K thinking budget for Qwen3: 16,384 thinking tokens + 128 answer tokens (pred.py's).
Unparseable or unfinished answers score 0, as in result.py.  One JSON line per question, resumable; questions
in a fixed stratified order, so any prefix is representative and a later run extends it to all 503.

Thinking budget: if the model has not closed its thinking after 16,384 generated tokens, the harness appends the
model's own thinking/answer boundary <|end_message|><|message_model|><|content_text|> and lets it write up to 128
answer tokens (what a 16K thinking budget means for Qwen3).

--method picks the attention of the 8 full-attention visits from the first question token on (the context is
prefilled densely for every method, the SSA paper's protocol): dense, ssa (2%, v6 kernels), pqc, or mpa<tau> (e.g.
mpa0.01: multipole attention, clusters built from the real prefilled cache, question through the reference, every
generated token through the MPA decode kernels inside the CUDA graph).  Every forced boundary token and every
generated token goes through the same decode_hook as the rest of the generation.

    modal run --detach dense_lb2_modal.py::dr --order official --n 503 --shards 6 --tag forced
    modal run --detach dense_lb2_modal.py::dr --order official --n 503 --shards 6 --tag mpa001 --method mpa0.01
    modal run dense_lb2_modal.py::drsum --tag forced
"""

import modal

from sm90_image import image as _img

app = modal.App("inkling-dense-lb2")
vol = modal.Volume.from_name("inkling-workspace")
image = _img.add_local_python_source("sm90_image", "mpa", "mpa_kernels", "mpa_gen")
OUT = "/vol/results/lb2_dense"
EOS = 200006


def _generate(g, think: int, answer: int, bnd, endm: int, burst: int = 64):
    """Decode with a thinking budget on a GraphedRowsDecode (B = 1). Up to `think` tokens; if neither EOS nor the end
    of the thinking message appeared, feed the boundary tokens (each one replay of the same graph, with the sampled
    token overwritten) and let the model write up to `answer` tokens. Returns (tokens generated, forced?)."""
    import torch

    def adv(limit: int) -> bool:
        while g.n_done < limit:
            k = min(burst, limit - g.n_done)
            for _ in range(k):
                g.graph.replay()
            g.n_done += k
            if bool((g.tokens[0, :g.n_done] == EOS).any()):
                return True
        return False

    if adv(think):
        return g.n_done, False
    if bool((g.tokens[0, :think] == endm).any()):                     # thinking closed: let the answer finish
        adv(think + answer)
        return g.n_done, False
    for b in bnd:                                                      # ids holds the last sampled, unfed token
        g.graph.replay()
        g.n_done += 1
        g.tokens[0, g.n_done - 1] = b
        g.ids[0, 0] = b
    torch.cuda.synchronize()
    adv(g.n_done + answer)
    return g.n_done, True


@app.function(image=image, gpu="H100!", cpu=8, memory=65536, volumes={"/vol": vol}, timeout=40 * 60)
def dense_reason(shard: int, nshard: int, n: int, tag: str, effort: str = "high", think: int = 16384,
                 answer: int = 128, temperature: float = 0.1, ctx: int = 120000, deadline_s: int = 37 * 60,
                 seed: int = 0, order: str = "pick", method: str = "dense") -> dict:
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

    use_mpa = method.startswith("mpa")
    if use_mpa:
        import mpa_gen as MG
    else:
        assert method in ("dense", "ssa", "pqc"), method
    t00 = time.time()
    log = lambda *a: print(f"[{time.time() - t00:7.1f}s]", *a, flush=True)  # noqa: E731
    os.makedirs(OUT, exist_ok=True)
    path = f"{OUT}/{tag}_s{shard}.jsonl"
    done = {json.loads(l)["_id"] for l in open(path)} if os.path.exists(path) else set()
    data_dir = L._data_dir(ctx, "high")
    if order == "official":
        metas = L._stratified_order(json.load(open(f"{data_dir}/meta.json")), seed=42)[:n][shard::nshard]
    elif order == "short":                                                    # smoke tests: shortest prompts
        mm = json.load(open(f"{data_dir}/meta.json"))
        mm = list(mm.values()) if isinstance(mm, dict) else mm
        metas = sorted(mm, key=lambda m: m["n_ctx"] + m["n_q"])[:n][shard::nshard]
    else:
        metas = L._pick(data_dir, n, seed=seed)[shard::nshard]
    model, tok = L.load_model()
    IF.install_fast(model)
    dev = "cuda"
    bnd = tok.encode("<|end_message|><|message_model|><|content_text|>", add_special_tokens=False)
    endm = bnd[0]
    max_new = think + len(bnd) + answer + 2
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
            rec.update(n_prompt=nt, n_ctx=n_ctx, effort=effort, think_budget=think, answer_budget=answer,
                       temperature=temperature,
                       ctx=ctx, method=method)
            torch.manual_seed(seed * 1000 + i)
            with torch.no_grad():
                IF.set_fast_decode(model, None, False)
                RW.Rows.uninstall()
                cache = StaticCache(config=model.config, max_cache_len=((nt + max_new + 64 + 15) // 16) * 16)
                x = torch.tensor(ids, device=dev)[None]
                mpa_on = use_mpa and MG.MPAGen.fits(n_ctx)
                spy = MG.SqqSpy() if mpa_on else None
                FA.STATE["row_hook"] = spy
                torch.cuda.synchronize()
                t = time.time()
                try:
                    for s in range(0, n_ctx, 8192):
                        model(x[:, s:min(s + 8192, n_ctx)], past_key_values=cache, use_cache=True, logits_to_keep=1)
                finally:
                    FA.STATE["row_hook"] = None
                torch.cuda.synchronize()
                rec["prefill_s"] = round(time.time() - t, 2)
                t = time.time()
                if mpa_on:
                    gen = MG.MPAGen(cache, n_ctx, spy.per_kv(8), tau=float(method[3:]))
                    gen.install_question()
                    rec["mpa_C"] = sorted(set(gen.C.values()))
                else:
                    rows = RW.Rows(cache, ["dense" if use_mpa else method], L0=n_ctx, n_prompt=nt, max_new=max_new,
                                   scaling=128 ** -0.5, budget=0.02, heavy_share=1.0 / 3.0, seed=0, fast="v6")
                    rows.install()
                rec["method_used"] = method if (mpa_on or not use_mpa) else "dense (too short for mpa)"
                for a in range(n_ctx, nt, 1024):
                    lg = model(x[:, a:min(a + 1024, nt)], past_key_values=cache, use_cache=True,
                               logits_to_keep=1).logits[:, -1]
                first = RW.sample_first(lg, temperature)
                if mpa_on:
                    gen.install_decode()
                    rec["mpa_q_opened"] = gen.question_opened()
                torch.cuda.synchronize()
                rec["build_s"] = round(time.time() - t, 2)
                IF.set_fast_decode(model, cache, True)
                g = RW.GraphedRowsDecode(model, cache, first, nt, max_new, temperature)
                torch.cuda.synchronize()
                t = time.time()
                steps, forced = _generate(g, think, answer, bnd, endm)
                torch.cuda.synchronize()
                rec["decode_s"] = round(time.time() - t, 2)
                rec["decode_steps"] = steps
                rec["tok_s"] = round(steps / max(rec["decode_s"], 1e-6), 1)
                if mpa_on:
                    rec["mpa_last_opened"] = gen.decode_opened()
                toks = g.tokens[0, :steps].tolist()
                r = L.parse(tok, toks)
                r["judge"] = r["pred"] == m["answer"]
                r["forced"] = forced
                cut = toks.index(EOS) if EOS in toks else len(toks)
                r["tail"] = tok.decode(toks[max(0, cut - 400):cut], skip_special_tokens=False)[-1500:]
                rec["gen"] = r
                del g, cache
                rows = gen = None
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
        d = rec.get("gen", {})
        log(m["_id"], m["length"], rec.get("n_prompt"),
            {k: rec.get(k) for k in ("prefill_s", "build_s", "decode_s", "tok_s", "mpa_q_opened", "mpa_last_opened")},
            "pred", d.get("pred"), "ans", m["answer"], "n_gen", d.get("n_gen"), "n_think", d.get("n_think"),
            "finished", d.get("finished"), "forced", d.get("forced"))
    return {"shard": shard, "new": n_new, "path": path, "s": round(time.time() - t00)}


@app.function(image=image, gpu="H100!", cpu=8, memory=65536, volumes={"/vol": vol}, timeout=15 * 60)
def smoke(method: str = "mpa0.01", n: int = 2, think: int = 256, answer: int = 32, tag: str = "smoke") -> dict:
    """Plumbing test on the n shortest prompts with a tiny thinking budget (forces the answer path)."""
    return dense_reason.local(0, 1, n, f"{tag}_{method}", "high", think, answer, 0.1, 120000, 12 * 60, 0, "short",
                              method)


@app.function(image=image, cpu=1, memory=2048, volumes={"/vol": vol}, timeout=5 * 60)
def dense_summary(tag: str) -> dict:
    import glob
    import json

    recs = [json.loads(l) for f in sorted(glob.glob(f"{OUT}/{tag}_s*.jsonl")) for l in open(f)]
    for r in recs:
        if "dense" in r and "gen" not in r:
            r["gen"] = r["dense"]
    ok = [r for r in recs if "gen" in r]

    def summ(rs):
        if not rs:
            return {"n": 0}
        d = [r["gen"] for r in rs]
        gens = sorted(x["n_gen"] for x in d)
        return {"n": len(rs), "acc": round(100 * sum(x["judge"] for x in d) / len(d), 1),
                "finished": sum(x["finished"] for x in d), "forced": sum(x.get("forced", False) for x in d),
                "no_answer": sum(x["pred"] is None for x in d),
                "n_gen_median": gens[len(gens) // 2], "n_gen_max": gens[-1],
                "n_gen_mean": round(sum(gens) / len(gens)),
                "gpu_s_mean": round(sum(r["prefill_s"] + r["decode_s"] for r in rs) / len(rs), 1),
                "tok_s_mean": round(sum(r["tok_s"] for r in rs) / len(rs), 1)}

    res = {"all": summ(ok), "errors": len(recs) - len(ok)}
    for k in ("short", "medium", "long"):
        res[k] = summ([r for r in ok if r["length"] == k])
    for k in ("easy", "hard"):
        res[k] = summ([r for r in ok if r["difficulty"] == k])
    res["per_q"] = [(r["_id"], r["length"], r["n_prompt"], r["gen"]["pred"], r["answer"], r["gen"]["n_gen"],
                     r["gen"]["finished"], r["gen"].get("forced")) for r in ok]
    return res


@app.local_entrypoint()
def dr(n: int = 12, shards: int = 3, tag: str = "pilot_high", effort: str = "high", think: int = 16384,
       answer: int = 128, temperature: float = 0.1, ctx_len: int = 120000, order: str = "pick", method: str = "dense",
       deadline_min: int = 37):
    for r in dense_reason.starmap([(s, shards, n, tag, effort, think, answer, temperature, ctx_len, deadline_min * 60,
                                    0, order, method) for s in range(shards)]):
        print(r)


@app.local_entrypoint()
def drsum(tag: str = "pilot_high"):
    import json
    print(json.dumps(dense_summary.remote(tag), indent=1, default=str))


@app.local_entrypoint()
def sm(method: str = "mpa0.01", n: int = 2, think: int = 256, answer: int = 32, tag: str = "smoke"):
    print(smoke.remote(method, n, think, answer, tag))
    import json
    print(json.dumps(dense_summary.remote(f"{tag}_{method}"), indent=1, default=str))
