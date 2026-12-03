# Decoding Inkling 2 Mini at a million tokens

This note is about one question: once the prompt is already long, how fast can Inkling 2 Mini produce the next token, and what changes if the eight full-attention reads no longer scan the whole history.

Everything below is batch size 1, greedy decode, on one NVIDIA H100 80GB (HBM3, 132 SMs, 3.35 TB/s). The weights are the shipped Thinking Machines checkpoint, `thinkingmachines/Inkling-2-Mini`. We do not requantize them. The sliding-window layers stay exact. The sparse rule on the full-attention layers is stratified product-quantization importance sampling at a 2% budget, the same rule at every context length. The only thing that changes between the two columns in the tables is whether those eight visits read every key or a sampled subset.

<!-- image: two-column decode, same prompt, dense vs SSA, with tok/s -->

## What the regular model does

Inkling 2 Mini is a decoder-only transformer with a loop in the middle. There are 24 layers of weights. Layers 6 through 17 are applied three times, so a token goes through 48 layer applications: 6 layers before the loop, 12 loop layers times 3 passes, and 6 layers after the loop. The published count is 26.4B parameters and 3.4B active, about 5.4B effective active parameters once the extra loop passes are counted. Each extra pass is roughly another billion active parameters, because the same expert and attention weights are read again.

The hidden size is 2304. The MoE intermediate size is 1152, which is unusually narrow relative to the hidden size. Every layer routes each token to 8 of 128 experts. There is no shared expert. Attention is grouped-query: 24 query heads, 8 key/value heads, head dimension 128. The unpadded vocabulary is 200,058. The context the checkpoint is built for is 1,048,576 tokens.

Attention is hybrid. A layer is a full-attention layer when its index satisfies `(i + 1) % 6 == 0`, and a sliding-window layer otherwise. That is layers 5, 11, 17, and 23. Unrolling the loop, those four layers become eight full-attention visits, because layers 11 and 17 run on every pass and each pass has its own KV cache. The other forty visits are sliding window, with a window of 1024. So a normal decode step is not “48 layers of global attention.” It is forty local reads and eight global reads. At long context, those eight reads are the part that grows with the prompt.

<!-- image: 48 visits unrolled. Mark the 8 full-attention visits: layer 5 once, layers 11 and 17 on each of 3 passes, layer 23 once. -->

### One layer

A sliding or full layer does the same surrounding work. Queries, keys, and values are separate projections. Keys and values pass through a short causal convolution (kernel size 4) before they are written into the cache. Queries on the full-attention path are log-scaled with position:

```
tau = 1 + 0.1 * log(max((position + 1) / 8192, 1))
```

and clipped in L2. The model does not use RoPE. Position enters as a relative bias: a learned table of extent 1024, gathered by `query_position - key_position`, and forced to zero outside that band. There is also a per-head attention sink, a learned logit added into the softmax so the head can put mass on nothing.

The attention output is gated. A sigmoid projection of the layer input multiplies the attention result, and a second linear maps it back to 2304. Then the MoE block runs: a router GEMV over 128 experts, top-8, and the gate/up and down projections of those eight experts. Experts are stored packed. Layers 0–19 are NVFP4. Layers 20–23 are MXFP8. Those are the native checkpoint formats. Decode never unpacks them into bf16. The lm_head stays bf16, shape `[200058, 2304]`.

Every six layers is an attention-residual block boundary. The block keeps the hidden state from the boundary and mixes it back in later, so the residual stream is not a single skip from the block input. Inside the loop, passes 2 and 3 do not continue from the previous pass’s hidden state. They restart from the pre-loop state and receive a message: a low-rank mix of the previous pass’s block states and final hidden state, one message per loop layer. That message path is three small GEMVs (down to rank 64, up, then RMSNorm). It runs on every one of the 48 visits in our fused decode, because the fast path batches the loop messages and still applies the same gate on the non-loop visits that need it.

After the post-loop layers, a final block-attention residual and a final RMSNorm feed the lm_head. Softcap on the logits is 30.

### Why a long prompt is slow

Decode at batch 1 is a memory problem. Each weight byte is loaded once per token and produces about one multiply-accumulate. The H100’s ridge point for bf16 is on the order of a few hundred FLOPs per byte. A GEMV is near one. Tensor Cores sit idle. The step time is the bytes that have to come from HBM, plus the launches that are too small to fill the memory pipe.

Two traffic sources grow with context, and only one of them is optional.

The KV cache of a full-attention visit is `8 heads * 128 dims * 2 bytes * 2 (K and V) = 4096` bytes per token. At 1,048,576 tokens that is about 4.1 GB per visit. Eight visits is about 33 GB of KV read on every generated token, before a single weight is counted. Sliding-window visits do not pay this. Their read is capped at 1024 tokens, about 4 MB per visit.

The weights do not grow with context, but they are re-read every token because they do not fit in the 50 MB L2. A rough accounting of the bytes that move on every token, whether the prompt is 4k or 1M:

- Non-MoE projections, forty-eight visits. Q, K, V, the gated output, the router, and the message gate are on the order of 40 MB per visit, and the twelve loop layers are loaded three times because a second pass does not find them still in L2. Call this about 2 GB.
- MoE, top-8 of 128. Gate+up and down for an NVFP4 expert are about 1.3 MB each. Eight experts times forty-four NVFP4 visits, plus scales, is about 1 GB. The four MXFP8 visits are smaller in count and larger per byte.
- The lm_head is `200058 * 2304 * 2` bytes, about 922 MB, every token.

That is a bit over 4 GB of compulsory traffic, about 1.2 ms at the full 3.35 TB/s. The measured dense step is much slower than that because of the KV reads and because most of the GEMVs are too small to hit peak. The lm_head, which is one big contiguous matrix, does hit it: 287 µs, about 3.2 TB/s, 95% of HBM. A 2304-wide QKV projection does not.

Measured dense decode, CUDA graph, after warmup:

| context | ms / token | tok/s |
|---|---:|---:|
| 131,072 | 5.59 | 179 |
| 262,144 | 6.97 | 144 |
| 524,288 | 9.64 | 104 |
| 1,048,576 | 15.00 | 67 |

The slope is the eight full-attention visits. From half a million tokens to a million, dense loses almost 40 tok/s. Nothing in the MoE or the lm_head changed between those two rows.

<!-- image: stacked bar of one dense token at 1M. KV reads vs weights vs lm_head. -->

## What we change, and what we leave alone

Sparse attention replaces the eight full-attention visits. The other forty visits still read their 1024-token window exactly. The MoE still routes to the same eight experts and still multiplies the packed NVFP4 or MXFP8 weights. The relative bias, the sinks, the short convolution, the gated output, the loop messages, and the lm_head are the same kernels in both columns. A side-by-side run is the same prompt, the same weights, and the same greedy sampler. The caches differ only in that the sparse row never materializes a dense attention score over the full history.

The budget is 2% of the prompt length. One third of that budget is “heavy” keys, kept with weight 1. The other two thirds are importance samples. On top of the budget, the first 128 keys (the sink) and the most recent 128 keys (the local window) are always included, also with weight 1. Concretely:

| context tokens `n` | heavy `k_h` | samples `m` | selected keys `S` |
|---|---:|---:|---:|
| 524,352 | 3,495 | 6,991 | 10,742 |
| 1,048,640 | 6,990 | 13,981 | 21,227 |

`S = 128 + 128 + k_h + m`. The 2% is why `S` doubles when the prompt doubles. Scoring the history does not double. Reading the selected keys does. That distinction is the whole design.

## How a key gets a score without looking at a million keys

Product quantization, then a counting sort.

Each key vector of dimension 128 is split into two subvectors of 64. After the prompt is prefilled, Lloyd k-means (10 iterations, Euclidean) fits 64 centroids to each subvector, independently per KV head. Every key becomes two 6-bit codes. A code pair is an integer in `0 … 4095`.

The approximate inner product of a query with a key is the sum of two lookups: the query’s first half against centroid `c0`, plus the query’s second half against centroid `c1`. Computing that table is one small GEMM, `2 * 64` dots of length 64, per head. After that, any key’s PQ score is `table[c0] + table[64 + c1]`, an O(1) gather.

For keys far from the query this is the entire score. “Far” means distance at least 1024, which is exactly the band where Inkling’s relative position bias is defined to be zero. Those keys are counting-sorted once, after prefill, into 4096 buckets. The sort is stable. We store, per KV head, the permutation and the bucket starts. A query never touches those keys individually. It scores the 4096 buckets. The bucket weight is the number of keys that landed in it.

Keys inside the bias band are different, because the true logit really does depend on the exact distance. Those keys, plus the tokens generated after the prompt, are scored one by one: PQ lookup plus the relative bias, weight 1. At the first generated token that band is about a thousand keys. The item list the selector sees is

```
ni = 4096  +  max(position - A_end - 128 + 1, 0)
A_end = prompt_length - 1024
```

which is 5,057 at the start of generation and does not depend on whether the prompt was 128k or 1M. The million older keys are already inside the 4096 counts. Over a long generation the band grows, because new keys are exact until they fall more than 1024 tokens behind the query. The buffer is sized for 16,384 new tokens, so the item list tops out around 21,000. Selection cost follows that list. It does not follow the original context length.

<!-- image: prompt laid out left to right. Sink, bulk in 4096 buckets, 1024-token bias band, local window of 128. Query arrow only into the band and the buckets. -->

## The sampler

The selector is importance sampling with two strata, per query head.

Stratum one takes the `k_h` largest scores and keeps them with weight 1. Stratum two draws `m` keys with replacement from the softmax of the remaining scores and keeps each distinct draw with weight `1 / pi`, where `pi = 1 - (1 - p)^m` and `p` is that key’s softmax probability. That is the inclusion probability of a with-replacement draw, so the weighted attention is an unbiased estimate of the full softmax attention, in the sense of the SSA estimator. The sink and the local window are concatenated in front and are not part of either stratum.

Two implementation details make this match the math without paying for a million-way softmax.

First, a draw that lands in a bucket picks a key uniformly inside the bucket. Because every key in the bucket has the same PQ score and the same bias (zero), drawing a bucket with probability proportional to `count * exp(score)` and then a uniform member is the same distribution as drawing the keys. The permutation from the counting sort makes the uniform pick an index calculation: `perm[bucket_start + offset]`.

Second, the top-k and the draws run over items, not over tokens. An item is either one of 4096 buckets or one key in the exact band. At the start of generation that is about 5,000 items. The heavy set and the samples are still `k_h + m` keys, which is the 2% budget. A heavy hit that lands in a bucket consumes one slot and one uniform offset inside that bucket. The binary search that turns “the j-th unit of mass” into an item walks the item list, a few thousand entries, not the prompt.

Sampling uses Philox, so the draws are deterministic given the seed and are legal inside a CUDA graph. There is no host-side random call on the decode path.

Attention then gathers K and V only at the selected positions and runs a weighted softmax. The per-key weight is added in log space (`log2(weight)`), and the head’s sink logit is mixed in at the merge. GQA is ordinary: three query heads share a KV head, but they do not share a selected set, so each head gathers its own keys.

## The decode step, as it actually runs

Prefill is unchanged and dense. It writes the real K and V, then the sparse state is built once: k-means, codes, counting sort, bucket counts. At a million tokens that construction took a couple of seconds. It is not in the tok/s number.

Decode is one CUDA graph per mode. The graph is captured around a single forward and replays it. The position lives in a device tensor that the graph increments. Kernels that need to know how many items are active read that tensor on device. They cannot ask the host, because a host read breaks capture, and they cannot trust the launch configuration, because the launch is frozen at capture time.

That constraint is why the selector is two kernels that both get launched when a single graph will cross a size boundary. The small kernel is one CTA of 1024 threads and is correct while the item list is at most 6,144. The large kernel is a Hopper cluster of 4 CTAs and covers up to about 24,000 items. Each returns immediately outside its range, and only the one that does the work advances the Philox seed. A short benchmark graph, captured at a known position with a known step limit, launches only the kernel it will need. A long generation from the start of the prompt launches both, and stays correct as the band grows. Getting this wrong looks like a fast kernel and a silently truncated sample.

The graph contains the whole token, not just attention:

1. Embedding of the new token id.
2. For each of 48 visits: QKV projections, short conv, cache write, attention (sliding or sparse), gated output, router, NVFP4 or MXFP8 MoE, residuals, and the message gate where the loop needs it.
3. Final residual and RMSNorm.
4. lm_head, then argmax.

Sliding-window attention is a ring of 1024. The write and the split over the window are a Triton kernel. The merge of that split is also Triton. It is faster than the CUDA merge we tried, and it is left alone. Everything on the sparse path is CUDA, compiled for `sm_90`: select, slot fill, the split K/V gather, the attention merge, the exponential blocks for the sampler, and the assignment of codes to keys written during decode.

The MoE kernels read the packed weights directly. An NVFP4 gate+up row is 4-bit values plus fp8 block scales. The kernel dequantizes into registers, dots against the activation (which is permuted once into shared memory), applies the tanh softcaps from the config (`gate` 4, `up` 25), and writes the SiLU-style product. The down projection fuses the expert reduce, the short convolution on the MoE stream, and the residual add. MXFP8 visits are the same shape with a different dequant.

## Where a token’s time goes

At 524,288 tokens of context, the sparse step is 5.08 ms, 197 tok/s. The dense step on the same graph harness is 9.64 ms, 104 tok/s. Kernel self-times for the sparse step, eight full-attention visits and forty sliding visits:

| piece | µs | launches | note |
|---|---:|---:|---|
| MoE gate+up, NVFP4 | 556 | 44 | top-8 experts, scattered rows |
| QKV, three separate GEMVs fused into one launch | 429 | 28 | bf16, width a few thousand |
| sparse attention gather | 415 | 8 | 10,742 keys per head |
| MoE down + conv + residual | 396 | 44 | |
| gated output projection | 343 | 40 | plus 70 µs on the other 8 |
| other bf16 GEMVs | 306 | 20 | |
| lm_head | 287 | 1 | 95% of HBM peak |
| SSA select | 241 | 8 | 5,057 items, 1-CTA kernel |
| sliding-window read | 187 | 40 | ring of 1024 |
| message gate (down, up, RMSNorm) | 430 | 48 each | three small kernels |
| router GEMV + top-8 | 273 | 48 each | 128-way, latency bound |
| SSA slot fill | 124 | 8 | searches and draws |
| attention residuals | 364 | ~100 | |
| sliding-window merge | 73 | 40 | Triton |

The sparse attention kernels are about 0.8 ms of the 5.1 ms. The rest is the model that both modes share. This is why a perfect sparse attention kernel would not double the speed again. Removing the entire gather, select, and slot fill would turn 5.08 ms into about 4.3 ms. The MoE and the projections would still be there.

At 1,048,576 tokens the shared kernels do not move. The two that scale with the budget do.

| | 524k | 1,048,576 |
|---|---:|---:|
| sparse attention gather | 415 µs | 814 µs |
| slot fill | 124 µs | 257 µs |
| select | 241 µs | 242 µs |
| full sparse step | 5.08 ms (197 tok/s) | 5.63 ms (178 tok/s) |
| full dense step | 9.64 ms (104 tok/s) | 15.00 ms (67 tok/s) |
| sparse / dense | 1.90× | 2.67× |

Select is flat because the item list at the first generated token is 5,057 in both rows. The gather doubles because `S` doubled, from 10.7k keys to 21.2k. The slot fill doubles because it does one binary search per heavy key and one Philox draw per sample.

VRAM for the sparse run at the maximum context is 57 GB of the 80. The dense run is 55 GB. The cache, not the sparse index, is the resident set. Codes are two bytes per key per KV head. The bucket permutation is an int32 per historical key. Neither is close to the KV cache.

<!-- image: tok/s vs context, two curves, dense falling, SSA nearly flat. Points at 131k, 262k, 524k, 1M. -->

The same comparison at the shorter lengths, same harness:

| context | dense | sparse | ratio |
|---|---:|---:|---:|
| 131,072 | 179 tok/s | 210 tok/s | 1.17× |
| 262,144 | 144 tok/s | 207 tok/s | 1.44× |
| 524,288 | 104 tok/s | 197 tok/s | 1.90× |
| 1,048,576 | 67 tok/s | 178 tok/s | 2.67× |

Sparse decode loses 32 tok/s from 128k to 1M. Dense loses 112. The gap opens because dense’s KV traffic is linear in the prompt and sparse’s extra traffic is linear in the 2% budget.

## How close the sparse kernels are to the machine

The gather is a random read of 256-byte records from a cache the size of the prompt. Per head, a key is one `uint4` load of K and one of V across 16 threads, software-pipelined so the next key is in flight while the current one is dotted. At 1M tokens the eight visits move about 2.0 GB this way (24 heads, 21,227 keys, K and V, bf16) in 814 µs. That is 2.45 TB/s, 73% of the H100’s 3.35 TB/s. Scattered gathers usually land well below that. There is not a factor of two sitting in this kernel. Reaching about 90% of peak would save on the order of 100 µs, which is 178 tok/s to about 181.

Select at the start of generation is a 1024-thread kernel that holds the scored items in registers and runs an 11-pass radix select. It is 242 µs for eight heads-worth of layers, about 5,000 items each. Past 6,144 items the cluster kernel takes over. At a generation offset of 8,192 tokens, inside the full model graph, that kernel was 475 µs. It grows with how far generation has run, not with the prompt, and it stays far below the cost of scanning the prompt.

The slot kernel is the sampling math: a binary search over the item CDF for each heavy slot, a Philox draw and an inclusive scan for each sample, then one random load from the bucket permutation. At 1M that permutation is about 34 MB. The kernel is latency bound on those dependent loads. It scales with `k_h + m` and is already fused into one launch per head.

## What is not the sparse kernel, and why it still dominates

After the gather, the longest kernels are the ones both modes run.

The NVFP4 gate+up is 556 µs for 44 visits. The bytes are real: eight experts, two matrices of `1152 * 1152` 4-bit values, plus scales, about 525 MB. At 3.35 TB/s that is 160 µs. The measured kernel is at about 28% of peak. The down projection, same bytes, is at about 40%. The gap is the access pattern. The lm_head is one contiguous matrix of 922 MB and hits 95%. Expert rows are eight scattered slices out of 128, and the CTA that reads them is small (64 threads for gate+up). A better expert kernel is the largest single piece of headroom in the whole step, and it is not an attention problem. Taking both MoE kernels to half of peak would save about 300 µs. Together with a bit of room in the QKV and output GEMVs, a realistic ceiling for this step is around 220 tok/s, not 400.

The router, the message gate, and the attention-residual kernels are the other pile, together about 1.1 ms, spread over a few hundred launches. Each one is a reduction over 2304 or over 128 experts. Fusing them across a boundary that has a data dependence does not remove the bytes, and the fusions we tried (a single-barrier residual, a cluster-8 message gate, a one-launch atomic router) were slower than the split kernels. They are launch and latency bound. The H100 pays a few microseconds just to start them, and the useful work is not much larger.

None of that traffic goes away if attention is free. It is the model.

## What we deliberately did not change

The comparison is only honest if the two modes differ in the attention read and nowhere else.

The checkpoint’s NVFP4 and MXFP8 tensors are used as stored. There is no second quantization, no caliber change, and no “the last four layers are also FP4 now.” Prefill dequantizes into bf16 scratch because the prefill GEMMs are the stock grouped kernels. Decode never does.

The sparse rule is fixed. Sink 128, local window 128, 2% budget, one third of it heavy, PQ with 2×64 centroids. We did not drop the budget at long context to flatten the tok/s curve. The 178 tok/s at 1M is the 2% rule, not a smaller sample that would have looked faster.

Sliding-window layers are exact. They are already O(1) in the prompt. Replacing them would change the model for a gain that is 187 µs of reads plus 73 µs of merge, and the merge is already the faster of the two implementations we measured.

The loop, the messages, the sinks, the relative bias, and the gated output all run in both modes. The bias in particular has to be inside the sampler. A key inside the 1024-token band has a different true logit than its PQ score, so it cannot live in a bucket. Leaving it out of the exact band would bias the estimator exactly where the model’s position signal is nonzero.

## Does the answer change?

Speed is not quality. The same weights, the same prompts, and greedy decoding, with reasoning effort set to low and a cap of 192 new tokens. Two tasks.

The needle task hides one made-up passkey in a haystack of distinct archive sentences and asks for those digits. Nine prompts: 4k, 16k, and 32k tokens, each with the passkey at 10%, 50%, and 90% of the way through. The facts task puts four vault codes in one 16k document and asks for each wing separately. A hit on that task requires the right code and none of the other three, so listing every number does not count.

| task | dense | SSA (2%) |
|---|---:|---:|
| needle, 9 prompts | 9/9 | 7/9 |
| four facts, 16k | 4/4 | 4/4 |
| all 13 | 13/13 | 11/13 |

SSA missed two needles. At 16k, middle of the document, and at 32k, near the end, the sparse decode was still walking the haystack in its reasoning trace when it hit the 192-token cap. The dense decode had already emitted the code. On the other eleven prompts, including every depth at 4k and all four distractor questions, both modes produced the same code. This is a small retrieval check, not LongBench, and it stops at 32k tokens. It does not support “accuracy never moves.” It supports “on these prompts the 2% sampler usually returns the same fact, and the misses we saw were unfinished traces rather than a different code.”

<!-- image: 3x3 grid of needle hits. Rows are 4k, 16k, 32k. Columns are depth 10%, 50%, 90%. Dense all filled. SSA empty at 16k/50% and 32k/90%. -->

## How to read the numbers

The tok/s figures are decode only. Prefill is excluded. The clock starts after the CUDA graph has been captured and replayed a few times, then 40 replays are timed with CUDA events. The graph advances the position, so the timed region is real decode, not a replay of a frozen token.

The context lengths are the prompt. The harness then adds a 64-token question, and the timed token is the first generated token after that, except for the offset rows. “524k +8192” means generation has already run 8,192 tokens past that point, which is the case that forces the larger select kernel. The 1M row is the first generated token at the checkpoint’s maximum context.

Greedy decoding is temperature 0. The sampler still draws its sparse subset. Greedy applies to the lm_head argmax, not to the attention sample. Both modes share that argmax.

These are single-stream numbers. Speculative decoding, a batch above 1, or tensor parallel would move tok/s for reasons that have nothing to do with the eight sparse visits. They are different systems. The claim this setup supports is narrower: on one H100, one token at a time, the same Inkling 2 Mini weights, replacing the eight full-history reads with a 2% stratified sample takes decode from 67 tok/s to 178 tok/s at 1,048,576 tokens of context, and the remaining time is the weights.
