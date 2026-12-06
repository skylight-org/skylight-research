# What is on GitHub, and how to run it on your own H100

## Pushed

Repo `skylight-org/skylight-research`, branch **`pd/inkling`**: commit `3d34654` (MPA + dense harness, on top of
`73b3a9b`, the H100 SSA decode path) and the commit after it (MPA wired into generation, forced answer). `main` is
untouched. Files under `inkling/`:

| file | what it is |
|---|---|
| `mpa.py` | multipole attention (MPA), reference implementation |
| `mpa_kernels.py` | MPA Triton kernels for H100 |
| `mpa_rows.py` | MPA as a row type for `inkling_rows.Rows` (next to dense / ssa / pqc) |
| `mpa_gen.py` | MPA in the generation loop: clusters from the real cache, decode kernels in the CUDA graph |
| `mpa_lab.py`, `mpa_modal.py` | MPA experiments and Modal entrypoints (`lb2 --rows-spec dense,pqc,mpa0.03`, ...) |
| `MPA_RESULTS.md` | MPA write-up and numbers |
| `dense_lb2_modal.py` | LongBench v2 reasoning harness, official THUDM protocol; `--method dense|ssa|pqc|mpa<tau>` |
| `DENSE_LB2_RESULTS.md`, `HANDOFF_LB2_DENSE.md` | dense results so far (37.7% on 199) and the full handoff |
| `sm90_image.py` | the H100 build recipe (CUDA 12.8.1, torch 2.9.1, transformers 5.24.1, skylight_kernels sm_90) |
| `HANDOFF.md` | earlier handoff: model internals, SSA |

Everything else these files use (`inkling_fast.py`, `inkling_rows.py`, `inkling_fa.py`, `lb2_local.py`, ...) was
already on the branch. Not pushed: the algebra / certified-decode experiments, and stale local copies of
`inkling_rows.py` / `inkling_ssa.py`.

## Running on the H100 machine

**1. Environment** (same as `sm90_image.py`; Python 3.11, CUDA 12.8 toolkit with nvcc and g++):
```bash
git clone -b pd/inkling https://github.com/skylight-org/skylight-research.git
git clone https://github.com/skylight-org/skylight_kernels.git      # private
pip install torch==2.9.1 torchvision==0.24.1 ninja numpy packaging setuptools wheel
pip install transformers==5.24.1 accelerate safetensors tiktoken sentencepiece datasets modal
python skylight-research/inkling/patch_gs3.py skylight_kernels      # adds GQA group 3
(cd skylight_kernels && CC=gcc CXX=g++ TORCH_CUDA_ARCH_LIST=9.0 python setup.py build_ext --inplace)
huggingface-cli download thinkingmachines/Inkling-2-Mini --local-dir /data/Inkling-2-Mini   # 19 GB
```

**2. Paths.** The code expects the Modal volume layout under `/vol`. Easiest is to recreate it:
```bash
sudo mkdir -p /vol/repos /vol/models /vol/data/lb2 /vol/results /vol/cache && sudo chown -R $USER /vol
ln -s $PWD/skylight-research /vol/repos/skylight-research
ln -s /data/Inkling-2-Mini /vol/models/Inkling-2-Mini
export PYTHONPATH=$PWD/skylight_kernels:/vol/repos/skylight-research:/vol/repos/skylight-research/inkling
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false
export TORCH_EXTENSIONS_DIR=/vol/cache/torch_ext_sm90 HF_HOME=/vol/cache/hf
export INKLING_MODEL_PATH=/vol/models/Inkling-2-Mini INKLING_DATA_ROOT=/vol/data/lb2
```

**3. Tokenize LongBench v2** (CPU, once; official prompt, 120k middle truncation, effort "high"):
```bash
cd /vol/repos/skylight-research/inkling
python -c "import argparse, lb2_local as L; L.cmd_prep(argparse.Namespace(model_path=L.MODEL_PATH, max_len=120000, effort='high'))"
```

**4. LongBench v2, all 503 questions** (one process, resumable; results in `/vol/results/lb2_dense/<tag>_s0.jsonl`).
`.local()` runs the function body in this process, without Modal; the stub replaces the Modal volume's `commit()`.
`method` is `"dense"`, `"ssa"`, `"pqc"` or `"mpa<tau>"` (e.g. `"mpa0.01"`):
```bash
python -c "
import types, dense_lb2_modal as D
D.vol = types.SimpleNamespace(commit=lambda: None)
print(D.dense_reason.local(0, 1, 503, 'forced', order='official', deadline_s=10**9, method='dense'))
print(D.dense_summary.local('forced'))"
```
Run it in `tmux`; if it stops, rerun the same command and it continues. Use a new tag per method (e.g. `mpa001`).
ETA for dense on an H100 SXM ~8 h (PCIe ~11-13 h). Quick plumbing check first (2 shortest prompts, 256-token
budget): `D.smoke.local('mpa0.01')`.

Every method uses the same loop: dense context prefill, then the question and every generated token through the
method's attention on the 8 full-attention visits. At 16,384 thinking tokens without an answer, the harness feeds
`<|end_message|><|message_model|><|content_text|>` through the same decode path and lets the model write up to 128
answer tokens.

For MPA (`mpa_gen.py`): query statistics are collected during the context prefill, the far keys of the real cache
are clustered per full visit, the question chunk runs through the MPA reference, then the far region is rewritten in
cluster order and every generated token runs the MPA Triton kernels inside the CUDA graph.

## Notes

- Steps 4 is untested off Modal: the function bodies are plain Python, but the `.local()` call and the `/vol`
  symlinks have not been tried on a non-Modal box.
- The model plus a 136k-token cache uses most of the 80 GB, so run one process at a time.
- `mpa_modal.py::lb2` is the older direct-letter comparison (no reasoning); it is a different experiment from the
  reasoning runs above.
