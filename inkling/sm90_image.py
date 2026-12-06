"""The sm_90 GPU image shared by the H100 drivers (identical chain to certified_decode_modal.py, so Modal
reuses the cached build)."""

import modal

image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu22.04", add_python="3.11")
    .apt_install("git", "g++")
    .pip_install("torch==2.9.1", "torchvision==0.24.1", "ninja", "numpy", "packaging", "setuptools", "wheel")
    .pip_install(
        "transformers==5.24.1", "accelerate", "safetensors", "tiktoken", "pillow", "sentencepiece",
        "ray[tune]>=2.48.0", "hyperopt", "pydantic", "tqdm", "pandas", "scikit-learn", "matplotlib",
        "seaborn", "plotly", "psutil", "pynvml", "colorama", "fire", "datasets", "pyyaml",
    )
    .run_commands(
        "git clone --quiet https://x-access-token:$GITHUB_TOKEN@github.com/skylight-org/skylight_kernels.git /opt/sk"
        " && git -C /opt/sk remote set-url origin https://github.com/skylight-org/skylight_kernels.git",
        secrets=[modal.Secret.from_name("github-readonly")],
    )
    .add_local_file("patch_gs3.py", "/opt/patch_gs3.py", copy=True)
    .run_commands(
        "python /opt/patch_gs3.py /opt/sk",
        "cd /opt/sk && CC=gcc CXX=g++ TORCH_CUDA_ARCH_LIST=9.0 MAX_JOBS=8 python setup.py build_ext --inplace > /opt/build.log 2>&1"
        " || (tail -40 /opt/build.log; exit 1)",
    )
    .env({"PYTHONPATH": "/opt/sk:/vol/repos/skylight-research", "TOKENIZERS_PARALLELISM": "false",
          "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
          "TORCH_EXTENSIONS_DIR": "/vol/cache/torch_ext_sm90",
          "INKLING_MODEL_PATH": "/vol/models/Inkling-2-Mini",
          "INKLING_DATA_ROOT": "/vol/data/lb2", "INKLING_RESULTS_ROOT": "/vol/results/lb2_local",
          "HF_HOME": "/vol/cache/hf"})
)
