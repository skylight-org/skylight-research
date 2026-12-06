"""Unit tests for Issue #78: model-group config splitting and sequential runner."""

import importlib
import json
import sys
import types
from pathlib import Path
from typing import Any, Dict, List
from unittest.mock import MagicMock

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
RAYTUNE_DIR = REPO_ROOT / "benchmark" / "raytune"
if str(RAYTUNE_DIR) not in sys.path:
    sys.path.insert(0, str(RAYTUNE_DIR))


def _stub_optional_deps(monkeypatch: pytest.MonkeyPatch) -> None:
    """Stub optional CLI/benchmark deps (fire, benchmark_registry) if not installed."""
    if "fire" not in sys.modules:
        try:
            importlib.import_module("fire")
        except ImportError:
            monkeypatch.setitem(sys.modules, "fire", types.ModuleType("fire"))
    if "benchmark.benchmark_registry" not in sys.modules:
        try:
            importlib.import_module("benchmark.benchmark_registry")
        except ImportError:
            bench_pkg = types.ModuleType("benchmark")
            bench_pkg.__path__ = []  # type: ignore[attr-defined]
            bench_reg = types.ModuleType("benchmark.benchmark_registry")
            bench_reg.create_benchmark_instance = None  # type: ignore[attr-defined]
            bench_exec = types.ModuleType("benchmark.executor_config")

            class _StubAdapterConfig:
                def __init__(self, **kwargs: Any) -> None:
                    for key, val in kwargs.items():
                        setattr(self, key, val)

            bench_exec.AdapterConfig = _StubAdapterConfig  # type: ignore[attr-defined]
            monkeypatch.setitem(sys.modules, "benchmark", bench_pkg)
            monkeypatch.setitem(sys.modules, "benchmark.benchmark_registry", bench_reg)
            monkeypatch.setitem(sys.modules, "benchmark.executor_config", bench_exec)


def _write_dummy_config(directory: Path, filename: str, model: str) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / filename
    path.write_text(
        json.dumps(
            {
                "model": model,
                "task": "ruler32k/vt",
                "masker_name": "dense",
                "sparse_config": None,
            }
        ),
        encoding="utf-8",
    )
    return path


@pytest.mark.unit
def test_resolve_model_groups_legacy_and_split(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """resolve_model_groups preserves legacy mode and splits into ordered groups."""
    _stub_optional_deps(monkeypatch)
    run_opt = importlib.import_module("run_optimize_configs")

    groups_def: Dict[str, Dict[str, Any]] = {
        "small": {
            "models": ["qwen-0.5b", "qwen-3b"],
            "actors_per_gpu": 2,
            "gpus_per_actor": 1,
        },
        "large": {
            "models": ["qwen-32b", "qwen-72b"],
            "actors_per_gpu": 1,
            "gpus_per_actor": 4,
        },
    }
    selected = ["qwen-72b", "qwen-0.5b", "custom-model"]

    legacy = run_opt.resolve_model_groups(
        models=selected,
        model_groups=groups_def,
        split_by_group=False,
        default_actors_per_gpu=2,
    )
    assert legacy == [(None, selected, 2, 1)]

    split = run_opt.resolve_model_groups(
        models=selected,
        model_groups=groups_def,
        split_by_group=True,
        default_actors_per_gpu=2,
    )
    assert split == [
        ("small", ["qwen-0.5b"], 2, 1),
        ("large", ["qwen-72b"], 1, 4),
        ("default", ["custom-model"], 2, 1),
    ]


@pytest.mark.unit
def test_shared_run_root_and_manifest_ordering(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Groups share one run root (no double run_default nesting) and honor manifest order."""
    _stub_optional_deps(monkeypatch)
    search_mgr = importlib.import_module("search_manager")
    run_opt = importlib.import_module("run_optimize_configs")
    run_cfg = importlib.import_module("run_config_dir")

    run_name = "run_test_suite"
    run_root = tmp_path / run_name
    run_opt.write_suite_manifest(run_root, ["small", "medium", "large"])

    for grp, model in [
        ("small", "Qwen/Qwen2.5-0.5B"),
        ("medium", "Qwen/Qwen2.5-7B"),
        ("large", "Qwen/Qwen2.5-72B"),
    ]:
        mgr = search_mgr.ConfigSearchManager(
            optimal_configs_dir=str(tmp_path),
            force_search=False,
            generation_kwargs={},
            request_kwargs={},
            ray_results_dir=str(tmp_path / "ray"),
            run_name=run_name,
            group_subdir=grp,
        )
        # Must NOT double-nest run_default inside group subdir
        assert Path(mgr.results_dir) == run_root / grp
        _write_dummy_config(Path(mgr.results_dir), f"{grp}.json", model)

    # Alphabetically "large" comes before "small", so manifest MUST control order
    discovered = run_cfg.discover_config_dirs(run_root)
    assert discovered == [run_root / "small", run_root / "medium", run_root / "large"]


@pytest.mark.unit
def test_group_metadata_roundtrip_and_ignored_by_loader(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """group_meta.json and suite_manifest.json are ignored by load_optimal_configs."""
    _stub_optional_deps(monkeypatch)
    run_opt = importlib.import_module("run_optimize_configs")
    run_cfg = importlib.import_module("run_config_dir")

    large_dir = tmp_path / "large"
    run_opt.write_group_metadata(
        large_dir,
        group_name="large",
        models=["qwen-72b"],
        actors_per_gpu=1,
        gpus_per_actor=4,
    )
    run_opt.write_suite_manifest(large_dir, ["large"])
    _write_dummy_config(large_dir, "qwen_72b_dense.json", "Qwen/Qwen2.5-72B-Instruct")

    meta = run_cfg.load_group_metadata(large_dir)
    assert meta["group"] == "large"
    assert meta["gpus_per_actor"] == 4
    assert meta["actors_per_gpu"] == 1

    tasks = run_cfg.load_optimal_configs(large_dir)
    assert len(tasks) == 1
    assert tasks[0].model_name == "Qwen/Qwen2.5-72B-Instruct"


@pytest.mark.unit
def test_actor_gpu_allocation_and_cli_precedence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify GPU/actor math, device_map='auto' triggering, clamping, and CLI overrides."""
    _stub_optional_deps(monkeypatch)
    run_cfg = importlib.import_module("run_config_dir")

    # Multi-GPU group_meta -> device_map="auto" enabled
    assert run_cfg._resolve_actor_gpu_allocation(
        num_gpus=4, group_meta={"gpus_per_actor": 2, "actors_per_gpu": 1}
    ) == (2, 2.0, True)

    # Multi-GPU request exceeding available GPUs is clamped to available GPUs
    assert run_cfg._resolve_actor_gpu_allocation(
        num_gpus=2, group_meta={"gpus_per_actor": 4, "actors_per_gpu": 1}
    ) == (1, 2.0, True)

    # Fractional actors_per_gpu for small models -> device_map="auto" disabled
    assert run_cfg._resolve_actor_gpu_allocation(
        num_gpus=4, group_meta={"gpus_per_actor": 1, "actors_per_gpu": 2}
    ) == (8, 0.5, False)

    # Explicit CLI actors_per_gpu overrides group_meta gpus_per_actor
    assert run_cfg._resolve_actor_gpu_allocation(
        num_gpus=4,
        group_meta={"gpus_per_actor": 2, "actors_per_gpu": 1},
        actors_per_gpu=1,
    ) == (4, 1.0, False)

    # Explicit CLI gpus_per_actor overrides group_meta actors_per_gpu
    assert run_cfg._resolve_actor_gpu_allocation(
        num_gpus=4,
        group_meta={"gpus_per_actor": 1, "actors_per_gpu": 2},
        gpus_per_actor=4,
    ) == (1, 4.0, True)


@pytest.mark.unit
def test_benchmark_helper_device_map_auto_toggle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """BenchmarkHelper sets device_map='auto' only for multi-GPU trials."""
    _stub_optional_deps(monkeypatch)
    bh_mod = importlib.import_module("benchmark_helper")

    single_gpu = bh_mod.BenchmarkHelper(
        base_result_dir=tmp_path,
        generation_kwargs={},
        request_kwargs={},
        use_device_map_auto=False,
    )
    assert "device_map" not in single_gpu.adapter_config.model_kwargs

    multi_gpu = bh_mod.BenchmarkHelper(
        base_result_dir=tmp_path,
        generation_kwargs={},
        request_kwargs={},
        use_device_map_auto=True,
    )
    assert multi_gpu.adapter_config.model_kwargs["device_map"] == "auto"


@pytest.mark.unit
def test_release_actor_gpu_memory_clears_model_server_singleton(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_release_actor_gpu_memory evicts cached models from ModelServerHF singleton."""
    _stub_optional_deps(monkeypatch)
    run_cfg = importlib.import_module("run_config_dir")

    fake_server = MagicMock()
    monkeypatch.setattr(run_cfg.ModelServerHF, "_instance", fake_server)

    run_cfg._release_actor_gpu_memory()

    fake_server.release_memory_and_clean_all.assert_called_once_with(force_delete=True)


@pytest.mark.unit
def test_discover_config_dirs_modes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """discover_config_dirs handles flat dir, parent subdirs, comma string, and list."""
    _stub_optional_deps(monkeypatch)
    run_cfg = importlib.import_module("run_config_dir")

    parent = tmp_path / "suite"
    small_dir = parent / "01_small"
    large_dir = parent / "02_large"
    _write_dummy_config(small_dir, "s.json", "Qwen/Qwen2.5-0.5B")
    _write_dummy_config(large_dir, "l.json", "Qwen/Qwen2.5-72B")

    assert run_cfg.discover_config_dirs(parent) == [small_dir, large_dir]
    assert run_cfg.discover_config_dirs(parent, sequential_subdirs=True) == [
        small_dir,
        large_dir,
    ]
    assert run_cfg.discover_config_dirs(small_dir) == [small_dir]
    assert run_cfg.discover_config_dirs(f"{large_dir},{small_dir}") == [
        large_dir,
        small_dir,
    ]
    assert run_cfg.discover_config_dirs([str(large_dir), str(small_dir)]) == [
        large_dir,
        small_dir,
    ]

    with pytest.raises(FileNotFoundError):
        run_cfg.discover_config_dirs(tmp_path / "does_not_exist")


@pytest.mark.unit
def test_main_runs_config_dirs_sequentially(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """main() processes discovered config directories one-by-one in manifest order."""
    _stub_optional_deps(monkeypatch)
    run_opt = importlib.import_module("run_optimize_configs")
    run_cfg = importlib.import_module("run_config_dir")

    parent = tmp_path / "suite"
    small_dir = parent / "small"
    large_dir = parent / "large"
    _write_dummy_config(small_dir, "s.json", "Qwen/Qwen2.5-0.5B")
    _write_dummy_config(large_dir, "l.json", "Qwen/Qwen2.5-72B")
    run_opt.write_suite_manifest(parent, ["small", "large"])

    executed: List[Path] = []

    monkeypatch.setattr(run_cfg.ray, "is_initialized", lambda: True)
    monkeypatch.setattr(run_cfg.ray, "available_resources", lambda: {"GPU": 4.0})
    monkeypatch.setattr(run_cfg.ray, "shutdown", lambda: None)
    monkeypatch.setattr(
        run_cfg,
        "_run_single_config_dir",
        lambda config_dir, **kwargs: executed.append(config_dir),
    )

    run_cfg.main(configs_dir=str(parent), benchmark_results_dir=str(tmp_path / "out"))

    assert executed == [small_dir, large_dir]
