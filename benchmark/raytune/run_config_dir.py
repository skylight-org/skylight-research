#!/usr/bin/env python3
"""
Ray-based parallel benchmark runner with efficient resource management.

This implementation uses Ray for:
- Distributed execution with automatic resource management
- Efficient model caching through Ray actors
- Built-in fault tolerance and progress tracking
- Optimal task scheduling to minimize model loading

Usage:
    python benchmark/raytune/run_ray_benchmarks.py ./optimal_configs/run_20250818_203531
"""

import fire
import gc
import json
import logging
import os
import sys
import time
import torch
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any, Union
from dataclasses import dataclass
from collections import defaultdict
import traceback

# Path setup
current_dir = Path(__file__).parent
root_path = current_dir.parent.parent
sys.path.extend([str(current_dir), str(root_path)])

import ray
from ray.util.queue import Queue as RayQueue
from ray.util.actor_pool import ActorPool

from benchmark.benchmark_registry import create_benchmark_instance
from sparse_attention_hub.adapters.huggingface import ModelAdapterHF
from sparse_attention_hub.adapters.model_servers.huggingface import ModelServerHF
from sparse_attention_hub.sparse_attention.research_attention import ResearchAttentionConfig
from sparse_attention_hub.metric_logging.logger import MicroMetricLogger
from config_builders.utility import deserialize_sparse_config


def _release_actor_gpu_memory() -> None:
    """Release cached models from ModelServerHF and empty all visible CUDA caches."""
    if ModelServerHF._instance is not None:
        ModelServerHF._instance.release_memory_and_clean_all(force_delete=True)
    gc.collect()
    if torch.cuda.is_available():
        for dev_idx in range(torch.cuda.device_count()):
            with torch.cuda.device(dev_idx):
                torch.cuda.empty_cache()



@dataclass
class BenchmarkTask:
    """Single benchmark task to execute."""
    task_id: str
    model_name: str
    task_name: str
    masker_name: str
    sparse_config: Optional[Dict]  # JSON-serializable config
    result_dir: str
    generation_kwargs: Dict[str, Any]
    request_kwargs: Dict[str, Any]


@dataclass
class BenchmarkResult:
    """Result from a benchmark execution."""
    task_id: str
    success: bool
    metrics: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    execution_time: float = 0.0
    model_load_time: float = 0.0


@ray.remote(num_gpus=1)
class GPUBenchmarkActor:
    """Ray actor that runs benchmarks on a specific GPU with fresh model initialization for each task."""
    
    def __init__(self, actor_id: int, adapter_config: Dict):
        self.actor_id = actor_id
        self.adapter_config = adapter_config
        
        # Ray sets CUDA_VISIBLE_DEVICES for us, so GPU 0 is always the correct device
        torch.cuda.set_device(0)
        
        # Get actual GPU info for logging
        gpu_name = torch.cuda.get_device_name(0)
        logging.info(f"Actor {actor_id} initialized on GPU {gpu_name}")
     
    def _create_fresh_model(self, model_name: str, sparse_config: Optional[Dict], 
                          masker_name: str, task_name: str) -> Tuple[ModelAdapterHF, float]:
        """Create a fresh model from scratch for each task.
        
        This ensures no state leakage between tasks with different sparse configs.
        Returns (model, load_time).
        """
        logging.info(f"Actor {self.actor_id}: Creating fresh model for {task_name} with {masker_name}")
        
        # Clear any GPU cache before loading
        torch.cuda.empty_cache()
        
        start_time = time.time()
        
        # Reconstruct sparse config
        sparse_attention_config = deserialize_sparse_config(sparse_config)
        
        # Create completely fresh model instance
        adapter = ModelAdapterHF(
            model_name=model_name,
            sparse_attention_config=sparse_attention_config,
            model_kwargs=self.adapter_config["model_kwargs"],
            tokenizer_kwargs=self.adapter_config["tokenizer_kwargs"]
        )
        
        load_time = time.time() - start_time
        logging.info(f"Actor {self.actor_id}: Model created in {load_time:.1f}s")
        
        return adapter, load_time
    
    def run_benchmark(self, task: BenchmarkTask) -> BenchmarkResult:
        """Execute a single benchmark task."""
        total_start = time.time()
        
        adapter = None
        try:
            # Create fresh model for this task
            adapter, model_load_time = self._create_fresh_model(
                task.model_name, task.sparse_config, task.masker_name, task.task_name
            )
            
            # Parse benchmark info
            benchmark_name, subset = (task.task_name.split("/", 1) 
                                    if "/" in task.task_name 
                                    else (task.task_name, None))
            
            # Create benchmark instance
            benchmark = create_benchmark_instance(
                benchmark_name=benchmark_name,
                subsets=[subset] if subset else None
            )
            
            # Setup result directory
            Path(task.result_dir).mkdir(parents=True, exist_ok=True)
            
            # Check if already completed
            metrics_file = Path(task.result_dir) / "metrics.json"
            if metrics_file.exists():
                logging.info(f"Actor {self.actor_id}: Skipping completed {task.task_id}")
                with open(metrics_file, 'r') as f:
                    metrics = json.load(f)
                return BenchmarkResult(
                    task_id=task.task_id,
                    success=True,
                    metrics=metrics,
                    execution_time=0.0,
                    model_load_time=0.0
                )
            
            # Setup micro metrics
            metric_logger = MicroMetricLogger()
            metric_logger.configure_logging(
                log_path=task.result_dir,
                enabled_metrics=["research_attention_density", "research_attention_output_error"],
                max_records=5000,
                sampling_factor=0.1
            )
            
            # Run benchmark
            logging.info(f"Actor {self.actor_id}: Running {task.task_id}")
            
            metrics = benchmark.run_benchmark(
                adapter=adapter,
                result_dir=task.result_dir,
                generation_kwargs=task.generation_kwargs,
                request_kwargs=task.request_kwargs
            )
            
            metric_logger.flush()
            
            execution_time = time.time() - total_start
            
            return BenchmarkResult(
                task_id=task.task_id,
                success=True,
                metrics=metrics,
                execution_time=execution_time,
                model_load_time=model_load_time
            )
            
        except Exception as e:
            logging.error(f"Actor {self.actor_id}: Task {task.task_id} failed: {e}")
            traceback.print_exc()
            
            return BenchmarkResult(
                task_id=task.task_id,
                success=False,
                error=str(e),
                execution_time=time.time() - total_start
            )
        
        finally:
            # Always release ModelServerHF cache and GPU VRAM across all visible devices
            # so subsequent tasks on this actor do not accumulate old models in VRAM.
            if adapter is not None:
                logging.info(f"Actor {self.actor_id}: Cleaning up model for {task.task_id}")
                try:
                    del adapter
                    _release_actor_gpu_memory()
                except Exception as e:
                    logging.warning(f"Actor {self.actor_id}: Cleanup error: {e}")

    def get_stats(self) -> Dict:
        """Return actor statistics."""
        return {
            "actor_id": self.actor_id,
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "N/A",
            "status": "active"
        }

    def cleanup(self):
        """Clean up resources across all GPUs assigned to this actor."""
        logging.info(f"Actor {self.actor_id}: Final cleanup")
        _release_actor_gpu_memory()




METADATA_FILENAMES = {"group_meta.json", "suite_manifest.json"}


def _is_config_json(path: Path) -> bool:
    """Return True if path is a runnable optimal-config JSON file."""
    return (
        path.is_file()
        and path.suffix == ".json"
        and path.name not in METADATA_FILENAMES
        and not path.name.endswith("_trials.json")
    )


def load_group_metadata(config_dir: Path) -> Dict[str, Any]:
    """Load optional group_meta.json from a config directory."""
    meta_path = config_dir / "group_meta.json"
    if not meta_path.is_file():
        return {}
    with open(meta_path, "r", encoding="utf-8") as f:
        return json.load(f)


def _discover_child_group_dirs(parent: Path) -> List[Path]:
    """Return child config directories under ``parent``, honoring suite_manifest.json order."""
    available = {
        child.name: child
        for child in parent.iterdir()
        if child.is_dir() and any(_is_config_json(p) for p in child.iterdir())
    }
    if not available:
        return []

    manifest_path = parent / "suite_manifest.json"
    ordered: List[Path] = []
    seen: set = set()
    if manifest_path.is_file():
        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)
        for group_name in manifest.get("groups", []):
            if group_name in available and group_name not in seen:
                ordered.append(available[group_name])
                seen.add(group_name)

    for name in sorted(available):
        if name not in seen:
            ordered.append(available[name])
    return ordered


def discover_config_dirs(
    configs_dir: Union[str, Path, List[str], Tuple[str, ...]],
    sequential_subdirs: bool = False,
) -> List[Path]:
    """Resolve one or more config directories for sequential execution.

    Supports:
    - A single directory containing config JSONs (legacy behavior).
    - A run directory whose immediate subdirectories contain config JSONs
      (auto-detected when no top-level config JSONs exist, or forced via
      ``sequential_subdirs=True``). Honors ``suite_manifest.json`` ordering
      when present so groups execute in configured order (e.g. small -> large).
    - A comma-separated string or list/tuple of directory paths, processed in order.

    Raises:
        FileNotFoundError: If any specified directory does not exist.
    """
    if isinstance(configs_dir, (list, tuple)):
        raw_paths = [Path(p) for p in configs_dir]
    elif isinstance(configs_dir, Path):
        raw_paths = [configs_dir]
    else:
        raw_paths = [Path(p.strip()) for p in str(configs_dir).split(",") if p.strip()]

    resolved: List[Path] = []
    for path in raw_paths:
        if not path.exists():
            raise FileNotFoundError(f"Config directory {path} not found")

        has_top_level_configs = any(_is_config_json(p) for p in path.iterdir())
        child_config_dirs = _discover_child_group_dirs(path)

        if sequential_subdirs or (not has_top_level_configs and child_config_dirs):
            resolved.extend(child_config_dirs)
        else:
            resolved.append(path)

    return resolved


def load_optimal_configs(config_dir: Path) -> List[BenchmarkTask]:
    """Load optimal configurations and create benchmark tasks."""
    tasks = []

    for config_file in sorted(config_dir.glob("*.json")):
        if not _is_config_json(config_file):
            continue

        try:
            with open(config_file, "r") as f:
                data = json.load(f)

            task_id = f"{data['model']}_{data['task']}_{data['masker_name']}".replace("/", "_")

            task = BenchmarkTask(
                task_id=task_id,
                model_name=data["model"],
                task_name=data["task"],
                masker_name=data["masker_name"],
                sparse_config=data.get("sparse_config"),
                result_dir="",  # Will be set later
                generation_kwargs={},  # Will be set later
                request_kwargs={},  # Will be set later
            )
            tasks.append(task)

        except Exception as e:
            logging.warning(f"Failed to load {config_file}: {e}")

    return tasks


@ray.remote
def progress_reporter(total_tasks: int, result_queue: RayQueue) -> None:
    """Ray task that reports progress from result queue."""
    completed = 0
    failed = 0
    start_time = time.time()
    total_model_load_time = 0.0
    
    while completed + failed < total_tasks:
        try:
            result = result_queue.get(timeout=10)
            
            if result.success:
                completed += 1
                total_model_load_time += result.model_load_time
                
                print(f"[{completed + failed}/{total_tasks}] ✓ {result.task_id} "
                      f"({result.execution_time:.1f}s, model load: {result.model_load_time:.1f}s)")
            else:
                failed += 1
                print(f"[{completed + failed}/{total_tasks}] ✗ {result.task_id} - {result.error}")
            
            # Print progress stats every 10 tasks
            if (completed + failed) % 10 == 0:
                elapsed = time.time() - start_time
                rate = (completed + failed) / elapsed
                eta = (total_tasks - completed - failed) / rate if rate > 0 else 0
                avg_load_time = total_model_load_time / max(1, completed)
                print(f"\n--- Progress: {completed + failed}/{total_tasks} "
                      f"({rate:.2f} tasks/s, ETA: {eta/60:.1f} min) ---")
                print(f"--- Avg model load time: {avg_load_time:.1f}s ---\n")
                
        except Exception:
            continue
    
    # Final summary
    total_time = time.time() - start_time
    print(f"\n{'='*80}")
    print(f"Completed: {completed}, Failed: {failed}")
    print(f"Total execution time: {total_time/60:.1f} minutes")
    print(f"Total model load time: {total_model_load_time/60:.1f} minutes")
    print(f"Throughput: {completed/total_time*3600:.1f} tasks/hour")


def _resolve_actor_gpu_allocation(
    num_gpus: int,
    group_meta: Dict[str, Any],
    actors_per_gpu: Optional[int] = None,
    gpus_per_actor: Optional[int] = None,
) -> Tuple[int, float, bool]:
    """Compute (num_actors, gpu_per_actor, use_device_map_auto) for a config dir.

    Precedence:
    1. Explicit CLI ``gpus_per_actor`` overrides everything.
    2. Explicit CLI ``actors_per_gpu`` overrides group metadata (implies 1 GPU/actor).
    3. Otherwise falls back to ``group_meta.json`` (``gpus_per_actor`` / ``actors_per_gpu``).
    """
    if gpus_per_actor is not None:
        effective_gpus_per_actor = int(gpus_per_actor)
        effective_actors_per_gpu = 1
    elif actors_per_gpu is not None:
        effective_gpus_per_actor = 1
        effective_actors_per_gpu = int(actors_per_gpu)
    else:
        effective_gpus_per_actor = int(group_meta.get("gpus_per_actor", 1))
        effective_actors_per_gpu = int(group_meta.get("actors_per_gpu", 1))

    if effective_gpus_per_actor > 1:
        if effective_gpus_per_actor > num_gpus:
            logging.warning(
                f"Requested gpus_per_actor={effective_gpus_per_actor} exceeds "
                f"available num_gpus={num_gpus}; clamping to {num_gpus}."
            )
        gpu_per_actor = float(min(effective_gpus_per_actor, num_gpus))
        num_actors = max(1, num_gpus // int(gpu_per_actor))
        return num_actors, gpu_per_actor, True

    if effective_actors_per_gpu > 1:
        gpu_per_actor = 1.0 / effective_actors_per_gpu
        num_actors = num_gpus * effective_actors_per_gpu
        return num_actors, gpu_per_actor, False

    return num_gpus, 1.0, False


def _run_single_config_dir(
    config_dir: Path,
    num_gpus: int,
    benchmark_results_dir: str,
    generation_kwargs: Dict[str, Any],
    request_kwargs: Dict[str, Any],
    adapter_config: Dict[str, Any],
    actors_per_gpu: Optional[int] = None,
    gpus_per_actor: Optional[int] = None,
) -> None:
    """Run all benchmark tasks in a single config directory, then tear down actors."""
    group_meta = load_group_metadata(config_dir)
    num_actors, gpu_per_actor, use_device_map_auto = _resolve_actor_gpu_allocation(
        num_gpus=num_gpus,
        group_meta=group_meta,
        actors_per_gpu=actors_per_gpu,
        gpus_per_actor=gpus_per_actor,
    )

    print(f"\nLoading configurations from {config_dir}...")
    tasks = load_optimal_configs(config_dir)
    print(f"Loaded {len(tasks)} configurations")
    if not tasks:
        print(f"No configurations found in {config_dir}; skipping.")
        return

    num_actors = min(num_actors, len(tasks))

    for task in tasks:
        task.result_dir = os.path.join(
            benchmark_results_dir,
            task.model_name.replace("/", "_"),
            task.masker_name,
            task.task_name.replace("/", "_"),
        )
        task.generation_kwargs = generation_kwargs
        task.request_kwargs = request_kwargs

    # For multi-GPU actors (large models), enable HuggingFace device_map="auto" so
    # weights shard across all GPUs assigned to the actor instead of OOMing on cuda:0.
    group_adapter_config = {
        **adapter_config,
        "model_kwargs": dict(adapter_config["model_kwargs"]),
        "tokenizer_kwargs": dict(adapter_config["tokenizer_kwargs"]),
    }
    if use_device_map_auto:
        group_adapter_config["model_kwargs"].setdefault("device_map", "auto")

    print(
        f"Running {config_dir.name}: {len(tasks)} tasks using "
        f"{num_actors} actors ({gpu_per_actor:.2f} GPU/actor on {num_gpus} GPUs, "
        f"device_map={group_adapter_config['model_kwargs'].get('device_map', 'single-gpu')})"
    )

    actors = [
        GPUBenchmarkActor.options(num_gpus=gpu_per_actor).remote(
            i, group_adapter_config
        )
        for i in range(num_actors)
    ]

    result_queue = RayQueue(maxsize=len(tasks))
    progress_task = progress_reporter.remote(len(tasks), result_queue)
    pool = ActorPool(actors)

    for task in tasks:
        pool.submit(lambda actor, t: actor.run_benchmark.remote(t), task)

    while pool.has_next():
        result = pool.get_next()
        result_queue.put(result)

    ray.get(progress_task)

    print("\nActor statistics:")
    for actor in actors:
        stats = ray.get(actor.get_stats.remote())
        print(f"  Actor {stats['actor_id']} ({stats['gpu_name']}): {stats['status']}")

    # Explicitly clean up and kill actors so GPU VRAM is fully released
    # before the next sequential config directory starts.
    print(f"\nCleaning up actors for {config_dir.name}...")
    for actor in actors:
        ray.get(actor.cleanup.remote())
        ray.kill(actor)


def main(
    configs_dir: Union[str, List[str], Tuple[str, ...]],
    benchmark_results_dir: str = "/data/apdesai/DO_NOT_DELETE/sparse_attention_hub",
    max_new_tokens: int = 1000,
    max_context_length: int = 100000,
    max_requests: int = 100,
    actors_per_gpu: Optional[int] = None,
    gpus_per_actor: Optional[int] = None,
    sequential_subdirs: bool = False,
):
    """Ray-based parallel benchmark runner with sequential multi-dir suite support.

    Args:
        configs_dir: Single config directory, parent directory containing group
            subdirectories (e.g. ``small/``, ``large/``), or comma-separated/list
            of config directories to process sequentially.
        benchmark_results_dir: Directory to save benchmark results.
        max_new_tokens: Maximum number of new tokens to generate (default: 1000).
        max_context_length: Maximum context length for requests (default: 100000).
        max_requests: Maximum number of requests per benchmark (default: 100).
        actors_per_gpu: Override number of actors per GPU (falls back to
            ``group_meta.json`` if present, else 1).
        gpus_per_actor: Override GPUs per actor for large models (falls back to
            ``group_meta.json`` if present, else 1).
        sequential_subdirs: Force expanding ``configs_dir`` into its sorted
            subdirectories and running each sequentially.
    """

    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )

    print(f"\n{'='*80}")
    print("RAY BENCHMARK RUNNER")
    print(f"{'='*80}")

    # Resolve config directories upfront so missing paths fail fast
    try:
        config_dirs = discover_config_dirs(
            configs_dir, sequential_subdirs=sequential_subdirs
        )
    except FileNotFoundError as exc:
        print(f"Error: {exc}")
        sys.exit(1)

    if not config_dirs:
        print(f"Error: No config directories found under {configs_dir}")
        sys.exit(1)

    # Initialize Ray
    if not ray.is_initialized():
        ray.init(ignore_reinit_error=True)

    # Get GPU info
    num_gpus = int(ray.available_resources().get("GPU", 0))
    if num_gpus == 0:
        print("Error: No GPUs available")
        sys.exit(1)

    print(f"Ray cluster: {ray.available_resources()}")
    print(f"Processing {len(config_dirs)} config dir(s) sequentially:")
    for idx, cdir in enumerate(config_dirs, start=1):
        print(f"  {idx}. {cdir}")

    generation_kwargs = {
        "max_new_tokens": max_new_tokens,
        "do_sample": False,
    }
    request_kwargs = {
        "max_context_length": max_context_length,
        "max_requests": max_requests,
    }
    adapter_config = {
        "adapter_name": "huggingface",
        "model_kwargs": {
            "torch_dtype": torch.bfloat16,
            "attn_implementation": "flash_attention_2",
        },
        "tokenizer_kwargs": {"padding_side": "left"},
    }

    start_time = time.time()
    for idx, cdir in enumerate(config_dirs, start=1):
        print(f"\n{'-'*80}")
        print(f"[Group {idx}/{len(config_dirs)}] Starting {cdir}")
        print(f"{'-'*80}")
        _run_single_config_dir(
            config_dir=cdir,
            num_gpus=num_gpus,
            benchmark_results_dir=benchmark_results_dir,
            generation_kwargs=generation_kwargs,
            request_kwargs=request_kwargs,
            adapter_config=adapter_config,
            actors_per_gpu=actors_per_gpu,
            gpus_per_actor=gpus_per_actor,
        )

    total_time = time.time() - start_time
    print(f"\n{'='*80}")
    print("EXECUTION COMPLETE")
    print(f"{'='*80}")
    print(f"Total time: {total_time/3600:.2f} hours")
    print(f"Results saved to: {benchmark_results_dir}")
    print(f"{'='*80}")

    ray.shutdown()


if __name__ == "__main__":
    fire.Fire(main)
