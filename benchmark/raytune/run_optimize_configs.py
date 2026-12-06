#!/usr/bin/env python3
"""
Hyperparameter search for optimal sparse attention configurations.
"""

from datetime import datetime
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Path setup
current_dir = Path(__file__).parent
root_path = current_dir.parent.parent
sys.path.extend([str(current_dir), str(root_path)])
os.environ["PYTHONPATH"] = os.environ.get("PYTHONPATH", "") + f":{current_dir}:{root_path}"

import torch
import ray

from config_builders.utility import OBJECTIVE_FUNCTIONS, OptimalConfig
from config_builders.factory import build_all_configs

# Import all masker configs
from sparse_attention_hub.sparse_attention.research_attention import ResearchAttentionConfig

# Import search manager
from search_manager import ConfigSearchManager

# Import run configuration
from OPTIMIZATION_EXPERIMENT import (
    MODEL_CONFIGS,
    MODELS,
    TASKS,
    SPARSITY_OBJECTIVES,
    MEMORY_OBJECTIVES,
    SEARCH_MAX_NEW_TOKENS,
    SEARCH_MAX_CONTEXT_LENGTH,
    SEARCH_MAX_REQUESTS,
    FORCE_SEARCH,
    OPTIMAL_CONFIGS_DIR,
    RAY_RESULTS_DIR,
    ACTORS_PER_GPU,
    BUILDER_NAMES,
    USE_TIMESTAMP_FOR_RESULTS_DIR,
    SPLIT_CONFIGS_BY_GROUP,
    MODEL_GROUPS,
)


def resolve_model_groups(
    models: List[str],
    model_groups: Dict[str, Dict[str, Any]],
    split_by_group: bool,
    default_actors_per_gpu: int,
) -> List[Tuple[Optional[str], List[str], int, int]]:
    """Partition models into ordered execution groups.

    When ``split_by_group`` is False, returns a single ungrouped entry so all
    configs are written directly to ``OPTIMAL_CONFIGS_DIR`` (legacy behavior).
    When True, partitions ``models`` according to ``model_groups`` preserving
    group order; any model not listed in ``model_groups`` is placed in a
    trailing ``"default"`` group.

    Returns:
        List of ``(group_name, group_models, actors_per_gpu, gpus_per_actor)``.
    """
    if not split_by_group:
        return [(None, list(models), default_actors_per_gpu, 1)]

    model_set = set(models)
    assigned: set = set()
    resolved: List[Tuple[Optional[str], List[str], int, int]] = []

    for group_name, group_cfg in model_groups.items():
        group_models = [
            m for m in group_cfg.get("models", []) if m in model_set and m not in assigned
        ]
        if not group_models:
            continue
        assigned.update(group_models)
        resolved.append(
            (
                group_name,
                group_models,
                int(group_cfg.get("actors_per_gpu", default_actors_per_gpu)),
                int(group_cfg.get("gpus_per_actor", 1)),
            )
        )

    remaining = [m for m in models if m not in assigned]
    if remaining:
        resolved.append(("default", remaining, default_actors_per_gpu, 1))

    return resolved


def write_group_metadata(
    group_dir: Path,
    group_name: str,
    models: List[str],
    actors_per_gpu: int,
    gpus_per_actor: int,
) -> Path:
    """Write group_meta.json into a group config directory for sequential runners."""
    group_dir.mkdir(parents=True, exist_ok=True)
    meta_path = group_dir / "group_meta.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "group": group_name,
                "models": models,
                "actors_per_gpu": actors_per_gpu,
                "gpus_per_actor": gpus_per_actor,
            },
            f,
            indent=2,
        )
    return meta_path

def write_suite_manifest(run_root_dir: Path, group_names: List[str]) -> Path:
    """Write suite_manifest.json preserving group execution order under run_root_dir."""
    run_root_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = run_root_dir / "suite_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump({"groups": group_names}, f, indent=2)
    return manifest_path


def get_all_sparse_configs(model_config: Dict[str, str], 
                          sparsity_objectives: List[int], 
                          memory_objectives: List[int], 
                          builder_names: List[str]) -> Tuple[List[Tuple[str, Optional[ResearchAttentionConfig], Optional[List]]], 
                                                            List[Tuple[str, Optional[ResearchAttentionConfig], Optional[List]]]]:
    """Get all sparse attention configurations.
    Returns list of (name, full_config, masker_classes) tuples.
    
    Note: The configs returned here are only used to determine which masker classes
    to use. The actual parameter values will be determined by Ray Tune search.
    
    Args:
        weight_file: Path to weight file (required)
        objective: Objective function name (e.g., "sparsity_5")
        memory_objective: Memory objective parameter for configs that need it
        builder_names: List of builder names to use
        
    Returns:
        Tuple of (optimal_configs, to_optimize_configs)
    """
    # Use factory to build all configs
    optimal_configs, to_optimize_configs = build_all_configs(
        model_config = model_config,
        sparsity_objectives=sparsity_objectives,
        memory_objectives=memory_objectives,
        builder_names=builder_names,
    )
    
    return optimal_configs, to_optimize_configs


def run_search(
    split_by_group: Optional[bool] = None,
) -> Dict[str, OptimalConfig]:
    """Find optimal configurations for all combinations.

    This function orchestrates the search process across all model/task/config
    combinations, using ConfigSearchManager to handle individual searches.
    All configuration is loaded from OPTIMIZATION_EXPERIMENT.py.

    Args:
        split_by_group: Optional override for ``SPLIT_CONFIGS_BY_GROUP``. When
            True, writes configs into per-group subdirectories (e.g. ``small/``,
            ``large/``) with ``group_meta.json`` for sequential execution.

    Returns:
        Dictionary mapping config keys to OptimalConfig objects
    """
    use_groups = SPLIT_CONFIGS_BY_GROUP if split_by_group is None else split_by_group
    groups = resolve_model_groups(
        models=MODELS,
        model_groups=MODEL_GROUPS,
        split_by_group=use_groups,
        default_actors_per_gpu=ACTORS_PER_GPU,
    )
    run_name = (
        f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        if USE_TIMESTAMP_FOR_RESULTS_DIR
        else "run_default"
    )
    if use_groups:
        ordered_group_names = [g[0] for g in groups if g[0] is not None]
        write_suite_manifest(Path(OPTIMAL_CONFIGS_DIR) / run_name, ordered_group_names)

    final_optimal_configs: Dict[str, OptimalConfig] = {}

    for group_name, group_models, group_actors_per_gpu, group_gpus_per_actor in groups:
        manager: ConfigSearchManager = ConfigSearchManager(
            optimal_configs_dir=OPTIMAL_CONFIGS_DIR,
            force_search=FORCE_SEARCH,
            generation_kwargs={
                "max_new_tokens": SEARCH_MAX_NEW_TOKENS,
                "do_sample": False,
            },
            request_kwargs={
                "max_context_length": SEARCH_MAX_CONTEXT_LENGTH,
                "max_requests": SEARCH_MAX_REQUESTS,
            },
            ray_results_dir=RAY_RESULTS_DIR,
            run_name=run_name,
            group_subdir=group_name,
        )
        if group_name is not None:
            write_group_metadata(
                Path(manager.results_dir),
                group_name=group_name,
                models=group_models,
                actors_per_gpu=group_actors_per_gpu,
                gpus_per_actor=group_gpus_per_actor,
            )

        for model in group_models:
            # Get model configuration
            model_config: Dict[str, str] = MODEL_CONFIGS[model]

            # Get all sparse configs
            optimal_configs, to_optimize_configs = get_all_sparse_configs(
                model_config,
                sparsity_objectives=SPARSITY_OBJECTIVES,
                memory_objectives=MEMORY_OBJECTIVES,
                builder_names=BUILDER_NAMES,
            )
            for task in TASKS:
                for (masker_name, full_config, masker_classes) in optimal_configs:
                    key = f"{model}_{task}_{masker_name}".replace("/", "_")
                    optimal = OptimalConfig(
                        model=model_config["model_name"],
                        task=task,
                        masker_name=masker_name,
                        sparse_config=full_config,
                        masker_classes=masker_classes,
                        hyperparams={},
                        score=0.0,
                        search_time=0.0,
                        num_trials=0,
                    )
                    manager._save_config(
                        optimal, os.path.join(manager.results_dir, f"{key}.json")
                    )
                    final_optimal_configs[key] = optimal

            for task in TASKS:
                for (masker_name, full_config, masker_classes) in to_optimize_configs:
                    key = f"{model}_{task}_{masker_name}".replace("/", "_")

                    optimal = manager.search_optimal_config(
                        model_config["model_name"],
                        task,
                        masker_name,
                        masker_classes,
                        full_config,
                        actors_per_gpu=group_actors_per_gpu,
                        gpus_per_actor=group_gpus_per_actor,
                    )
                    final_optimal_configs[key] = optimal

    return final_optimal_configs

def main() -> None:
    """Hyperparameter search for sparse attention methods.
    
    All configuration is loaded from OPTIMIZATION_EXPERIMENT.py. Modify that file to change
    search parameters instead of passing command-line arguments.
    """

    if not ray.is_initialized():
        ray.init(ignore_reinit_error=True, log_to_driver=False, 
                runtime_env={"working_dir": str(root_path)})
    
    run_search()
    ray.shutdown()


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )
    main()
