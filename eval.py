import os

os.environ["MUJOCO_GL"] = "egl"

import time
from pathlib import Path

import hydra
import numpy as np
import stable_pretraining as spt
import torch
from omegaconf import DictConfig, OmegaConf
from sklearn import preprocessing
from torchvision.transforms import v2 as transforms
import stable_worldmodel as swm

def img_transform(cfg):
    transform = transforms.Compose(
        [
            transforms.ToImage(),
            transforms.ToDtype(torch.float32, scale=True),
            transforms.Normalize(**spt.data.dataset_stats.ImageNet),
            transforms.Resize(size=cfg.eval.img_size),
        ]
    )
    return transform


def get_episodes_length(dataset, episodes):
    col_name = "episode_idx" if "episode_idx" in dataset.column_names else "ep_idx"

    episode_idx = dataset.get_col_data(col_name)
    step_idx = dataset.get_col_data("step_idx")
    lengths = []
    for ep_id in episodes:
        lengths.append(np.max(step_idx[episode_idx == ep_id]) + 1)
    return np.array(lengths)


def get_dataset(cfg, dataset_name):
    keys_to_cache = OmegaConf.to_container(cfg.dataset.keys_to_cache, resolve=True)
    raw_cache_dir = (
        cfg.get("cache_dir", None)
        or os.environ.get("LOCAL_DATASET_DIR")
        or swm.data.utils.get_cache_dir()
    )
    cache_root = Path(raw_cache_dir)

    candidates = []
    ds_path = Path(dataset_name)
    if ds_path.is_absolute():
        candidates.extend(
            [
                ds_path,
                Path(f"{dataset_name}.h5"),
                Path(f"{dataset_name}.hdf5"),
                Path(f"{dataset_name}.lance"),
            ]
        )
    else:
        for base in (cache_root, cache_root / "datasets"):
            candidates.extend(
                [
                    base / dataset_name,
                    base / f"{dataset_name}.h5",
                    base / f"{dataset_name}.hdf5",
                    base / f"{dataset_name}.lance",
                ]
            )

    for candidate in candidates:
        if candidate.is_file() or (
            candidate.is_dir()
            and (
                candidate.suffix == ".lance"
                or any(candidate.glob("*.h5"))
                or any(candidate.glob("*.hdf5"))
                or any(candidate.glob("*.lance"))
            )
        ):
            return swm.data.load_dataset(
                str(candidate),
                keys_to_cache=keys_to_cache,
            )

    return swm.data.HDF5Dataset(
        dataset_name,
        keys_to_cache=keys_to_cache,
        cache_dir=cache_root,
    )

class _GradientLossLoggerCallback:
    """Logs start and end planning loss per environment for GradientSolver."""

    output_key = "gd_loss_summary"

    def __init__(self, n_steps: int):
        self.n_steps = n_steps
        self.replan_call = 0
        self.history = []
        self._rows = []
        self._batch_start_min = None
        self._batch_end_min = None
        self._batch_start_mean = None
        self._batch_end_mean = None

    def reset(self) -> None:
        self.replan_call += 1
        self._rows = []
        self._batch_start_min = None
        self._batch_end_min = None
        self._batch_start_mean = None
        self._batch_end_mean = None
        print(
            f"\n[GD Plan #{self.replan_call}] per-env loss (best / mean across samples, n_steps={self.n_steps}):",
            flush=True,
        )

    def _flush_batch(self) -> None:
        if self._batch_start_min is None or self._batch_end_min is None:
            return
        for s_min, e_min, s_mean, e_mean in zip(
            self._batch_start_min,
            self._batch_end_min,
            self._batch_start_mean,
            self._batch_end_mean,
        ):
            env_idx = len(self._rows)
            drop = s_min - e_min
            self._rows.append(
                {
                    "env": env_idx,
                    "start_best": s_min,
                    "end_best": e_min,
                    "drop_best": drop,
                    "start_mean": s_mean,
                    "end_mean": e_mean,
                }
            )
            print(
                f"  env {env_idx:02d}: start={s_min:.4f} -> end={e_min:.4f} "
                f"(drop={drop:+.4f}) | mean: {s_mean:.4f} -> {e_mean:.4f}",
                flush=True,
            )
        self._batch_start_min = None
        self._batch_end_min = None
        self._batch_start_mean = None
        self._batch_end_mean = None

    def start_batch(self) -> None:
        self._flush_batch()

    def __call__(self, step: int, params, cost, costs) -> None:
        c = costs.detach()
        cur_min = c.min(dim=1).values.cpu().tolist()
        cur_mean = c.mean(dim=1).cpu().tolist()
        if self._batch_start_min is None:
            self._batch_start_min = cur_min
            self._batch_start_mean = cur_mean
        self._batch_end_min = cur_min
        self._batch_end_mean = cur_mean

    def end_solve(self) -> None:
        self._flush_batch()
        if self._rows:
            n = len(self._rows)
            avg_s_min = sum(r["start_best"] for r in self._rows) / n
            avg_e_min = sum(r["end_best"] for r in self._rows) / n
            avg_s_mean = sum(r["start_mean"] for r in self._rows) / n
            avg_e_mean = sum(r["end_mean"] for r in self._rows) / n
            print(
                f"[GD Plan #{self.replan_call}] AVG ({n} envs): "
                f"start={avg_s_min:.4f} -> end={avg_e_min:.4f} "
                f"(drop={avg_s_min - avg_e_min:+.4f}) | "
                f"mean: {avg_s_mean:.4f} -> {avg_e_mean:.4f}",
                flush=True,
            )
            self.history.append(
                {
                    "replan": self.replan_call,
                    "n_envs": n,
                    "avg_start_best": avg_s_min,
                    "avg_end_best": avg_e_min,
                    "avg_start_mean": avg_s_mean,
                    "avg_end_mean": avg_e_mean,
                    "per_env": list(self._rows),
                }
            )


def _patch_gradient_solver(solver):
    """Work around stable_worldmodel GradientSolver.init_action CPU/CUDA mismatch
    and attach per-env start/end planning loss logging.

    prepare_init_action returns a full-horizon CPU tensor when the model is not
    Actionable, so remaining == 0 and GradientSolver.init_action skips
    `.to(self.device)` before adding CUDA noise.
    """
    grad_solver_cls = getattr(swm.solver, "GradientSolver", None)
    if grad_solver_cls is None or not isinstance(solver, grad_solver_cls):
        return solver

    orig_init_action = solver.init_action

    def _init_action_on_device(
        n_envs: int, actions: torch.Tensor | None = None
    ) -> None:
        if actions is not None:
            target_device = (
                solver.device if actions.shape[1] >= solver.horizon else "cpu"
            )
            actions = actions.to(device=target_device, dtype=solver.dtype)
        return orig_init_action(n_envs, actions)

    solver.init_action = _init_action_on_device

    if hasattr(solver, "callbacks") and not any(
        isinstance(cb, _GradientLossLoggerCallback) for cb in solver.callbacks
    ):
        solver.callbacks.append(_GradientLossLoggerCallback(n_steps=solver.n_steps))

    return solver


@hydra.main(version_base=None, config_path="./config/eval", config_name="pusht")
def run(cfg: DictConfig):
    """Run evaluation of dinowm vs random policy."""
    assert (
        cfg.plan_config.horizon * cfg.plan_config.action_block <= cfg.eval.eval_budget
    ), "Planning horizon must be smaller than or equal to eval_budget"

    # create world environment
    cfg.world.max_episode_steps = 2 * cfg.eval.eval_budget
    world = swm.World(**cfg.world, image_shape=(224, 224))

    # create the transform
    transform = {
        "pixels": img_transform(cfg),
        "goal": img_transform(cfg),
    }

    dataset = get_dataset(cfg, cfg.eval.dataset_name)
    stats_dataset = dataset  # get_dataset(cfg, cfg.dataset.stats)
    col_name = "episode_idx" if "episode_idx" in dataset.column_names else "ep_idx"
    ep_indices, _ = np.unique(stats_dataset.get_col_data(col_name), return_index=True)

    process = {}
    for col in cfg.dataset.keys_to_cache:
        if col in ["pixels"]:
            continue
        processor = preprocessing.StandardScaler()
        col_data = stats_dataset.get_col_data(col)
        col_data = col_data[~np.isnan(col_data).any(axis=1)]
        processor.fit(col_data)
        process[col] = processor

        if col != "action":
            process[f"goal_{col}"] = process[col]

    # -- run evaluation
    policy = cfg.get("policy", "random")

    if policy != "random":
        model = swm.wm.utils.load_pretrained(cfg.policy)
        model = model.to("cuda")
        model = model.eval()
        model.requires_grad_(False)
        model.interpolate_pos_encoding = True
        config = swm.PlanConfig(**cfg.plan_config)
        solver = hydra.utils.instantiate(cfg.solver, model=model)
        solver = _patch_gradient_solver(solver)
        policy = swm.policy.WorldModelPolicy(
            solver=solver, config=config, process=process, transform=transform
        )

    else:
        policy = swm.policy.RandomPolicy()

    results_path = (
        Path(swm.data.utils.get_cache_dir(), cfg.policy).parent
        if cfg.policy != "random"
        else Path(__file__).parent
    )

    # sample the episodes and the starting indices
    episode_len = get_episodes_length(dataset, ep_indices)
    max_start_idx = episode_len - cfg.eval.goal_offset_steps - 1
    max_start_idx_dict = {ep_id: max_start_idx[i] for i, ep_id in enumerate(ep_indices)}
    # Map each dataset row’s episode_idx to its max_start_idx
    col_name = "episode_idx" if "episode_idx" in dataset.column_names else "ep_idx"
    max_start_per_row = np.array(
        [max_start_idx_dict[ep_id] for ep_id in dataset.get_col_data(col_name)]
    )

    # remove all the lines of dataset for which dataset['step_idx'] > max_start_per_row
    valid_mask = dataset.get_col_data("step_idx") <= max_start_per_row
    valid_indices = np.nonzero(valid_mask)[0]
    print(valid_mask.sum(), "valid starting points found for evaluation.")

    g = np.random.default_rng(cfg.seed)
    random_episode_indices = g.choice(
        len(valid_indices) - 1, size=cfg.eval.num_eval, replace=False
    )

    # sort increasingly to avoid issues with HDF5Dataset indexing
    random_episode_indices = np.sort(valid_indices[random_episode_indices])

    print(random_episode_indices)

    eval_episodes = dataset.get_row_data(random_episode_indices)[col_name]
    eval_start_idx = dataset.get_row_data(random_episode_indices)["step_idx"]

    if len(eval_episodes) < cfg.eval.num_eval:
        raise ValueError("Not enough episodes with sufficient length for evaluation.")

    world.set_policy(policy)

    results_path.mkdir(parents=True, exist_ok=True)

    start_time = time.time()
    metrics = world.evaluate(
        dataset=dataset,
        start_steps=eval_start_idx.tolist(),
        goal_offset=cfg.eval.goal_offset_steps,
        eval_budget=cfg.eval.eval_budget,
        episodes_idx=eval_episodes.tolist(),
        callables=OmegaConf.to_container(cfg.eval.get("callables"), resolve=True),
        video=results_path,
    )
    end_time = time.time()
    
    print(metrics, flush=True)

    results_path = results_path / cfg.output.filename
    results_path.parent.mkdir(parents=True, exist_ok=True)

    with results_path.open("a") as f:
        f.write("\n")  # separate from previous runs

        f.write("==== CONFIG ====\n")
        f.write(OmegaConf.to_yaml(cfg))
        f.write("\n")

        f.write("==== RESULTS ====\n")
        f.write(f"metrics: {metrics}\n")
        f.write(f"evaluation_time: {end_time - start_time} seconds\n")
        if hasattr(policy, "solver") and hasattr(policy.solver, "callbacks"):
            for cb in policy.solver.callbacks:
                if isinstance(cb, _GradientLossLoggerCallback) and cb.history:
                    for entry in cb.history:
                        f.write(
                            f"gd_plan_{entry['replan']}: "
                            f"avg_start_best={entry['avg_start_best']:.4f}, "
                            f"avg_end_best={entry['avg_end_best']:.4f}, "
                            f"avg_start_mean={entry['avg_start_mean']:.4f}, "
                            f"avg_end_mean={entry['avg_end_mean']:.4f}\n"
                        )


if __name__ == "__main__":
    run()
