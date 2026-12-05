"""EMEN 7030: evolution-strategies fine-tuning of kicking gait initiation.

Model-free, in the native MuJoCo simulator (no world model).  The camera
encoder stays frozen; only the 138k-parameter decoder is perturbed.  Each
generation scores antithetic perturbations on short episodes from course-style
standing starts (q1_soccer.starts.matched_case) and moves the decoder along
the rank-weighted noise (Salimans et al., 2017), with Adam.

Fitness of one short episode (horizon_s seconds of simulated time):
  -1.0 if the robot falls, otherwise +0.5 for staying up,
  + approach  = (start robot-ball distance - closest distance) / start distance, clipped to [0, 1]
  + progress  = ball distance-to-goal reduction in metres, clipped to [0, 1]
  + 2.0 for a goal within the horizon.

Seeds: training starts 9_500_000+, internal validation 9_600_000+.  Both are
disjoint from training-validation (9.1M), selection (9.3M), the final
comparison (9.4M) and the public evaluation seeds (20261103-20261142).

    python -m q1_soccer.es_finetune --init <best.pt> --output logs/emen7030/es/<name>
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import hashlib
import io
import json
import multiprocessing
import time
from pathlib import Path

import numpy as np
import torch

TRAIN_SEED = 9_500_000
VALIDATION_SEED = 9_600_000
_WORKER = {}


def _flat(module) -> torch.Tensor:
    return torch.nn.utils.parameters_to_vector(module.parameters()).detach().clone()


def _set_flat(module, vector) -> None:
    torch.nn.utils.vector_to_parameters(torch.as_tensor(vector, dtype=torch.float32), module.parameters())


def load_actor(path: Path):
    from expert.runtime import ROOT as EXPERT_ROOT
    import yaml

    from .models import VisionPolicy

    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved.get("format") != "primebot_supermimic_soccer_v1":
        raise ValueError("expected a soccer student checkpoint")
    cfg = yaml.safe_load((EXPERT_ROOT / "configs/Q1.yaml").read_text())
    policy = VisionPolicy(cfg)
    policy.load_state_dict(saved["actor"], strict=True)
    return policy.eval().requires_grad_(False), saved


def _init_worker(state_dict):
    torch.set_num_threads(1)
    from expert.runtime import ROOT as EXPERT_ROOT
    import yaml

    from .models import VisionPolicy

    cfg = yaml.safe_load((EXPERT_ROOT / "configs/Q1.yaml").read_text())
    policy = VisionPolicy(cfg)
    policy.load_state_dict(state_dict, strict=True)
    _WORKER["policy"] = policy.eval().requires_grad_(False)


DEFAULT_SHAPE = dict(out_penalty=0.0, goal_bonus=2.0, progress_cap=1.0)


def _episode(policy, seed: int, horizon_s: float | None, shape: dict = DEFAULT_SHAPE) -> dict:
    from .models import RuntimePolicy
    from .starts import make_player

    with contextlib.redirect_stdout(io.StringIO()):
        player, _ = make_player(seed, "matched")
    player.policy = RuntimePolicy(policy) if not isinstance(policy, RuntimePolicy) else policy
    q = player.data.qpos
    root, ball = player.root_addr, player.ball_addr
    goal = np.array([7.0, 0.0])
    d0 = float(np.linalg.norm(q[root:root + 2] - q[ball:ball + 2]))
    g0 = float(np.linalg.norm(q[ball:ball + 2] - goal))
    closest = d0
    limit = None if horizon_s is None else int(round(horizon_s / player.model.opt.timestep))
    steps, cause = 0, None
    while limit is None or steps < limit:
        cause = player.step(auto_reset=False)
        steps += 1
        if cause:
            break
        if steps % player.decimation == 0:
            closest = min(closest, float(np.linalg.norm(q[root:root + 2] - q[ball:ball + 2])))
    progress = g0 - float(np.linalg.norm(q[ball:ball + 2] - goal))
    approach = (d0 - closest) / max(d0, 0.3)
    base = -1.0 if cause == "fall" else 0.5 - (shape["out_penalty"] if cause == "out" else 0.0)
    fitness = base + float(np.clip(approach, 0, 1)) + float(np.clip(progress, 0, shape["progress_cap"])) \
        + (shape["goal_bonus"] if cause == "goal" else 0.0)
    return dict(seed=seed, cause=cause, steps=steps, fitness=fitness, approach=approach, progress=progress)


def _score(task):
    vector, seeds, horizon_s, shape = task
    policy = copy.deepcopy(_WORKER["policy"])
    _set_flat(policy.decoder, vector)
    from .models import RuntimePolicy

    runtime = RuntimePolicy(policy)
    rows = [_episode(runtime, seed, horizon_s, shape) for seed in seeds]
    return float(np.mean([row["fitness"] for row in rows])), rows


def _validate(pool, base, seeds, chunk):
    tasks = [(base, seeds[i:i + chunk], None, DEFAULT_SHAPE) for i in range(0, len(seeds), chunk)]
    rows = [row for _, part in pool.map(_score, tasks) for row in part]
    return dict(
        episodes=len(rows),
        goal_rate=float(np.mean([r["cause"] == "goal" for r in rows])),
        fall_rate=float(np.mean([r["cause"] == "fall" for r in rows])),
        timeout_rate=float(np.mean([r["cause"] == "timeout" for r in rows])),
    )


def save_checkpoint(path: Path, policy, source: dict, meta: dict) -> None:
    payload = dict(
        format="primebot_supermimic_soccer_v1",
        iteration=meta["generation"],
        actor=policy.state_dict(),
        training_revision="emen7030_es_decoder_v1",
        training_data_policy="model_free_es_simulator_v1",
        source_checkpoint_sha256=source["sha256"],
        es=meta,
    )
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--init", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--generations", type=int, default=600)
    parser.add_argument("--pairs", type=int, default=24, help="antithetic pairs per generation")
    parser.add_argument("--starts", type=int, default=8, help="training starts per perturbation")
    parser.add_argument("--horizon-s", type=float, default=5.0)
    parser.add_argument("--sigma", type=float, default=0.005)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--validate-every", type=int, default=20)
    parser.add_argument("--validation-episodes", type=int, default=96)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--seed", type=int, default=7030101)
    parser.add_argument("--hours", type=float, default=0.0, help="stop after this many hours (0 = no limit)")
    parser.add_argument("--train-seed", type=int, default=TRAIN_SEED)
    parser.add_argument("--validation-seed", type=int, default=VALIDATION_SEED)
    parser.add_argument("--out-penalty", type=float, default=0.0, help="subtracted when the ball leaves the field")
    parser.add_argument("--goal-bonus", type=float, default=2.0)
    parser.add_argument("--progress-cap", type=float, default=1.0, help="metres of ball progress rewarded")
    args = parser.parse_args(argv)

    policy, saved = load_actor(args.init)
    args.output.mkdir(parents=True, exist_ok=True)
    resume = args.output / "latest.pt"
    source = dict(path=str(args.init), sha256=hashlib.sha256(args.init.read_bytes()).hexdigest())
    state = dict(generation=0, best_goal_rate=-1.0, adam_m=None, adam_v=None)
    if resume.is_file():
        policy, previous = load_actor(resume)
        state.update(previous["es"]["state"])
        print(f"resuming at generation {state['generation']}", flush=True)
    initial = _flat(load_actor(args.init)[0].decoder).numpy().astype(np.float64)
    base = _flat(policy.decoder).numpy().astype(np.float64)
    m = np.zeros_like(base) if state["adam_m"] is None else state["adam_m"].numpy().astype(np.float64)
    v = np.zeros_like(base) if state["adam_v"] is None else state["adam_v"].numpy().astype(np.float64)
    (args.output / "config.json").write_text(json.dumps(dict(vars(args), init=str(args.init),
        source_sha256=source["sha256"]), indent=2, default=str) + "\n")
    validation_seeds = [args.validation_seed + i for i in range(args.validation_episodes)]
    shape = dict(out_penalty=args.out_penalty, goal_bonus=args.goal_bonus, progress_cap=args.progress_cap)
    started = time.monotonic()
    context = multiprocessing.get_context("spawn")
    with context.Pool(args.workers, initializer=_init_worker, initargs=(policy.state_dict(),)) as pool, \
            (args.output / "metrics.jsonl").open("a") as log:
        if state["best_goal_rate"] < 0:
            first = _validate(pool, base, validation_seeds, max(1, args.validation_episodes // args.workers))
            state["best_goal_rate"] = first["goal_rate"]
            save_checkpoint(args.output / "best.pt", policy, source, dict(generation=0, validation=first, state={}))
            log.write(json.dumps(dict(generation=0, validation=first, accepted_as_best=True)) + "\n"); log.flush()
            print("start validation", first, flush=True)
        while state["generation"] < args.generations:
            if args.hours and time.monotonic() - started > args.hours * 3600:
                print("time limit reached", flush=True)
                break
            g = state["generation"] + 1
            rng = np.random.default_rng([args.seed, g])
            noise = rng.standard_normal((args.pairs, base.size))
            seeds = [args.train_seed + (g * args.starts + i) % 40_000 for i in range(args.starts)]
            tasks = [(base + sign * args.sigma * eps, seeds, args.horizon_s, shape) for eps in noise for sign in (1, -1)]
            t0 = time.monotonic()
            results = pool.map(_score, tasks)
            fitness = np.array([f for f, _ in results]).reshape(args.pairs, 2)
            ranks = np.argsort(np.argsort(fitness.ravel())).reshape(fitness.shape) / (fitness.size - 1) - 0.5
            gradient = ((ranks[:, 0] - ranks[:, 1])[:, None] * noise).sum(0) / (2 * args.pairs * args.sigma)
            m = 0.9 * m + 0.1 * gradient
            v = 0.999 * v + 0.001 * gradient ** 2
            step = args.lr * (m / (1 - 0.9 ** g)) / (np.sqrt(v / (1 - 0.999 ** g)) + 1e-8)
            base = base + step
            rows = [row for _, part in results for row in part]
            record = dict(
                generation=g, seconds=round(time.monotonic() - t0, 1),
                fitness_mean=float(fitness.mean()), fitness_max=float(fitness.max()),
                fall_rate=float(np.mean([r["cause"] == "fall" for r in rows])),
                approach_mean=float(np.mean([r["approach"] for r in rows])),
                step_rms=float(np.sqrt(np.mean(step ** 2))),
                drift_rms=float(np.sqrt(np.mean((base - initial) ** 2))),
            )
            state.update(generation=g)
            _set_flat(policy.decoder, base)
            if g % args.validate_every == 0 or g == args.generations:
                validation = _validate(pool, base, validation_seeds, max(1, args.validation_episodes // args.workers))
                record["validation"] = validation
                if validation["goal_rate"] > state["best_goal_rate"]:
                    state["best_goal_rate"] = validation["goal_rate"]
                    record["accepted_as_best"] = True
                    save_checkpoint(args.output / "best.pt", policy, source, dict(generation=g, validation=validation, state={}))
            if g % 10 == 0 or g == args.generations:
                save_checkpoint(resume, policy, source, dict(generation=g, state=dict(state, adam_m=torch.from_numpy(m), adam_v=torch.from_numpy(v))))
            log.write(json.dumps(record) + "\n"); log.flush()
            print(json.dumps(record), flush=True)
    (args.output / "status.json").write_text(json.dumps(dict(status="completed", generation=state["generation"],
        best_goal_rate=state["best_goal_rate"])) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
