"""EMEN7029: compliant kicking student - random init, imitation, DAgger.

Course rules (Q&A, 6 Dec 2026): teacher weights may generate training data
and provide reference signals, but must not initialise or be fine-tuned into a
student.  Here the student is a freshly, randomly initialised VisionPolicy.
The teacher (model_17800.pth) is only ever called to label observation
histories with the action it would take.

1. Behaviour cloning on the course dataset q1_bounded_v1 (train split),
   labels = teacher actions on the recorded histories.
2. DAgger rounds: the current student plays course-style standing starts and
   the training resets; every history it visits is labelled by the teacher and
   added to the training set; the student is retrained on the aggregate.
3. After every round, 96 full games from standing starts (seeds 9_950_000+)
   pick the version kept as best.pt.

    python -m q1_soccer.distill --output logs/emen7030/distill/student
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import time
from pathlib import Path

import numpy as np
import torch

from . import ROOT

TEACHER = ROOT / "shared/supermimic/expert/checkpoints/model_17800.pth"
DATASET = ROOT / "shared/supermimic/expert/datasets/q1_bounded_v1"
DAGGER_SEED = 9_900_000
VALIDATION_SEED = 9_950_000


class MixedPolicy(torch.nn.Module):
    """DAgger roll-in: the teacher acts with probability beta, otherwise the student.

    Only data collection uses this; every visited history is labelled with the
    teacher's action and only the student is trained or saved.
    """

    def __init__(self, student, teacher, beta: float):
        super().__init__()
        self.student, self.teacher, self.beta = student, teacher, float(beta)

    def forward(self, history, goal=None):
        if self.beta > 0 and float(torch.rand(())) < self.beta:
            return self.teacher(history)
        return self.student(history)


def config():
    import yaml
    from expert.runtime import ROOT as EXPERT_ROOT

    return yaml.safe_load((EXPERT_ROOT / "configs/Q1.yaml").read_text())


def histories(obs: torch.Tensor, initial: torch.Tensor, frames: torch.Tensor) -> torch.Tensor:
    """50-frame newest-first histories, padded with the reset history (as ExpertReplay)."""
    indexes = frames[:, None] - torch.arange(50)[None]
    observed = obs[indexes.clamp_min(0)]
    padding = initial[(-indexes).clamp(0, 49)]
    return torch.where((indexes >= 0)[..., None], observed, padding)


class Buffer:
    def __init__(self):
        self.episodes = []  # dict(obs, initial, labels, source)

    def add(self, obs, initial, teacher, device, source):
        obs = torch.as_tensor(obs, dtype=torch.float32)
        initial = torch.as_tensor(initial, dtype=torch.float32)
        labels = []
        with torch.no_grad():
            for start in range(0, len(obs), 4096):
                frames = torch.arange(start, min(start + 4096, len(obs)))
                labels.append(teacher(histories(obs, initial, frames).to(device)).cpu())
        self.episodes.append(dict(obs=obs, initial=initial, labels=torch.cat(labels), source=source))

    def steps(self, source=None):
        return sum(len(e["obs"]) for e in self.episodes if source in (None, e["source"]))

    def sample(self, batch, generator, dagger_share):
        groups = {s: [e for e in self.episodes if e["source"] == s] for s in ("dataset", "dagger")}
        groups = {s: g for s, g in groups.items() if g}
        shares = {"dataset": 1.0} if "dagger" not in groups else \
            {"dataset": 1 - dagger_share, "dagger": dagger_share} if "dataset" in groups else {"dagger": 1.0}
        hs, ys = [], []
        for source, share in shares.items():
            episodes = groups[source]
            n = max(1, round(batch * share))
            lengths = torch.tensor([len(e["obs"]) for e in episodes], dtype=torch.float)
            picks = torch.multinomial(lengths, n, replacement=True, generator=generator)
            for index in picks.unique():
                e = episodes[int(index)]
                count = int((picks == index).sum())
                frames = torch.randint(len(e["obs"]), (count,), generator=generator)
                hs.append(histories(e["obs"], e["initial"], frames))
                ys.append(e["labels"][frames])
        return torch.cat(hs), torch.cat(ys)


def dataset_episodes(directory: Path):
    for line in (directory / "index.jsonl").read_text().splitlines():
        row = json.loads(line)
        if row["split"] != "train":
            continue
        with np.load(directory / f"{row['episode_id']}.npz") as shard:
            yield shard["observations"], shard["initial_history"]


def save(path: Path, student, meta: dict):
    payload = dict(format="primebot_supermimic_soccer_v1", iteration=meta["round"], actor=student.state_dict(),
                   training_revision="emen7029_distill_dagger_v1", initialization="random",
                   teacher_use="action labels (reference signal) and course dataset only",
                   teacher_sha256=hashlib.sha256(TEACHER.read_bytes()).hexdigest(), distill=meta)
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=10, help="DAgger rounds after behaviour cloning")
    parser.add_argument("--bc-steps", type=int, default=4000)
    parser.add_argument("--round-steps", type=int, default=2000)
    parser.add_argument("--episodes-per-round", type=int, default=160)
    parser.add_argument("--max-control-steps", type=int, default=1500)
    parser.add_argument("--batch", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--dagger-share", type=float, default=0.7)
    parser.add_argument("--beta", type=float, default=0.5, help="teacher roll-in share in round 1, halved each round")
    parser.add_argument("--validation-episodes", type=int, default=96)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--seed", type=int, default=7030101)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dataset-episodes", type=int, default=0, help="limit (0 = all; for tests)")
    args = parser.parse_args(argv)

    from .models import VisionPolicy
    from .rollout import NativeRollouts

    torch.manual_seed(args.seed)
    cfg = config()
    student = VisionPolicy(cfg).to(args.device)  # random initialisation: no checkpoint argument
    teacher = VisionPolicy(cfg, TEACHER).to(args.device).eval().requires_grad_(False)
    optimizer = torch.optim.Adam(student.parameters(), lr=args.lr)
    generator = torch.Generator().manual_seed(args.seed)
    rollouts = NativeRollouts(args.workers)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "config.json").write_text(json.dumps(dict(vars(args), output=str(args.output),
        device=args.device, teacher=str(TEACHER), dataset=str(DATASET)), indent=2) + "\n")
    log = (args.output / "metrics.jsonl").open("a")
    buffer = Buffer()
    for index, (obs, initial) in enumerate(dataset_episodes(DATASET)):
        if args.dataset_episodes and index >= args.dataset_episodes:
            break
        buffer.add(obs, initial, teacher, args.device, "dataset")
    print(f"dataset: {len(buffer.episodes)} episodes, {buffer.steps()} labelled steps", flush=True)
    validation_seeds = [VALIDATION_SEED + i for i in range(args.validation_episodes)]
    best, dagger_next = -1.0, DAGGER_SEED

    def train(steps):
        student.train()
        losses = []
        for _ in range(steps):
            h, y = buffer.sample(args.batch, generator, args.dagger_share)
            loss = torch.nn.functional.mse_loss(student(h.to(args.device)), y.to(args.device))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(float(loss))
        student.eval()
        return float(np.mean(losses[-100:]))

    for r in range(args.rounds + 1):
        started = time.monotonic()
        record = dict(round=r)
        if r > 0:
            half = args.episodes_per_round // 2
            seeds = list(range(dagger_next, dagger_next + args.episodes_per_round))
            dagger_next += args.episodes_per_round
            cpu_student = VisionPolicy(cfg)
            cpu_student.load_state_dict({k: v.cpu() for k, v in student.state_dict().items()})
            beta = args.beta * 0.5 ** (r - 1)
            actor = MixedPolicy(cpu_student, VisionPolicy(cfg, TEACHER), beta) if beta >= 0.01 else cpu_student
            record["beta"] = beta if beta >= 0.01 else 0.0
            with contextlib.redirect_stdout(io.StringIO()):
                visited = rollouts.run(actor, seeds[:half], max_steps=args.max_control_steps, start="matched") + \
                    rollouts.run(actor, seeds[half:], max_steps=args.max_control_steps, start="reference")
            for arrays, meta in visited:
                if len(arrays["observations"]):
                    buffer.add(arrays["observations"], arrays["initial_history"], teacher, args.device, "dagger")
            record.update(dagger_episodes=len(visited), dagger_steps=buffer.steps("dagger"),
                          rollout_goal_rate=float(np.mean([m.get("verified_success", False) for _, m in visited])),
                          rollout_fall_rate=float(np.mean([m.get("termination") == "fall" for _, m in visited])))
        record["loss"] = train(args.bc_steps if r == 0 else args.round_steps)
        cpu_student = VisionPolicy(cfg)
        cpu_student.load_state_dict({k: v.cpu() for k, v in student.state_dict().items()})
        validation = rollouts.evaluate(cpu_student, validation_seeds, start="matched")
        record["validation"] = {k: v for k, v in validation.items() if k != "seeds"}
        record["seconds"] = round(time.monotonic() - started, 1)
        if validation["verified_success_rate"] > best or r == 0:
            best = max(best, validation["verified_success_rate"])
            record["accepted_as_best"] = True
            save(args.output / "best.pt", cpu_student, dict(round=r, validation=record["validation"]))
        save(args.output / "latest.pt", cpu_student, dict(round=r, validation=record["validation"]))
        log.write(json.dumps(record) + "\n"); log.flush()
        print(json.dumps(record), flush=True)
    (args.output / "status.json").write_text(json.dumps(dict(status="completed", best_goal_rate=best)) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
