# EMEN7029 group project: submission guide

Team: Adedokun Segun Damilare (MC642323), Salaudeen Teslim Ademola (MC635687),
LAM KA IAN (MC553914), Yang Chen (MC650129).

Q1 humanoid, S-shaped pole weaving and soccer kicking. This file lists what we
submit, how each checkpoint was produced and how to reproduce every number in
the report. Folder names such as `scripts/emen7030/` and `logs/emen7030/` and
the training seeds 7030101 to 7030103 are internal labels from the start of the
project; they are recorded inside our logs and checkpoint paths, so we kept them.

## Final checkpoints

| Task | File in the submission | SHA-256 | Official result (40 episodes) |
| --- | --- | --- | --- |
| Pole weaving | `logs/emen7030/baseline/s7030102/run-20261129-071007/best.pt` | `595b629b8459845ee1dfb2b96dbe085d1f87db24fe4d8b6d490472a389c720f0` | 40/40, 15.00/15 |
| Soccer kicking | `logs/emen7030/es/es-student/best.pt` | `18e7719da34fb28479e28cf18e1380ada95d5c3858cf4ec2d3cdbff62a3d2c94` | 24/40, 10.50/15 |

Both load through the unified entry point with `--checkpoint`; no reference or
teacher weights are loaded during evaluation.

Official evaluation outputs (unchanged `python -m course_evaluation`, seeds
20261103-20261142):

- Pole: `logs/emen7030/results/baseline-s7030102-course.json` and `.csv`
- Kicking: `logs/emen7030/results/kick-compliant-course.json` and `.csv`
  (`kick-compliant-course-run1.*` is an identical earlier run of the same checkpoint)

## Use of course weights and data (course Q&A, 6 December 2026)

- Pole weaving starts from the course warmup checkpoint
  `courses/pole-weaving/pole_task/assets/checkpoints/warmup-checkpoint_2000.pt`
  (permitted, Question 5). `pole-demo.pt` was used for comparison only.
- The submitted kicking policy is **randomly initialised**. The teacher
  `shared/supermimic/expert/checkpoints/model_17800.pth` is used only to label
  observation histories, and the teacher-generated dataset
  `shared/supermimic/expert/datasets/q1_bounded_v1` for behaviour cloning
  (permitted, Questions 3, 4 and 6). The checkpoint contains only the student's
  weights (`initialization: random` in its metadata).
- Kicking runs under `logs/emen7030/kick/` and `logs/emen7030/es/es-main`,
  `logs/emen7030/es/es-goal` were initialised from the teacher by the course
  pipeline. They are reported as experiments and are **not** submitted.

## Environment

- Workstation: Ubuntu, Intel i7-12700 (20 threads), NVIDIA RTX 3090 24 GB.
- Python 3.11.18, torch 2.9.0+cu128, mujoco 3.17.0, numpy 2.4.6; full
  `pip freeze`, commit and hardware in `logs/emen7030/results/environment.txt`.
- Setup on a fresh machine: `bash scripts/emen7030/setup_workstation.sh`
  (Miniconda from conda-forge, `pip install -r requirements.txt`,
  `pip install --no-deps -e .`, downloads of the warmup checkpoint, the soccer
  teacher and the dataset).

## Reproduce

Run from the repository root with the `env_q1` environment active.

### Pole weaving

```bash
# train (baseline config, seed 7030102; 2,000 warmup + 500 actor updates)
CONFIGS=baseline SEEDS=7030102 bash scripts/emen7030/run_all.sh
# official evaluation of the submitted checkpoint
python -m course_evaluation --task pole-weaving \
  --checkpoint logs/emen7030/baseline/s7030102/run-20261129-071007/best.pt \
  --output logs/emen7030/results/baseline-s7030102-course.json
```

### Soccer kicking (compliant pipeline)

```bash
# 1. random-init student: behaviour cloning + 10 DAgger rounds with teacher labels
python -m q1_soccer.distill --output logs/emen7030/distill/student --workers 16
# 2. evolution strategies from the student's best.pt (16 h)
python -m q1_soccer.es_finetune --init logs/emen7030/distill/student/best.pt \
  --output logs/emen7030/es/es-student --train-seed 9560000 --validation-seed 9660000 \
  --workers 16 --generations 4000 --hours 16
# (steps 1-2 together: bash scripts/emen7030/start_compliant.sh)
# 3. binding selection on 600 new standing starts (seeds 9,850,000+)
python scripts/emen7030/compare_final.py --incumbent logs/emen7030/distill/student/best.pt \
  --challenger logs/emen7030/es/es-student/best.pt --seed 9850000 \
  --output logs/emen7030/results/kick-compliant-comparison.json
# 4. official evaluation
python -m course_evaluation --task kicking --checkpoint logs/emen7030/es/es-student/best.pt \
  --output logs/emen7030/results/kick-compliant-course.json
```

Configurations are recorded next to each run (`config.json`), training curves in
`metrics.jsonl`, logs in `logs/emen7030/*.log` and `logs/emen7030/results/*.log`.
Policies act deterministically (network output, no sampling).

### Results video

```bash
python scripts/emen7030/record_video.py --out logs/emen7030/video-final \
  --kick-checkpoint logs/emen7030/es/es-student/best.pt \
  --kick-json logs/emen7030/results/kick-compliant-course.json \
  --kick-name "kicking: random-init student, DAgger + ES (gen 960)" \
  --kick-caption "Note: this policy dribbles the ball into the goal; goals count as verified successes." \
  --pole-episodes 1 2 --kick-episodes 2 9 15 16 19 20 22 26 33 14 1 13 21 31 35
```

## Team modifications (code)

- `shared/supermimic/q1_soccer/distill.py` - compliant student (BC + DAgger, teacher labels only)
- `shared/supermimic/q1_soccer/es_finetune.py` - evolution-strategies fine-tuning in the simulator
- `shared/supermimic/q1_soccer/starts.py`, `rollout.py`, `train.py`, `trust.py`, `data.py`,
  `algorithm.py`, `robot.py` - opt-in options for the world-model experiments
  (matched starts, learning-rate decay, failure data); defaults keep the course behaviour
- `courses/pole-weaving/pole_task/improvements.py`, `stress.py` - weaving clearance reward,
  pole-input unfreezing, push options and stress test
- `scripts/emen7030/` - run, selection, analysis, packaging and video scripts
- `tests/test_kicking_starts.py`, `tests/test_pole_improvements.py`
