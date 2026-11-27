"""EMEN 7030: start distributions for training-time rollouts.

The registered trainer validates candidates and collects online data from the
expert's "reference" resets: a mid-stride walking frame anywhere on the field.
The course evaluation instead starts the robot standing still (reset_mode
"default") 0.4-3 m from the ball, turned up to 60 degrees away from it
(``evaluate_q1.place_case``).  ``matched`` rollouts use that start family with
continuously sampled parameters and their own seeds, so checkpoint selection
and online data see the evaluated start distribution without ever touching
the public evaluation seeds (20261103-20261142) or its 24 fixed cases.
"""

from __future__ import annotations

import numpy as np

START_MODES = ("reference", "matched")

# Ranges cover the course evaluation's fixed cases: distances 0.4/0.8/1.5/3.0 m,
# headings -60/0/60 deg, balls at (-1, 0) and (1, 1), plus its 5 cm / 5 deg jitter.
MATCHED_DISTANCE_M = (0.4, 3.0)
MATCHED_HEADING_DEG = (-60.0, 60.0)
MATCHED_BALL_X_M = (-1.5, 1.5)
MATCHED_BALL_Y_M = (-0.5, 1.5)

# Seed blocks for matched rollouts; both lie far below the public evaluation
# seeds 20261103-20261142.
MATCHED_VALIDATION_SEED = 9_100_000
PUBLIC_EVALUATION_SEEDS = range(20261103, 20261143)


def matched_case(seed: int) -> dict:
    """A course-evaluation-style start, fully determined by ``seed``."""
    if int(seed) in PUBLIC_EVALUATION_SEEDS:
        raise ValueError(f"Seed {seed} is a public course-evaluation seed")
    rng = np.random.default_rng([7030, int(seed)])
    return dict(
        distance=float(rng.uniform(*MATCHED_DISTANCE_M)),
        heading_degrees=float(rng.uniform(*MATCHED_HEADING_DEG)),
        ball_xy=(float(rng.uniform(*MATCHED_BALL_X_M)), float(rng.uniform(*MATCHED_BALL_Y_M))),
        seed=int(seed),
    )


def matched_validation_seeds(count: int) -> list[int]:
    return [MATCHED_VALIDATION_SEED + index for index in range(int(count))]


def make_player(seed: int, start: str):
    """Build a bounded expert player whose episode starts as ``start`` prescribes."""
    from expert.control import BoundedSoccerPlayer

    if start == "reference":
        return BoundedSoccerPlayer(seed=seed, reset_mode="reference"), None
    if start == "matched":
        from evaluate_q1 import place_case

        player = BoundedSoccerPlayer(seed=seed, reset_mode="default")
        case = matched_case(seed)
        place_case(player, case)
        return player, case
    raise ValueError(f"Unknown start mode {start!r}; expected one of {START_MODES}")
