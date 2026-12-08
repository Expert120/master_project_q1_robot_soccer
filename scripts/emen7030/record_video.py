"""Record the EMEN7029 results-video clips from the submitted checkpoints.

    python scripts/emen7030/record_video.py
    MUJOCO_GL=egl python scripts/emen7030/record_video.py     # if no window system

Replays episodes of the OFFICIAL course evaluation (same seeds, start offsets
and code path as `python -m course_evaluation`) and renders them off-screen at
real time (1.0x, 50 frames per second, one frame per control step).  Every
frame is labelled with task, policy name, checkpoint SHA-256 prefix, official
episode number and seed, playback speed and simulated time.  Title cards show
the aggregate 40-episode results, so the chosen episodes are not presented as
typical.  The replayed outcome is checked against the official JSON and any
mismatch is printed and written on the clip.

Default selection (override with --pole-episodes / --kick-episodes):
  pole weaving: the first two official episodes (all 40 succeed)
  kicking: the first verified success, the first fall and the first timeout

Output: logs/emen7030/video/clips/*.mp4, logs/emen7030/video/emen7029_results.mp4,
logs/emen7030/video/manifest.json.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import sys
from pathlib import Path

import numpy as np

FPS = 50
ROOT = Path("logs/emen7030")
POLE_CKPT = ROOT / "baseline/s7030102/run-20261129-071007/best.pt"
POLE_JSON = ROOT / "results/baseline-s7030102-course.json"
POLE_NAME = "pole baseline, seed 7030102, update 2050"
KICK_CKPT = ROOT / "kick/matched-lr1e-4/s7030102/q1-robot-supermimic-20261130-223653/best.pt"
KICK_JSON = ROOT / "results/kick-matched-lr1e-4-s7030102-course.json"
KICK_NAME = "kicking matched-lr1e-4, seed 7030102"


def sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class Canvas:
    """Off-screen MuJoCo renderer plus a text overlay."""

    def __init__(self, width: int, height: int, blank: bool):
        from PIL import ImageFont

        self.width, self.height, self.blank = width, height, blank
        self.font = ImageFont.load_default(size=max(14, height // 30))
        self.big = ImageFont.load_default(size=max(22, height // 16))
        self.renderer = None
        self.black_frames = 0

    def bind(self, model):
        if self.blank:
            return
        import mujoco

        if self.renderer is not None:  # free the previous GL context first
            self.renderer.close()
            self.renderer = None

        model.vis.global_.offwidth = max(model.vis.global_.offwidth, self.width)
        model.vis.global_.offheight = max(model.vis.global_.offheight, self.height)
        self.renderer = mujoco.Renderer(model, self.height, self.width)
        self.camera = mujoco.MjvCamera()
        self.camera.type = mujoco.mjtCamera.mjCAMERA_FREE

    def scene(self, data, lookat, distance, azimuth, elevation):
        if self.blank:
            return np.zeros((self.height, self.width, 3), np.uint8)
        self.camera.lookat[:] = lookat
        self.camera.distance, self.camera.azimuth, self.camera.elevation = distance, azimuth, elevation
        self.renderer.update_scene(data, self.camera)
        frame = self.renderer.render().copy()
        if frame.max() < 8:
            self.black_frames += 1
            if self.black_frames == 1:
                print("WARNING: rendered frame is black; try MUJOCO_GL=egl or --only kick", flush=True)
        return frame

    def label(self, frame, lines, footer=None):
        from PIL import Image, ImageDraw

        image = Image.fromarray(frame)
        draw = ImageDraw.Draw(image, "RGBA")
        pad, step = 10, self.font.size + 6
        draw.rectangle([0, 0, self.width, pad * 2 + step * len(lines)], fill=(0, 0, 0, 150))
        for i, text in enumerate(lines):
            draw.text((pad, pad + i * step), text, fill=(255, 255, 255), font=self.font)
        if footer:
            draw.rectangle([0, self.height - step * 2 - pad, self.width, self.height], fill=(0, 0, 0, 170))
            draw.text((pad, self.height - step * 2), footer, fill=(255, 230, 120), font=self.big)
        return np.asarray(image)

    def card(self, title, lines):
        from PIL import Image, ImageDraw

        image = Image.new("RGB", (self.width, self.height), (18, 22, 30))
        draw = ImageDraw.Draw(image)
        draw.text((40, 40), title, fill=(255, 255, 255), font=self.big)
        for i, text in enumerate(lines):
            draw.text((40, 60 + self.big.size + 20 + i * (self.font.size + 10)), text, fill=(220, 225, 235), font=self.font)
        return np.asarray(image)


class Film:
    def __init__(self, out_dir: Path, name: str = "emen7029_results.mp4"):
        import imageio

        self.imageio = imageio
        self.out_dir = out_dir
        self.name = name
        (out_dir / "clips").mkdir(parents=True, exist_ok=True)
        self.full = imageio.get_writer(out_dir / name, fps=FPS, codec="libx264", quality=8,
                                       macro_block_size=8)
        self.clip = None
        self.seconds = 0.0

    def start(self, name):
        self.clip = self.imageio.get_writer(self.out_dir / "clips" / f"{name}.mp4", fps=FPS, codec="libx264",
                                            quality=8, macro_block_size=8)

    def add(self, frame, repeat=1):
        for _ in range(repeat):
            self.full.append_data(frame)
            if self.clip is not None:
                self.clip.append_data(frame)
            self.seconds += 1 / FPS

    def stop(self):
        if self.clip is not None:
            self.clip.close()
            self.clip = None

    def close(self):
        self.stop()
        self.full.close()


def summary_lines(report, task):
    o = report["overall"]
    lines = [f"Official course evaluation: 40 episodes, public seeds 20261103-20261142",
             f"Success {o['successes']}/{o['episodes']} ({100 * o['success_rate']:.1f}%), "
             f"95% CI {100 * o['success_rate_ci95_wilson'][0]:.0f}-{100 * o['success_rate_ci95_wilson'][1]:.0f}%",
             f"Mean progress {o['mean_progress']:.3f}   Task score {report['task_score_out_of_15']:.2f} / 15"]
    t = o.get("mean_successful_completion_time_s")
    lines.append(f"Mean completion time {t:.1f} s over {o['successful_completion_time_count']} successes" if t else
                 "Mean completion time N/A")
    events = ", ".join(f"{k.replace('_', ' ')} {v}" for k, v in sorted(o["event_counts"].items()))
    lines.append(f"Events: {events}")
    return lines


def record_pole(canvas, film, checkpoint, report, episodes, name, manifest):
    import torch
    from course_evaluation.protocol import evaluation_plan
    from pole_task.inference import load_pole_actor
    from pole_task.source_environment import SourcePoleEnvironment
    from pole_task.source_playback import load_course_bundle
    from pole_task.source_runtime import run_source_episode

    actor, _ = load_pole_actor(checkpoint, "cpu")
    refs = ROOT / "video/pole-references"
    robot, motions, cases, _ = load_course_bundle(Path("courses/pole-weaving/pole_task/config.json"), refs,
                                                  device="cpu", include_grading_cases=False)
    case = cases["nominal-01"]
    clip = next(i for i, c in enumerate(motions.cases) if c.identity == case.identity)
    plan = evaluation_plan(task="pole-weaving")
    digest = sha(checkpoint)[:12]
    official = {row["episode"]: row for row in report["episodes"]}
    for index in episodes:
        row = plan[index]
        environment = SourcePoleEnvironment(case, refs / "video-scene.xml", robot, seed=row["seed"])
        canvas.bind(environment.model)
        frames = []

        class Grabber:
            def sync(self):
                q = environment.data.qpos
                frames.append(canvas.scene(environment.data, [q[environment.root_q], q[environment.root_q + 1], 0.5],
                                           4.5, 135, -30))

            def is_running(self):
                return True

        with torch.no_grad():
            episode = run_source_episode(actor, robot, motions, case, clip, refs / "video-scene.xml", start_frame=0,
                                         seed=row["seed"], device="cpu", observation_noise=False, action_noise=0.0,
                                         initial_position_offset_xy_m=tuple(row["position_offset_xy_m"]),
                                         initial_yaw_offset_deg=row["yaw_offset_deg"], environment=environment,
                                         viewer=Grabber())
        result = episode.result
        expected = official.get(index, {})
        match = bool(result["success"]) == bool(expected.get("success"))
        outcome = (f"SUCCESS: {result.get('poles_correctly_passed', '?')}/3 poles, {result['completion_time_s']:.1f} s, "
                   f"endpoint {result['endpoint_distance_m']:.2f} m" if result["success"] else
                   f"FAILURE: {'fall' if result['fall'] else 'pole contact' if result['pole_collision'] else 'incomplete'}")
        if not match:
            outcome += "  [does not match the official JSON]"
        tag = f"pole_episode{index + 1:02d}_seed{row['seed']}"
        film.start(tag)
        for k, frame in enumerate(frames):
            film.add(canvas.label(frame, [
                f"Task: S-shaped pole weaving (route nominal-01)   Policy: {name}",
                f"Checkpoint SHA-256 {digest}...   Official episode {index + 1}/40, seed {row['seed']}",
                f"Playback 1.0x real time   t = {k / FPS:5.2f} s",
            ]))
        if frames:
            film.add(canvas.label(frames[-1], ["Final frame held for 2 s (not playback)"], outcome), FPS * 2)
        film.stop()
        manifest.append(dict(clip=tag, task="pole-weaving", episode=index + 1, seed=row["seed"], checkpoint_sha256=sha(checkpoint),
                             replay=dict(success=bool(result["success"]), completion_time_s=result["completion_time_s"]),
                             official=dict(success=expected.get("success"), completion_time_s=expected.get("completion_time_s")),
                             matches_official=match))
        print(f"{tag}: {outcome}", flush=True)


def record_kick(canvas, film, checkpoint, report, episodes, name, manifest, caption=""):
    import mujoco
    from course_evaluation.protocol import evaluation_plan
    from course_evaluation.runner import KICKING_DURATION_S
    from evaluate_q1 import fixed_cases, place_case
    from q1_soccer.play import StudentPlayback

    with contextlib.redirect_stdout(io.StringIO()):
        player = StudentPlayback(checkpoint, reset_mode="default").player
    canvas.bind(player.model)
    plan, cases = evaluation_plan(task="kicking"), fixed_cases()
    digest = sha(checkpoint)[:12]
    official = {row["episode"]: row for row in report["episodes"]}
    for index in episodes:
        row = plan[index]
        case = dict(cases[index % len(cases)])
        case.update(seed=row["seed"], position_offset_xy_m=row["position_offset_xy_m"], yaw_offset_deg=row["yaw_offset_deg"])
        place_case(player, case)
        q = player.data.qpos
        frames, cause = [], None
        limit = round(KICKING_DURATION_S / player.model.opt.timestep)
        for step in range(limit):
            cause = player.step(auto_reset=False)
            if cause:
                break
            if step % player.decimation == 0:
                robot, ball = q[player.root_addr:player.root_addr + 2], q[player.ball_addr:player.ball_addr + 2]
                mid = (robot + ball) / 2
                frames.append(canvas.scene(player.data, [mid[0], mid[1], 0.3],
                                           max(3.0, 1.3 * float(np.linalg.norm(robot - ball)) + 2.0), 90, -30))
        expected = official.get(index, {})
        wanted = expected.get("terminal_cause") or ("timeout" if expected.get("timeout") else None)
        wanted = "timeout" if wanted == "evaluation_horizon" else wanted
        replay = cause or "timeout"
        match = wanted in (None, replay)
        words = {"goal": "GOAL", "fall": "FALL", "out": "BALL OUT OF BOUNDS", "timeout": "TIMEOUT (60 s)"}
        outcome = f"{words.get(replay, replay)}   official record: {'verified success' if expected.get('success') else (expected.get('failure_reason') or wanted or '').replace('evaluation_horizon', 'timeout')}"
        if not match:
            outcome += "  [does not match the official JSON]"
        tag = f"kick_episode{index + 1:02d}_seed{row['seed']}_{replay}"
        film.start(tag)
        start = case
        for k, frame in enumerate(frames):
            film.add(canvas.label(frame, [
                f"Task: soccer kicking   Policy: {name}",
                f"Checkpoint SHA-256 {digest}...   Official episode {index + 1}/40, seed {row['seed']}",
                f"Start: {start['distance']} m from ball, heading {start['heading_degrees']:+.0f} deg   "
                f"Playback 1.0x real time   t = {k / FPS:5.2f} s",
            ] + ([caption] if caption else [])))
        if frames:
            film.add(canvas.label(frames[-1], ["Final frame held for 2 s (not playback)"], outcome), FPS * 2)
        film.stop()
        manifest.append(dict(clip=tag, task="kicking", episode=index + 1, seed=row["seed"], checkpoint_sha256=sha(checkpoint),
                             replay=replay, official=wanted, official_success=expected.get("success"), matches_official=match))
        print(f"{tag}: {outcome}", flush=True)


def clip_note(report, episodes):
    """Say how the chosen clips split, next to the official 40-episode split."""
    rows = {row["episode"]: row for row in report["episodes"]}
    goals = sum(1 for e in episodes if rows.get(e, {}).get("success"))
    o = report["overall"]
    return (f"The next {len(episodes)} clips: {goals} goals and {len(episodes) - goals} failures "
            f"(official: {o['successes']} goals in {o['episodes']} episodes).")


def pick_kick(report):
    rows = report["episodes"]
    def first(test):
        return next((r["episode"] for r in rows if test(r)), None)
    chosen = [first(lambda r: r.get("success")), first(lambda r: r.get("fall")),
              first(lambda r: r.get("timeout") or r.get("terminal_cause") == "timeout")]
    return [i for i in dict.fromkeys(chosen) if i is not None]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pole-checkpoint", type=Path, default=POLE_CKPT)
    parser.add_argument("--pole-json", type=Path, default=POLE_JSON)
    parser.add_argument("--pole-name", default=POLE_NAME)
    parser.add_argument("--kick-checkpoint", type=Path, default=KICK_CKPT)
    parser.add_argument("--kick-json", type=Path, default=KICK_JSON)
    parser.add_argument("--kick-name", default=KICK_NAME)
    parser.add_argument("--pole-episodes", type=int, nargs="*", help="official episode numbers, 1-40")
    parser.add_argument("--kick-episodes", type=int, nargs="*", help="official episode numbers, 1-40")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720, help="keep width and height multiples of 8")
    parser.add_argument("--out", type=Path, default=ROOT / "video")
    parser.add_argument("--blank", action="store_true", help="skip rendering (pipeline test without OpenGL)")
    parser.add_argument("--team", default="", help='team line for the title card, e.g. "Team: A, B, C"')
    parser.add_argument("--kick-caption", default="", help="note shown on every kicking frame and the kicking card")
    parser.add_argument("--only", choices=("pole", "kick"), help="record one task only (its own video file)")
    args = parser.parse_args(argv)

    pole_report = json.loads(args.pole_json.read_text())
    kick_report = json.loads(args.kick_json.read_text())
    for report, checkpoint in ((pole_report, args.pole_checkpoint), (kick_report, args.kick_checkpoint)):
        recorded = report["checkpoint"].get("checkpoint_sha256")
        if recorded and recorded != sha(checkpoint):
            sys.exit(f"{checkpoint} does not match the checkpoint in its course-evaluation JSON")
    pole_eps = [e - 1 for e in args.pole_episodes] if args.pole_episodes else [0, 1]
    kick_eps = [e - 1 for e in args.kick_episodes] if args.kick_episodes else pick_kick(kick_report)

    canvas = Canvas(args.width, args.height, args.blank)
    film = Film(args.out, f"emen7029_{args.only}_only.mp4" if args.only else "emen7029_results.mp4")
    manifest = []
    if args.only:
        report, name, checkpoint = (pole_report, args.pole_name, args.pole_checkpoint) if args.only == "pole" else \
            (kick_report, args.kick_name, args.kick_checkpoint)
        title = "Pole weaving" if args.only == "pole" else "Soccer kicking"
        film.add(canvas.card(f"{title}: aggregate result", summary_lines(report, args.only) + [
            f"Policy: {name}", f"Checkpoint SHA-256 {sha(checkpoint)[:16]}..."]), FPS * 7)
        (record_pole if args.only == "pole" else record_kick)(
            canvas, film, checkpoint, report, pole_eps if args.only == "pole" else kick_eps, name, manifest,
            *([] if args.only == "pole" else [args.kick_caption]))
        film.close()
        return finish(args, film, canvas, manifest, f"manifest_{args.only}.json")
    film.add(canvas.card("Q1 humanoid: S-shaped pole weaving and soccer kicking", [
        "EMEN7029 group project results video. All clips are rendered from the submitted checkpoints",
        "in the course simulator, replaying episodes of the official 40-episode evaluation.",
        "Clips play at 1.0x real time (50 frames per second). Labels give task, policy, checkpoint,",
        "official episode number and seed.",
    ] + ([""] + [args.team] if args.team else [])), FPS * 6)
    film.add(canvas.card("Pole weaving: aggregate result", summary_lines(pole_report, "pole") + [
        f"Policy: {args.pole_name}", f"Checkpoint SHA-256 {sha(args.pole_checkpoint)[:16]}..."]), FPS * 7)
    record_pole(canvas, film, args.pole_checkpoint, pole_report, pole_eps, args.pole_name, manifest)
    film.add(canvas.card("Soccer kicking: aggregate result", summary_lines(kick_report, "kick") + [
        f"Policy: {args.kick_name}", f"Checkpoint SHA-256 {sha(args.kick_checkpoint)[:16]}...",
        clip_note(kick_report, kick_eps)] + ([args.kick_caption] if args.kick_caption else [])), FPS * 8)
    record_kick(canvas, film, args.kick_checkpoint, kick_report, kick_eps, args.kick_name, manifest, args.kick_caption)
    film.add(canvas.card("Summary", summary_lines(pole_report, "pole")[1:3] + [""] + summary_lines(kick_report, "kick")[1:3]),
             FPS * 6)
    film.close()
    return finish(args, film, canvas, manifest, "manifest.json")


def finish(args, film, canvas, manifest, manifest_name):
    (args.out / manifest_name).write_text(json.dumps(dict(seconds=round(film.seconds, 1), clips=manifest), indent=2) + "\n")
    bad = [m["clip"] for m in manifest if not m["matches_official"]]
    print(f"\nVideo {film.seconds / 60:.1f} min -> {args.out / film.name}")
    print("All replays match the official results." if not bad else f"MISMATCH with official JSON: {bad}")
    if canvas.black_frames:
        print(f"WARNING: {canvas.black_frames} black frames. Re-run with MUJOCO_GL=egl, or record kicking alone: --only kick")
    return 0 if not bad and not canvas.black_frames else 1


if __name__ == "__main__":
    raise SystemExit(main())
