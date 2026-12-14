import csv
import time
from typing import Dict, List, Optional, Sequence
import numpy as np

from models import CylinderBoxObstacleModel, KneeJointModel, TendonSceneModel
from models.knee import beta_acute  # for csv plot
from solvers import (
    create_tendon_solver,
    divide_segment_with_waypoints,
    split_with_remainder_at_end,
)
from viz import TendonAnimator


def interpolate_knee_trajectory(
    keyframes: Sequence[tuple[float, float, float]], sample_dt: float
) -> tuple[List[float], List[Dict[str, float]]]:
    """Sample (time [s], alpha [rad], phi [rad]) keyframes linearly."""
    frames = np.asarray(keyframes, dtype=float)
    if frames.ndim != 2 or frames.shape[1] != 3 or len(frames) < 2:
        raise ValueError("keyframes must contain at least two (time, alpha, phi) rows")
    if not np.all(np.isfinite(frames)):
        raise ValueError("keyframes must contain only finite values")
    if not np.isfinite(sample_dt) or sample_dt <= 0:
        raise ValueError("sample_dt must be finite and positive")
    if np.any(np.diff(frames[:, 0]) <= 0):
        raise ValueError("keyframe times must be strictly increasing")

    times = [float(frames[0, 0])]
    for start, end in zip(frames[:-1, 0], frames[1:, 0]):
        steps = int(np.ceil((end - start) / sample_dt))
        times.extend(np.linspace(start, end, steps + 1)[1:].tolist())

    alphas = np.interp(times, frames[:, 0], frames[:, 1])
    phis = np.interp(times, frames[:, 0], frames[:, 2])
    states = [
        {"alpha": float(alpha), "phi": float(phi)}
        for alpha, phi in zip(alphas, phis)
    ]
    return times, states


def run_tendon_simulation(
    model: TendonSceneModel,
    state_sequence: List[Dict],
    backend: str = "numba",
    segments: int = 40,
    box_corner_radius: float = 0.002,
    smooth_union_k: float = 0.006,
    camera_pos=(0.25, 0.25, 0.20),
    waypoint_size: float = 0.004,
    sleep_dt: float = 0.015,
    show_initial_curve: bool = False, 
    csv_path: Optional[str] = None,  
    sample_times: Optional[Sequence[float]] = None,
):
    """Run an animation, optionally scheduling states at sample_times in seconds."""
    if sample_times is not None:
        times = np.asarray(sample_times, dtype=float)
        if (
            times.ndim != 1
            or len(times) != len(state_sequence)
            or len(times) == 0
            or not np.all(np.isfinite(times))
            or np.any(np.diff(times) <= 0)
        ):
            raise ValueError("sample_times must be finite, strictly increasing and match state_sequence")
    if len(state_sequence) == 0:
        state_sequence = [{}]

    # 1. Initialize first state and discretize initial tendon path
    model.set_state(**state_sequence[0])
    waypoints_init = np.array([c.worldpos() for c in model.get_tendon_waypoints()])
    tendon_pts_init = divide_segment_with_waypoints(
        waypoints_init, split_with_remainder_at_end(segments, len(waypoints_init) - 1)
    )

    x_current = tendon_pts_init[1:-1].reshape(-1).copy()
    m = len(x_current) // 3

    # 2. Build solver ('numpy' or 'numba') and warm up JIT if needed
    solver = create_tendon_solver(
        backend=backend,
        sdf_obj=model.get_sdf(),
        m=m,
        k_line=1.0,
        k_contact=1.0,
        l_tol=1e-8,
        max_iter=200,
        box_corner_radius=box_corner_radius,
        smooth_union_k=smooth_union_k,
    )
    _ = solver.solve(x0=x_current, p_start=waypoints_init[0], p_end=waypoints_init[-1])

    # 3. Initialize Viser animator
    animator = TendonAnimator(
        visual_objects=model.get_visual_objects(),
        camera_pos=camera_pos,
        camera_look_at=(0.0, 0.0, 0.0),
    )

    # 4. Run trajectory sweep with warm-starting
    solve_times_us = []
    iters_list = []
    curved_lengths = []
    straight_lengths = []

    if csv_path is not None:
        csv_rows = []
        header = ["i", "alpha", "beta", "theta", "phi", "straight", "curved"]
        if sample_times is not None:
            header.insert(1, "time")
        print(",".join(header))
    else:
        print(f"[{backend.upper()}] Starting simulation ({len(state_sequence)} steps)...")


    playback_start = None
    missed_deadlines = 0
    for step_idx, state_kwargs in enumerate(state_sequence):
        model.set_state(**state_kwargs)
        solver.update_poses()

        waypoints = np.array([c.worldpos() for c in model.get_tendon_waypoints()])
        p_start, p_end = waypoints[0], waypoints[-1]

        # waypoints initialization from current attachment / via points
        tendon_pts_step_init = divide_segment_with_waypoints(
            waypoints, split_with_remainder_at_end(segments, len(waypoints) - 1)
        )
        x0_step = tendon_pts_step_init[1:-1].reshape(-1)

        t0 = time.perf_counter()
        res = solver.solve(x0=x0_step, p_start=p_start, p_end=p_end)
        dt_us = (time.perf_counter() - t0) * 1e6

        iters_list.append(res["iter"])
        curved_lengths.append(res["curved"])
        straight_lengths.append(res["straight"])
        solve_times_us.append(dt_us)

        alpha = state_kwargs.get("alpha", np.pi / 4.0)
        phi = state_kwargs.get("phi", 0.0)
        beta = float(beta_acute(alpha))
        theta = float(-alpha + beta)

        # CSV output
        if csv_path is not None:  
            row = [step_idx, alpha, beta, theta, phi, res["straight"], res["curved"]]
            if sample_times is not None:
                row.insert(1, sample_times[step_idx])
            csv_rows.append(row)
            print(",".join(map(str, row)))

        if sample_times is not None:
            if playback_start is None:
                playback_start = time.perf_counter()
            else:
                deadline = playback_start + sample_times[step_idx] - sample_times[0]
                remaining = deadline - time.perf_counter()
                if remaining > 0:
                    time.sleep(remaining)
                else:
                    missed_deadlines += 1

        animator.update(
            tendon_points=res["points"],
            waypoints=waypoints,
            init_points=tendon_pts_step_init if show_initial_curve else None,
            waypoint_size=waypoint_size,
        )

        if sample_times is None and len(state_sequence) > 1 and sleep_dt > 0.0:
            time.sleep(sleep_dt)

    if missed_deadlines:
        print(f"Warning: {missed_deadlines} trajectory frames missed their playback deadlines.")

    if csv_path is not None:
        with open(csv_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(header)
            writer.writerows(csv_rows)

    solve_times_arr = np.array(solve_times_us)
    iters_arr = np.array(iters_list)
    straight_arr = np.array(straight_lengths)
    curved_arr = np.array(curved_lengths)

    print(
        f"[{backend.upper()}] Complete | "
        f"Mean solve: {solve_times_arr.mean():.1f} us | "
        f"Mean iters: {iters_arr.mean():.1f} | "
        f"Straight Length range: [{straight_arr.min():.5f}, {straight_arr.max():.5f}] m"
        f"Curved Length range: [{curved_arr.min():.5f}, {curved_arr.max():.5f}] m"
    )

    animator.wait_until_close()
    return curved_arr


if __name__ == "__main__":
    # --- Example A: Knee Joint Model trajectory (time in seconds, angles in radians) ---
    knee_model = KneeJointModel(urdf_dir="./urdf")
    keyframes = [
        (0.0, np.pi / 4.0, 0.0),
        (10.0, np.pi / 4.0, 0.0),
        (20.0, np.pi / 32.0, 0.0),
        (25.0, np.pi / 10.0, 0.0),
        (35.0, np.pi / 10.0, -np.pi / 4.0),
        (45.0, np.pi / 10.0, np.pi / 4.0),
        (55.0, np.pi / 10.0, 0.0),
        (60.0, np.pi / 4.0, 0.0),
        (70.0, np.pi / 4.0, 0.0),
    ]
    knee_times, knee_states = interpolate_knee_trajectory(keyframes, sample_dt=0.05)

    run_tendon_simulation(
        model=knee_model,
        state_sequence=knee_states,
        backend="numba",  # Switch between "numba" and "numpy"
        box_corner_radius=0.002,
        smooth_union_k=0.006,
        camera_pos=(0.25, 0.25, 0.20),
        waypoint_size=0.004, 
        sample_times=knee_times,
        csv_path="tendon_length.csv",  # None if unnecessary
    )

    # --- Example B: Cylinder + Box UnionSDF Model (Animated rotation) ---
    # prim_model = CylinderBoxObstacleModel()
    # prim_states = [
    #     {"cyl_angle_x": np.deg2rad(15 + 30 * np.sin(t)), "box_angle_z": np.deg2rad(25 - 20 * np.cos(t))}
    #     for t in np.linspace(0, 2 * np.pi, 100)
    # ]
    # run_tendon_simulation(
    #     model=prim_model,
    #     state_sequence=prim_states,
    #     backend="numba",
    #     box_corner_radius=0.002,
    #     smooth_union_k=0.006,
    #     camera_pos=(2.0, 2.0, 1.5),
    #     waypoint_size=0.04,
    #     show_initial_curve=True,
    # )