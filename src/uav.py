"""Replay-based 2D UAV command simulation. No radio and no simulator process.

Kinematic numbers below are design choices. They were not fit to session E.
"""

from __future__ import annotations

import numpy as np

# Fixed before any decoded trajectory is scored.
FORWARD_SPEED_M_S = 2.0
YAW_RATE_RAD_S = np.deg2rad(25.0)
WAYPOINT_RADIUS_M = 8.0
CUE_TO_DECISION_S = 3.5
INTER_COMMAND_PAUSE_S = 1.0
WINDOW_LENGTH_S = 3.0

# 4-class motor-imagery labels from the MAT file.
COMMAND_4CLASS = {
    1: "yaw_left",
    2: "yaw_right",
    3: "forward",
    4: "hover",
}
# 2-class steering. Forward speed is constant while a yaw command is accepted.
COMMAND_2CLASS = {1: "yaw_left", 2: "yaw_right"}

THRESHOLD_RULE = (
    "For each subject and task, out-of-fold confidence scores are collected "
    "with the frozen model on session T only (stratified 5-fold). "
    "Candidate thresholds are the 50, 60, 70, 80 and 90th percentiles of those "
    "scores. Among thresholds that still accept at least half of the T trials, "
    "pick the one with the highest accuracy on the accepted trials. "
    "A tie keeps the higher threshold. If none accept half the trials, use the "
    "50th percentile. That threshold is applied once to session E. "
    "4-class confidence is the maximum LDA class probability. "
    "Left-versus-right confidence is the absolute linear-SVM decision value, "
    "because that classifier has no probability. "
    "The vote length of 3 is specified, not searched."
)


def cycle_seconds(processing_s: float) -> float:
    """One decision cycle: cue-to-decision latency, processing, then the pause."""
    return CUE_TO_DECISION_S + float(processing_s) + INTER_COMMAND_PAUSE_S


def map_command(label: int, task: str) -> str:
    table = COMMAND_4CLASS if task == "4class" else COMMAND_2CLASS
    return table[int(label)]


def step_state(state: np.ndarray, command: str, dt: float, task: str) -> np.ndarray:
    """Advance a 2D kinematic state ``[x_m, y_m, heading_rad]``.

    4-class yaw is a turn in place. 2-class yaw keeps the constant forward speed.
    Hover holds position and heading.
    """
    x, y, heading = (float(state[0]), float(state[1]), float(state[2]))
    if command == "hover":
        return np.array([x, y, heading], dtype=float)
    if command == "forward":
        return np.array(
            [x + FORWARD_SPEED_M_S * dt * np.cos(heading),
             y + FORWARD_SPEED_M_S * dt * np.sin(heading),
             heading],
            dtype=float,
        )
    turn = YAW_RATE_RAD_S * dt
    new_heading = heading + turn if command == "yaw_left" else heading - turn
    if task == "left_right":
        return np.array(
            [x + FORWARD_SPEED_M_S * dt * np.cos(heading),
             y + FORWARD_SPEED_M_S * dt * np.sin(heading),
             new_heading],
            dtype=float,
        )
    return np.array([x, y, new_heading], dtype=float)


def simulate(commands: list[str], dt: float, task: str) -> np.ndarray:
    """Return positions and heading after each command, including the origin."""
    state = np.zeros(3, dtype=float)
    path = [state.copy()]
    for command in commands:
        state = step_state(state, command, dt, task)
        path.append(state.copy())
    return np.vstack(path)


def route_from_reference(path: np.ndarray) -> list[np.ndarray]:
    """Three gates on the true-label route, then the planned end as base.

    The gates are the points at 25, 50 and 75 percent of the reference arc
    length. The reference therefore reaches them. They are not moved after
    the decoded path is seen.
    """
    points = path[:, :2]
    segment = np.linalg.norm(np.diff(points, axis=0), axis=1)
    distance = np.concatenate([[0.0], np.cumsum(segment)])
    total = float(distance[-1])
    gates = []
    for fraction in (0.25, 0.50, 0.75):
        index = int(np.searchsorted(distance, fraction * total))
        index = min(index, len(points) - 1)
        gates.append(points[index].copy())
    gates.append(points[-1].copy())
    return gates


def fly_metrics(decoded: np.ndarray, reference: np.ndarray, commands: list[str], true_commands: list[str], dt: float) -> dict:
    """Score one decoded flight against the true-label flight."""
    gates = route_from_reference(reference)
    stage = 0
    complete_time = None
    for index, point in enumerate(decoded[:, :2]):
        if stage < len(gates) and np.linalg.norm(point - gates[stage]) <= WAYPOINT_RADIUS_M:
            stage += 1
            if stage == len(gates):
                complete_time = index * dt
                break
    n = min(len(decoded), len(reference))
    path_error = float(np.linalg.norm(decoded[:n, :2] - reference[:n, :2], axis=1).mean())
    wrong_turns = 0
    for issued, truth in zip(commands, true_commands):
        if issued in ("yaw_left", "yaw_right") and issued != truth:
            wrong_turns += 1
    success = float(np.mean([a == b for a, b in zip(commands, true_commands)]))
    return {
        "command_success_rate": success,
        "mission_completed": int(complete_time is not None),
        "mission_time_s": float(complete_time if complete_time is not None else len(commands) * dt),
        "path_error_m": path_error,
        "wrong_turns": int(wrong_turns),
        "gates_reached": int(stage),
    }


def apply_policy(y_pred: np.ndarray, confidence: np.ndarray, task: str, policy: str, threshold: float) -> tuple[list[str], np.ndarray, list[str]]:
    """Return issued commands, a rejection mask, and a reason per trial.

    Reasons are ``none``, ``threshold``, ``waiting`` or ``tie``.
    Waiting and ties are not rejections. ``majority3`` does not use the
    threshold. The first two trials hover while the vote buffer fills.
    A three-way tie hovers. The vote waits for two extra decision cycles,
    so its latency is three cycles rather than one.
    """
    rejected = np.zeros(len(y_pred), dtype=bool)
    issued_labels: list[int | None] = []
    reasons: list[str] = []
    if policy == "direct":
        issued_labels = [int(label) for label in y_pred]
        reasons = ["none"] * len(y_pred)
    elif policy == "reject":
        for label, score in zip(y_pred, confidence):
            if float(score) >= float(threshold):
                issued_labels.append(int(label))
                reasons.append("none")
            else:
                issued_labels.append(None)
                reasons.append("threshold")
                rejected[len(issued_labels) - 1] = True
    elif policy == "majority3":
        for index, _label in enumerate(y_pred):
            if index < 2:
                issued_labels.append(None)
                reasons.append("waiting")
                continue
            window = [int(item) for item in y_pred[index - 2:index + 1]]
            values, counts = np.unique(window, return_counts=True)
            if int(counts.max()) < 2:
                issued_labels.append(None)
                reasons.append("tie")
            else:
                issued_labels.append(int(values[int(np.argmax(counts))]))
                reasons.append("none")
    else:
        raise ValueError(policy)
    commands = []
    for label in issued_labels:
        if label is None:
            commands.append("hover")
        else:
            commands.append(map_command(label, task))
    return commands, rejected, reasons


def choose_threshold(y_true: np.ndarray, y_pred: np.ndarray, confidence: np.ndarray) -> float:
    """Apply ``THRESHOLD_RULE`` to session-T out-of-fold scores."""
    candidates = np.unique(np.quantile(confidence, [0.50, 0.60, 0.70, 0.80, 0.90]))
    best = None
    for threshold in candidates:
        accepted = confidence >= threshold
        rate = float(accepted.mean())
        if rate < 0.50:
            continue
        precision = float(np.mean(y_pred[accepted] == y_true[accepted]))
        rank = (precision, float(threshold))
        if best is None or rank > best[0]:
            best = (rank, float(threshold))
    if best is None:
        return float(np.quantile(confidence, 0.50))
    return best[1]
