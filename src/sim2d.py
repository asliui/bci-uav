"""Closed-loop 2D UAV. Constants below were fixed before any decoded flight.

A command either yaws by 15 degrees and then advances 3 m, or keeps the
heading and advances 3 m. Forward speed is constant: there is no hover.
The heading tolerance equals one yaw step, so a smaller error is not turned.
"""

from __future__ import annotations

import numpy as np

YAW_STEP_DEG = 15.0
YAW_STEP_RAD = np.deg2rad(YAW_STEP_DEG)
STEP_M = 3.0
RADIUS_M = 10.0
DT_S = 4.5
TIMEOUT_S = 30.0 * 60.0
MAX_COMMANDS = 400  # 30 min / 4.5 s
TOLERANCE_RAD = YAW_STEP_RAD

# A square north of the start asks only for left turns, so right-hand trials
# would never be drawn. This route is the fixed layout whose perfect-decoder
# path requests both directions (18 left, 16 right). It was not fit to session E.
START = np.array([0.0, 0.0])
HEADING_0 = 0.0
WAYPOINTS = np.array([[40.0, 24.0], [8.0, 24.0], [8.0, -24.0]])
BASE = np.array([0.0, 0.0])


def wrap(angle: float) -> float:
    """Shortest signed angle, in radians, wrapped to (-pi, pi]."""
    return float((angle + np.pi) % (2.0 * np.pi) - np.pi)


def goals() -> list[np.ndarray]:
    """Three waypoints, then the start point as base."""
    return [point.copy() for point in WAYPOINTS] + [BASE.copy()]


def optimal_length_m() -> float:
    """Straight-line length through the waypoints and back to base."""
    points = np.vstack([START, WAYPOINTS, BASE[None, :]])
    return float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())


def intended_command(position: np.ndarray, heading: float, goal: np.ndarray) -> str:
    """Turn toward ``goal`` when the heading error exceeds one yaw step."""
    desired = float(np.atan2(goal[1] - position[1], goal[0] - position[0]))
    error = wrap(desired - heading)
    if error > TOLERANCE_RAD:
        return "yaw_left"
    if error < -TOLERANCE_RAD:
        return "yaw_right"
    return "keep"


def step(position: np.ndarray, heading: float, command: str) -> tuple[np.ndarray, float]:
    """Yaw first when asked, then advance ``STEP_M`` along the new heading."""
    if command == "yaw_left":
        heading = wrap(heading + YAW_STEP_RAD)
    elif command == "yaw_right":
        heading = wrap(heading - YAW_STEP_RAD)
    elif command != "keep":
        raise ValueError(command)
    delta = STEP_M * np.array([np.cos(heading), np.sin(heading)])
    return position + delta, heading


def fly(decode) -> dict:
    """Run one mission.

    ``decode(intended)`` returns ``yaw_left``, ``yaw_right``, or ``keep``.
    A wrong turn is a yaw command opposite the navigation rule.
    ``keep`` while a turn was requested is a rejected turn, not a wrong turn.
    """
    position = START.astype(float).copy()
    heading = float(HEADING_0)
    plan = goals()
    stage = 0
    path = [position.copy()]
    intended_log: list[str] = []
    executed_log: list[str] = []
    wrong_turns = 0
    rejected_turns = 0
    reached_at = None
    for count in range(1, MAX_COMMANDS + 1):
        intended = intended_command(position, heading, plan[stage])
        executed = decode(intended)
        if intended in ("yaw_left", "yaw_right") and executed != intended:
            if executed == "keep":
                rejected_turns += 1
            elif executed in ("yaw_left", "yaw_right"):
                wrong_turns += 1
        position, heading = step(position, heading, executed)
        path.append(position.copy())
        intended_log.append(intended)
        executed_log.append(executed)
        while stage < len(plan) and np.linalg.norm(position - plan[stage]) <= RADIUS_M:
            stage += 1
            if stage == len(plan):
                reached_at = count
                break
        if reached_at is not None:
            break
    commands = reached_at if reached_at is not None else MAX_COMMANDS
    length = STEP_M * commands
    optimal = optimal_length_m()
    return {
        "completed": int(reached_at is not None),
        "mission_time_s": commands * DT_S,
        "n_commands": commands,
        "wrong_turns": wrong_turns,
        "rejected_turns": rejected_turns,
        "path_length_m": length,
        "optimal_length_m": optimal,
        "path_over_optimal": length / optimal,
        "path": np.vstack(path),
        "intended": intended_log,
        "executed": executed_log,
        "heading_end": heading,
    }


def show_mission(flight: dict, title: str, close_when_done: bool = False) -> None:
    """Open a Pygame window for one already flown mission."""
    import pygame

    pygame.init()
    screen = pygame.display.set_mode((860, 640))
    pygame.display.set_caption(title)
    font = pygame.font.SysFont("arial", 20)
    clock = pygame.time.Clock()
    path = flight["path"]
    plan = goals()
    index = 0
    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                running = False
        screen.fill((245, 245, 242))
        _draw_world(screen, path[: index + 1], plan)
        intended = flight["intended"][index - 1] if index else "start"
        executed = flight["executed"][index - 1] if index else "start"
        lines = [
            title,
            f"intended: {intended}",
            f"executed: {executed}",
            f"command {index} / {flight['n_commands']}",
        ]
        for row, text in enumerate(lines):
            screen.blit(font.render(text, True, (20, 20, 20)), (16, 12 + 26 * row))
        pygame.display.flip()
        clock.tick(45)
        if index < len(path) - 1:
            index += 1
        elif close_when_done:
            pygame.time.wait(600)
            running = False
    pygame.quit()


def _world_to_screen(point: np.ndarray) -> tuple[int, int]:
    """Map meters to pixels. World y is up; the window y axis is down."""
    scale = 6.4
    return int(90 + (point[0] + 8) * scale), int(60 + (42 - point[1]) * scale)


def _draw_world(screen, path: np.ndarray, plan: list[np.ndarray]) -> None:
    import pygame

    for point, name, color in (
        (plan[0], "1", (40, 90, 160)),
        (plan[1], "2", (40, 90, 160)),
        (plan[2], "3", (40, 90, 160)),
        (plan[3], "base", (20, 20, 20)),
    ):
        center = _world_to_screen(point)
        pygame.draw.circle(screen, color, center, int(RADIUS_M * 6.4), 1)
        pygame.draw.circle(screen, color, center, 4)
    if len(path) >= 2:
        pygame.draw.lines(screen, (30, 90, 160), False, [_world_to_screen(p) for p in path], 2)
    nose = path[-1]
    heading = 0.0 if len(path) < 2 else float(np.atan2(path[-1, 1] - path[-2, 1], path[-1, 0] - path[-2, 0]))
    tip = nose + 1.6 * np.array([np.cos(heading), np.sin(heading)])
    left = nose + 0.8 * np.array([np.cos(heading + 2.4), np.sin(heading + 2.4)])
    right = nose + 0.8 * np.array([np.cos(heading - 2.4), np.sin(heading - 2.4)])
    pygame.draw.polygon(screen, (180, 60, 40), [_world_to_screen(tip), _world_to_screen(left), _world_to_screen(right)])
