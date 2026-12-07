"""Closed-loop 2D replay. Does not fit or retune a classifier.

Session E is used only as a pool of stored left-versus-right predictions.
The frozen model is FBCSP + linear SVM (the session-T choice for this task).
CSP+LDA was the frozen 4-class model and is not refit here.

    python notebooks/09_closed_loop.py
    python notebooks/09_closed_loop.py --show
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import FIGURES_DIR, RANDOM_SEED, RESULTS_DIR, ensure_dirs
from src.protocol import FBCSP_BAND_LABEL
from src.sim2d import BASE, RADIUS_M, WAYPOINTS, fly, goals, optimal_length_m, show_mission

N_REPS = 100
LABEL_OF = {"yaw_left": 1, "yaw_right": 2}
COMMAND_OF = {1: "yaw_left", 2: "yaw_right"}


def rank_subjects() -> dict[str, int]:
    """Best, median and worst by frozen left-versus-right session-T accuracy."""
    table = pd.read_csv(RESULTS_DIR / "ablation_T_cv.csv")
    part = table[
        (table["task"] == "left_right")
        & (table["pipeline"] == "fbcsp_svm")
        & (table["bands"] == FBCSP_BAND_LABEL)
        & np.isclose(table["tmin"], 2.5)
        & np.isclose(table["tmax"], 5.5)
        & (table["n_components"] == 6)
        & (table["csp_reg"] == "empirical")
    ].sort_values(["mean_accuracy", "subject"], ascending=[False, True])
    if len(part) != 9:
        raise RuntimeError(f"expected 9 T-accuracy rows, found {len(part)}")
    ordered = [int(subject) for subject in part["subject"]]
    choice = {"best": ordered[0], "median": ordered[4], "worst": ordered[-1]}
    print("Subjects ranked by session-T CV accuracy of the frozen left-versus-right model:")
    for _, row in part.iterrows():
        print(f"  subject {int(row['subject'])}: T accuracy={row['mean_accuracy']:.4f}")
    print(f"  selected {choice}")
    return choice


def trial_pools(subject: int) -> dict[int, np.ndarray]:
    """Stored session-E predictions for one subject, split by the true class."""
    frame = pd.read_csv(RESULTS_DIR / "e_predictions.csv")
    part = frame[(frame["task"] == "left_right") & (frame["subject"] == subject)]
    pools = {}
    for label in (1, 2):
        rows = part[part["y_true"] == label]
        if len(rows) != 72:
            raise RuntimeError(f"subject {subject} class {label}: {len(rows)} stored trials")
        pools[label] = rows[["y_pred", "confidence", "threshold"]].to_numpy(dtype=float)
    return pools


def decode_perfect(intended: str, _rng=None, _pool=None, _threshold=False) -> str:
    return intended


def decode_random(intended: str, rng, _pool=None, _threshold=False) -> str:
    """Each requested turn is correct with probability 1/2."""
    if intended == "keep":
        return "keep"
    if rng.rand() < 0.5:
        return intended
    return "yaw_right" if intended == "yaw_left" else "yaw_left"


def decode_stored(intended: str, rng, pool, use_threshold: bool) -> str:
    """Draw one stored E trial of the intended class and use its prediction."""
    if intended == "keep":
        return "keep"
    rows = pool[LABEL_OF[intended]]
    picked = rows[int(rng.randint(0, len(rows)))]
    predicted, confidence, threshold = picked
    if use_threshold and confidence < threshold:
        return "keep"
    return COMMAND_OF[int(predicted)]


def run_decoder(name: str, subject, decode, use_threshold: bool) -> list[dict]:
    rows = []
    example = None
    for rep in range(N_REPS):
        rng = np.random.RandomState(RANDOM_SEED + 1000 * (0 if subject == "" else int(subject)) + rep)
        flight = fly(lambda intended, rng=rng: decode(intended, rng))
        if rep == 0:
            example = flight
        rows.append(
            {
                "decoder": name,
                "subject": subject,
                "use_threshold": int(use_threshold),
                "repetition": rep,
                "completed": flight["completed"],
                "mission_time_s": flight["mission_time_s"],
                "n_commands": flight["n_commands"],
                "wrong_turns": flight["wrong_turns"],
                "rejected_turns": flight["rejected_turns"],
                "path_length_m": flight["path_length_m"],
                "optimal_length_m": flight["optimal_length_m"],
                "path_over_optimal": flight["path_over_optimal"],
            }
        )
    return rows, example


def summarize(runs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    keys = ["decoder", "subject", "use_threshold"]
    for labels, part in runs.groupby(keys, dropna=False):
        done = part[part["completed"] == 1]
        decoder, subject, flag = labels
        rows.append(
            {
                "decoder": decoder,
                "subject": subject,
                "use_threshold": int(flag),
                "n_reps": len(part),
                "completion_rate": float(part["completed"].mean()),
                "mission_time_s_mean": float(part["mission_time_s"].mean()),
                "mission_time_s_std": float(part["mission_time_s"].std(ddof=1)),
                "completed_time_s_mean": float(done["mission_time_s"].mean()) if len(done) else np.nan,
                "n_commands_mean": float(part["n_commands"].mean()),
                "wrong_turns_mean": float(part["wrong_turns"].mean()),
                "rejected_turns_mean": float(part["rejected_turns"].mean()),
                "path_length_m_mean": float(part["path_length_m"].mean()),
                "optimal_length_m": float(part["optimal_length_m"].iloc[0]),
                "path_over_optimal_mean": float(part["path_over_optimal"].mean()),
            }
        )
    return pd.DataFrame(rows)


def save_figure(examples: list[tuple[str, dict]]) -> None:
    fig, axes = plt.subplots(1, len(examples), figsize=(3.3 * len(examples), 3.8))
    if len(examples) == 1:
        axes = [axes]
    gates = np.vstack([WAYPOINTS, BASE])
    for ax, (name, flight) in zip(axes, examples):
        path = flight["path"]
        ax.plot(path[:, 0], path[:, 1], color="#1f4e79", linewidth=1.1)
        ax.scatter(gates[:, 0], gates[:, 1], c=["#1f4e79", "#1f4e79", "#1f4e79", "black"], s=28, zorder=3)
        ax.scatter([0], [0], c="black", s=18)
        for point, label in zip(gates, ("1", "2", "3", "base")):
            circle = plt.Circle(point, RADIUS_M, fill=False, linewidth=0.6, color="0.4")
            ax.add_patch(circle)
            ax.text(point[0] + 1.5, point[1] + 1.5, label, fontsize=8)
        ax.set_aspect("equal", adjustable="datalim")
        done = "done" if flight["completed"] else "timeout"
        ax.set_title(f"{name}\n{done}, {flight['n_commands']} commands", fontsize=9)
        ax.set_xlabel("x (m)")
    axes[0].set_ylabel("y (m)")
    fig.suptitle(
        f"Repetition 0. Straight-line route is {optimal_length_m():.0f} m. Radius {RADIUS_M:.0f} m."
    )
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "closed_loop_trajectories.png", dpi=200)
    plt.close(fig)


def run_demo(pool: dict[int, np.ndarray], subject: int) -> dict:
    """Run one readable replay and print the stored BCI decision for each turn."""
    rng = np.random.RandomState(RANDOM_SEED)
    turn_number = 0
    bci_steps = []

    def decode(intended: str, _rng=None) -> str:
        nonlocal turn_number
        if intended == "keep":
            return "keep"

        turn_number += 1
        intended_label = LABEL_OF[intended]
        rows = pool[intended_label]
        picked = rows[int(rng.randint(0, len(rows)))]
        predicted_label, confidence, threshold = picked
        predicted = COMMAND_OF[int(predicted_label)]
        executed = predicted
        result = "DOĞRU" if executed == intended else "YANLIŞ"

        print(
            f"Dönüş {turn_number:02d} | Gerçek niyet: {intended:10s} | "
            f"Makine tahmini: {predicted:10s} | Güven: {confidence:.3f} "
            f"| Eşik: {threshold:.3f} | {result}",
            flush=True,
        )
        bci_steps.append(
            {
                "command_index": turn_number,
                "intended": intended,
                "predicted": predicted,
                "executed": executed,
                "confidence": float(confidence),
                "threshold": float(threshold),
                "result": result,
            }
        )
        return executed

    print("=" * 72)
    print(f"TEK UCUS DEMOSU — Subject {subject}, oturum-E depolanan tahminleri")
    print("Gerçek niyet = güzergahın o anki yön emri")
    print("Makine tahmini = daha önce kaydedilmiş sol/sağ tahmini")
    print("Güven değeri tahminin ne kadar güçlü olduğunu gösterir; bu demo eşik uygulamaz.")
    print("=" * 72)
    flight = fly(decode)
    detail_iterator = iter(bci_steps)
    aligned_steps = []
    for command_index, intended in enumerate(flight["intended"], start=1):
        if intended != "keep":
            detail = next(detail_iterator)
            detail["command_index"] = command_index
            aligned_steps.append(detail)
    flight["bci_steps"] = aligned_steps
    return flight


def show_interactive_demo(flight: dict, subject: int) -> None:
    """Advance one stored-prediction mission by arrow keys, with no automatic animation."""
    import pygame

    pygame.init()
    screen = pygame.display.set_mode((1180, 700))
    pygame.display.set_caption(f"Adım Adım BCI-IHA Demo - Subject {subject}")
    font = pygame.font.SysFont("arial", 21)
    small = pygame.font.SysFont("arial", 17)
    clock = pygame.time.Clock()

    def world(point):
        x, y = float(point[0]), float(point[1])
        if len(path) == 0:
            reference = np.array([0.0, 0.0])
        else:
            reference = path[-1, :2]
        return (
            int(395 + (x - reference[0]) * 7.2),
            int(330 - (y - reference[1]) * 7.2),
        )

    plan = goals()
    details = flight["bci_steps"]
    detail_by_command = {item["command_index"]: item for item in details}
    index = 0
    running = True

    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key in (pygame.K_RIGHT, pygame.K_RETURN, pygame.K_SPACE):
                    index = min(index + 1, flight["n_commands"])
                elif event.key == pygame.K_LEFT:
                    index = max(index - 1, 0)
                elif event.key == pygame.K_r:
                    index = 0

        screen.fill((245, 245, 242))
        pygame.draw.rect(screen, (255, 255, 255), (30, 35, 760, 630), border_radius=10)
        pygame.draw.rect(screen, (230, 235, 242), (815, 35, 335, 630), border_radius=10)

        path = flight["path"][: index + 1]
        for segment in range(1, len(path)):
            intended = flight["intended"][segment - 1]
            executed = flight["executed"][segment - 1]
            wrong_turn = (
                intended in ("yaw_left", "yaw_right")
                and executed in ("yaw_left", "yaw_right")
                and intended != executed
            )
            color = (190, 35, 45) if wrong_turn else (31, 78, 121)
            pygame.draw.line(
                screen,
                color,
                world(path[segment - 1, :2]),
                world(path[segment, :2]),
                5,
            )
        if len(path):
            pygame.draw.circle(screen, (190, 35, 45), world(path[-1, :2]), 8)

        for number, point in enumerate(plan, start=1):
            center = world(point)
            pygame.draw.circle(screen, (31, 78, 121), center, 10)
            label = "BASE" if number == 4 else str(number)
            screen.blit(font.render(label, True, (20, 20, 20)), (center[0] + 12, center[1] - 12))

        screen.blit(font.render("2D IHA Güzergahı", True, (20, 20, 20)), (50, 50))
        screen.blit(small.render(f"Adım: {index} / {flight['n_commands']}", True, (70, 70, 70)), (50, 82))

        detail = detail_by_command.get(index)
        rows = [
            f"Tahmin detayı - Subject {subject}",
            "",
        ]
        if detail:
            rows += [
                f"Gerçek niyet: {detail['intended']}",
                f"Makine tahmini: {detail['predicted']}",
                f"Uygulanan komut: {detail['executed']}",
                f"Güven: {detail['confidence']:.3f}",
                f"Eşik: {detail['threshold']:.3f}",
                f"Sonuç: {detail['result']}",
            ]
        elif index == 0:
            rows += ["Başlangıç noktası", "İlk tahmin için sağ oka basın."]
        else:
            rows += ["Bu adım düz ilerleme/keep.", "Yön tahmini yapılmadı."]

        rows += [
            "",
            "Model: FBCSP + Linear SVM",
            "Eğitim: Oturum T, 5 kat",
            "Ön işlem: 22 EEG, minimum-FIR",
            "Pencere: 2.5-5.5 s, 4-36 Hz",
            "",
            "Sağ ok / Enter: sonraki",
            "Sol ok: önceki",
            "R: başa dön",
            "ESC: çık",
        ]
        for line_number, text in enumerate(rows):
            color = (20, 20, 20)
            if text.startswith("Sonuç:"):
                color = (170, 35, 35) if detail and detail["result"] == "YANLIŞ" else (20, 120, 70)
            screen.blit(font.render(text, True, color), (840, 58 + line_number * 38))

        pygame.display.flip()
        clock.tick(60)

    pygame.quit()


def main() -> None:
    ensure_dirs()
    show = "--show" in sys.argv
    demo = "--demo" in sys.argv
    print("No classifier is fit. Session E supplies stored predictions only.")
    print(f"Straight-line route length: {optimal_length_m():.1f} m")
    roles = rank_subjects()
    pools = {subject: trial_pools(subject) for subject in roles.values()}

    if demo:
        subject = roles["median"]
        flight = run_demo(pools[subject], subject)
        print("=" * 72)
        print(
            "SONUC",
            f"tamamlandı={bool(flight['completed'])}",
            f"komut={flight['n_commands']}",
            f"yanlış_dönüş={flight['wrong_turns']}",
            f"reddedilen_dönüş={flight['rejected_turns']}",
            f"geçen_süre_s={flight['mission_time_s']:.1f}",
            f"yol_m={flight['path_length_m']:.1f}",
        )
        if show:
            show_interactive_demo(flight, subject)
        return

    jobs = [
        ("perfect", "", False, lambda intended, rng: decode_perfect(intended, rng)),
        ("random", "", False, lambda intended, rng: decode_random(intended, rng)),
    ]
    for role, subject in roles.items():
        pool = pools[subject]
        jobs.append(
            (
                role,
                subject,
                False,
                lambda intended, rng, pool=pool: decode_stored(intended, rng, pool, False),
            )
        )
    # Secondary: the same stored predictions, with the session-T threshold.
    for role, subject in roles.items():
        pool = pools[subject]
        jobs.append(
            (
                f"{role}_threshold",
                subject,
                True,
                lambda intended, rng, pool=pool: decode_stored(intended, rng, pool, True),
            )
        )

    run_rows = []
    examples = []
    shown = False
    for name, subject, flag, decode in jobs:
        rows, example = run_decoder(name, subject, decode, flag)
        run_rows.extend(rows)
        if not flag:
            examples.append((name if subject == "" else f"{name} s{subject}", example))
        if show and name == "median" and not shown:
            show_mission(example, f"Subject {subject}, stored predictions", close_when_done=True)
            shown = True
        print(
            f"{name} subject={subject or '-'} threshold={flag} "
            f"completion={np.mean([row['completed'] for row in rows]):.2f} "
            f"commands={np.mean([row['n_commands'] for row in rows]):.1f} "
            f"wrong={np.mean([row['wrong_turns'] for row in rows]):.1f}",
            flush=True,
        )

    runs = pd.DataFrame(run_rows)
    summary = summarize(runs)
    runs.to_csv(RESULTS_DIR / "closed_loop_runs.csv", index=False)
    summary.to_csv(RESULTS_DIR / "closed_loop_summary.csv", index=False)
    save_figure(examples)
    print(summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
