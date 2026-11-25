"""관절 확인 그림: 저장한 좌표를 점과 선으로만 그린다 (영상 장면은 넣지 않음).

실행: python -m src.extract.joint_figure --out results/figures/joint_check_A.png

확인할 것: 사람 모양인가, 가로세로 비율이 자연스러운가, 파란색(왼손)이 왼팔 끝에,
주황색(오른손)이 오른팔 끝에 붙어 있는가. 점선은 팔의 손목과 손의 시작점을 잇는다.
"""
import argparse
import random
from collections import defaultdict
from pathlib import Path

import numpy as np

from src.extract import joints as J
from src.utils import read_csv

LEFT, RIGHT, BODY = "#1f9bd7", "#f08c00", "#444444"


def best_frame(kp):
    """점이 가장 많이 보이는 프레임. 여러 개면 가운데에 가까운 것."""
    visible = np.isfinite(kp).all(axis=2).sum(axis=1)
    candidates = np.flatnonzero(visible == visible.max())
    return int(candidates[len(candidates) // 2])


def pick_rows(rows, per_source, seed=42):
    groups = defaultdict(list)
    for row in rows:
        groups[row["source"]].append(row)
    rng = random.Random(seed)
    picked = []
    for source in sorted(groups):
        ordered = sorted(groups[source], key=lambda r: r["sample_id"])
        picked += rng.sample(ordered, min(per_source, len(ordered)))
    return picked


def draw_pose(ax, frame):
    """frame (48, 2). 픽셀 좌표라 y축을 뒤집고 가로세로 비율을 같게 둔다."""
    def lines(edges, color, style="-"):
        for a, b in edges:
            points = frame[[a, b]]
            if np.isfinite(points).all():
                ax.plot(points[:, 0], points[:, 1], style, color=color, linewidth=1.2)

    lines(J.COMMON_ARM_EDGES, BODY)
    for hand, color, wrist in ((J.LEFT_HAND, LEFT, 4), (J.RIGHT_HAND, RIGHT, 5)):
        lines([(hand.start + a, hand.start + b) for a, b in J.HAND_EDGES], color)
        lines([(wrist, hand.start)], color, ":")
        ax.scatter(*frame[hand].T, s=6, color=color)
    ax.scatter(*frame[:6].T, s=14, color=BODY)
    for index, label in ((J.LEFT_SHOULDER, "L"), (J.RIGHT_SHOULDER, "R")):
        if np.isfinite(frame[index]).all():
            ax.annotate(label, frame[index])
    ax.set_aspect("equal")
    ax.invert_yaxis()
    ax.set_xticks([])
    ax.set_yticks([])


def make_figure(rows, root, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    matplotlib.rcParams["font.family"] = ["Malgun Gothic", "DejaVu Sans"]
    n_cols = min(4, len(rows))
    n_rows = (len(rows) + n_cols - 1) // n_cols
    figure, axes = plt.subplots(n_rows, n_cols, figsize=(3.5 * n_cols, 3.5 * n_rows),
                                squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, row in zip(axes.flat, rows):
        with np.load(Path(root) / row["path"]) as data:
            kp = data["kp"]
        ax.axis("on")
        draw_pose(ax, kp[best_frame(kp)])
        # 그림은 공유할 수 있으므로 사람 번호가 든 sample_id는 적지 않는다.
        ax.set_title(f"{row['source']} / {row['word']} / {row['view']}")
    figure.tight_layout()
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(out, dpi=110)
    plt.close(figure)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--index", default="data/keypoints/index.csv")
    parser.add_argument("--root", default=".")
    parser.add_argument("--samples", type=int, default=8, help="출처마다 그릴 샘플 수")
    parser.add_argument("--word", help="이 단어만 그림 (출처끼리 비교할 때)")
    parser.add_argument("--out", default="results/figures/joint_check.png")
    args = parser.parse_args(argv)
    try:
        rows = read_csv(args.index)[1]
    except FileNotFoundError as e:
        parser.error(str(e))
    if args.word:
        rows = [r for r in rows if r["word"] == args.word]
    if not rows or args.samples < 1:
        parser.error("그릴 데이터가 없음")
    picked = pick_rows(rows, args.samples)
    make_figure(picked, args.root, args.out)
    print(f"샘플 {len(picked)}개 -> {args.out}")


if __name__ == "__main__":
    main()
