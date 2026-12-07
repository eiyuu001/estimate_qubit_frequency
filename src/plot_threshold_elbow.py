"""肘点によるしきい値選択の描画・保存。

同じディレクトリに前回の threshold_elbow.py を置いて使用する。
採用点は analyze_sigma_by_elbow の結果をそのまま描画する。

    fig, ax, selection = plot_threshold_elbow(
        sigmas, noise_ratios,
        title="Q51: threshold selection",
        save_path="figures/Q51_elbow.png",
        show=True,
    )
    plt.close(fig)

ax を渡すと既存の subplot に描ける。その場合 save_path は図全体の保存先。
Figure は自動で閉じない。呼出側で必要な編集や保存を終えてから close する。
GUI表示を妨げないよう、このモジュールでは backend を指定しない。
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
import numpy as np
import numpy.typing as npt

from threshold_elbow import ElbowSelection, analyze_sigma_by_elbow

__all__ = ["plot_threshold_elbow"]


def plot_threshold_elbow(
    sigmas: npt.ArrayLike,
    noise_ratios: npt.ArrayLike,
    *,
    ax: Axes | None = None,
    title: str = "Threshold selection",
    save_path: str | Path | None = None,
    show: bool = False,
    dpi: int = 180,
) -> tuple[Figure, Axes, ElbowSelection]:
    """曲線、最小点までの弦、最小点、採用点、選択理由を描く。

    Returns:
        (fig, ax, selection)。selection.sigma が図の採用値と一致する。

    保存は表示より先に行う。保存先の親ディレクトリは自動で作成する。
    PNG/PDF/SVGなどの形式はsave_pathの拡張子によって決まる。
    show=Trueではplt.show()を呼ぶ（他の開いている図も表示対象になる）。
    dpiは画像の解像度だけに作用し、しきい値選択には影響しない。
    """
    sigma = np.asarray(sigmas, dtype=np.float64)
    ratio = np.asarray(noise_ratios, dtype=np.float64)
    selection = analyze_sigma_by_elbow(sigma, ratio)

    # selectionのindexは、無効候補を除く前の元配列のindex。
    finite = np.isfinite(ratio)
    valid_indices = np.flatnonzero(finite & (ratio < 1.0))
    prefix = valid_indices[valid_indices <= selection.minimum_index]
    start, k, j = int(prefix[0]), selection.minimum_index, selection.index

    if ax is None:
        fig, ax = plt.subplots(figsize=(7.0, 5.2), layout="constrained")
    else:
        fig = ax.figure

    # 非有限値は欠測として線を切る。ratio==1は灰色の×も付ける。
    ax.plot(
        sigma,
        np.where(finite, ratio, np.nan),
        "o-",
        color="#315f99",
        markersize=3.6,
        linewidth=1.5,
        label="Noise ratio",
    )
    excluded = finite & (ratio == 1.0)
    if np.any(excluded):
        ax.scatter(
            sigma[excluded],
            ratio[excluded],
            marker="x",
            s=40,
            color="#777777",
            zorder=4,
            label="No retained pixels (excluded)",
        )

    # 最小点が最初の有効候補なら、弦を作る区間がない。
    if prefix.size >= 2:
        fraction = (sigma[prefix] - sigma[start]) / (sigma[k] - sigma[start])
        chord = (1.0 - fraction) * ratio[start] + fraction * ratio[k]
        ax.plot(
            sigma[prefix],
            chord,
            "--",
            color="#d28630",
            linewidth=1.8,
            label="Chord to first global minimum",
        )

    ax.scatter(
        [sigma[k]],
        [ratio[k]],
        marker="s",
        s=88,
        facecolors="none",
        edgecolors="#b54c49",
        linewidth=1.8,
        zorder=5,
        label=f"Global minimum: sigma={sigma[k]:.2f}",
    )
    ax.scatter(
        [sigma[j]],
        [ratio[j]],
        color="#16855b",
        s=60,
        zorder=6,
        label=f"Selected: sigma={sigma[j]:.2f}",
    )
    ax.axvline(sigma[j], color="#16855b", linestyle=":", linewidth=1.5)

    if selection.reason == "elbow_before_minimum":
        fraction = (sigma[j] - sigma[start]) / (sigma[k] - sigma[start])
        chord_at_selection = (1.0 - fraction) * ratio[start] + fraction * ratio[k]
        ax.annotate(
            "",
            xy=(sigma[j], ratio[j]),
            xytext=(sigma[j], chord_at_selection),
            arrowprops={"arrowstyle": "<->", "color": "#8257a1", "lw": 1.8},
        )
        right_side = sigma[j] <= (sigma[0] + sigma[-1]) / 2.0
        ax.annotate(
            "Largest lower gap",
            xy=(sigma[j], (ratio[j] + chord_at_selection) / 2.0),
            xytext=(9 if right_side else -9, 0),
            textcoords="offset points",
            ha="left" if right_side else "right",
            va="center",
            fontsize=9,
            color="#704788",
        )
    else:
        message = (
            "No lower elbow;\nkeep minimum"
            if selection.reason == "minimum_without_lower_elbow"
            else "No interior candidate;\nkeep minimum"
        )
        text_x = 0.55 if sigma[j] <= (sigma[0] + sigma[-1]) / 2.0 else 0.05
        ax.annotate(
            message,
            xy=(sigma[j], ratio[j]),
            xytext=(text_x, 0.30),
            textcoords="axes fraction",
            fontsize=10,
            color="#126b4c",
            arrowprops={"arrowstyle": "->", "color": "#16855b", "lw": 1.5},
        )

    ax.set_xlabel("Sigma", fontsize=11)
    ax.set_ylabel("Noise ratio", fontsize=11)
    ax.set_title(title, fontsize=12, fontweight="semibold")
    ax.tick_params(labelsize=10)
    ax.grid(alpha=0.18)
    ax.margins(x=0.03, y=0.08)
    ax.legend(loc="best", fontsize=8.5)

    if save_path is not None:
        destination = Path(save_path).expanduser()
        destination.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(destination, dpi=dpi, bbox_inches="tight", facecolor="white")
    if show:
        plt.show()

    return fig, ax, selection
