"""noise_ratio の許容差を指定せずに sigma を選ぶための提案実装。

1. 有効な候補のうち、noise_ratio の最初の大域最小点を求める。
2. 探索の最初の有効候補から、その最小点までの弦を作る。
3. 曲線が弦の下へ最も離れる内点があれば、それを選ぶ。
4. 下側への曲がりがなければ、大域最小点を選ぶ。

元の estimate_binarize_threshold の末尾で使う:

    from threshold_elbow import select_sigma_by_elbow
    return select_sigma_by_elbow(sigmas, noise_ratios)

追加の tolerance、平滑化幅、感度パラメータはない。
Kneedle そのものの実装ではない。既存の探索範囲・刻みや、noise_ratio
という代理指標の妥当性には依存する。微小な曲がりが測定雑音かどうかを
統計的に判定する機能はなく、出力は真の共振周波数を保証しない。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

__all__ = [
    "NoThresholdCandidateError",
    "ElbowSelection",
    "analyze_sigma_by_elbow",
    "select_sigma_by_elbow",
]


class NoThresholdCandidateError(ValueError):
    """有効なしきい値候補がない。"""


@dataclass(frozen=True)
class ElbowSelection:
    sigma: float
    index: int
    minimum_sigma: float
    minimum_index: int
    reason: str
    max_chord_gap: float


def analyze_sigma_by_elbow(
    sigmas: npt.ArrayLike,
    noise_ratios: npt.ArrayLike,
) -> ElbowSelection:
    """採用 sigma と、その選択理由を返す。

    sigma は正・有限・狭義単調増加。
    ratio が非有限の候補と ratio==1 の候補は除外する。元コードの定義で
    ratio==1 は後処理後の残存画素がないことを表す。有効な候補がなければ
    ValueError。有限 ratio の範囲外値も ValueError。

    max_chord_gap は幾何学的な差であり、信頼度や有意性ではない。
    """
    sigma = np.asarray(sigmas, dtype=np.float64)
    ratio = np.asarray(noise_ratios, dtype=np.float64)
    if sigma.ndim != 1 or ratio.shape != sigma.shape or sigma.size == 0:
        raise ValueError("sigmas and noise_ratios must be matching nonempty 1D arrays")
    if not np.all(np.isfinite(sigma)) or np.any(sigma <= 0):
        raise ValueError("sigmas must be finite and positive")
    if np.any(np.diff(sigma) <= 0):
        raise ValueError("sigmas must be strictly increasing")
    finite = np.isfinite(ratio)
    if np.any(finite & ((ratio < 0) | (ratio > 1))):
        raise ValueError("finite noise_ratios must be within [0, 1]")

    valid_indices = np.flatnonzero(finite & (ratio < 1.0))
    if valid_indices.size == 0:
        raise NoThresholdCandidateError(
            "No threshold has finite noise_ratio and retained pixels"
        )

    s = sigma[valid_indices]
    r = ratio[valid_indices]
    k = int(np.argmin(r))  # 同値なら最小 sigma。
    minimum_index = int(valid_indices[k])

    def result(j: int, reason: str, gap: float = 0.0) -> ElbowSelection:
        return ElbowSelection(
            sigma=float(s[j]),
            index=int(valid_indices[j]),
            minimum_sigma=float(s[k]),
            minimum_index=minimum_index,
            reason=reason,
            max_chord_gap=float(gap),
        )

    if k < 2:
        return result(k, "minimum_without_interior_candidate")

    # 大域最小より右は、sigma も ratio も改善しないため対象にしない。
    fraction = (s[: k + 1] - s[0]) / (s[k] - s[0])
    chord = (1.0 - fraction) * r[0] + fraction * r[k]
    gap = chord - r[: k + 1]
    gap[0] = gap[-1] = 0.0
    j = int(np.argmax(gap))
    max_gap = float(gap[j])

    # ratio は [0, 1]。この eps は浮動小数点演算の丸め誤差の対策のみ。
    # 0.01 のようなノイズ比の許容差や統計的有意性のしきい値ではない。
    roundoff = np.finfo(np.float64).eps
    if max_gap <= roundoff:
        return result(k, "minimum_without_lower_elbow", max_gap)

    return result(j, "elbow_before_minimum", max_gap)


def select_sigma_by_elbow(
    sigmas: npt.ArrayLike,
    noise_ratios: npt.ArrayLike,
) -> float:
    """解析処理への組み込み用。採用 sigma のみを返す。"""
    return analyze_sigma_by_elbow(sigmas, noise_ratios).sigma
