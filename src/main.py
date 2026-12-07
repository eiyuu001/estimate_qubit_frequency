import matplotlib.pyplot as plt
import argparse
import copy
import dataclasses
import functools
import itertools
import json
import operator
import os
from pathlib import Path
from typing import (
    cast,
    Sequence,
)
import plotly.graph_objects as go
import numpy as np
import numpy.typing as npt
import scipy.ndimage
from representative_y import (
    HorizontalRunLengthEstimator,
    FirstPointMeetingWidthFromTipStrategy,
)
from plot_threshold_elbow import plot_threshold_elbow
from threshold_elbow import (
    NoThresholdCandidateError,
    analyze_sigma_by_elbow,
)


@dataclasses.dataclass
class QubitResponseConfig:
    binarize_threshold_sigma_plus: float
    binarize_threshold_sigma_minus: float
    top_power: float
    f01_height_min: float
    f01_moment_thresholds: Sequence[float]
    f12_distance_min: float
    f12_distance_max: float
    f12_height_min: float

    def __post_init__(self):
        self._validate()

    def _validate(self):
        if self.binarize_threshold_sigma_plus <= 0:
            raise ValueError('binarize_thresholds_sigma_plus must be positive')

        if self.binarize_threshold_sigma_minus >= 0:
            raise ValueError('binarize_thresholds_sigma_minus must be negative')

        if self.f01_height_min <= 0:
            raise ValueError('f01_height_min must be > 0')

        if len(self.f01_moment_thresholds) == 0 or any(
            b <= a for a, b in itertools.pairwise(self.f01_moment_thresholds)
        ):
            raise ValueError('f01_moment_thresholds must be strictly increasing')

        if self.f12_distance_min < 0 or self.f12_distance_min > self.f12_distance_max:
            raise ValueError('bad f12 distance range')

        if self.f12_height_min <= 0:
            raise ValueError('f12_height_min must be > 0')


class QubitResponse:
    def __init__(
        self,
        xs: Sequence[float],
        ys: Sequence[float],
        zs: Sequence[Sequence[float]],
        config: QubitResponseConfig,
    ):
        self.xs = np.asarray(xs, dtype=np.float64)
        self.ys = np.asarray(ys, dtype=np.float64)
        self.zs = np.asarray(zs, dtype=np.float64)
        self.config = config

        self.peak_repr_y_strategy = FirstPointMeetingWidthFromTipStrategy(
            HorizontalRunLengthEstimator(), min_width=2
        )

        self._validate_input()

    @functools.cached_property
    def zs_labeled(self) -> npt.NDArray[np.int32]:
        _zs = self.standardize(self.zs)
        _zs = self.binarize(
            _zs,
            self.config.binarize_threshold_sigma_plus,
            self.config.binarize_threshold_sigma_minus,
        )
        _zs = self.remove_noise(_zs)

        return _zs

    def compute_representative_y(self, target_label):
        repr_y_min = self.zs.shape[0]

        for peak in sorted(self.peaks, key=operator.attrgetter('height'), reverse=True):
            idx_x = peak.x_start
            idx_y = self.zs.shape[0] - peak.height

            if idx_y > repr_y_min:
                break

            label = cast(int, self.zs_labeled[idx_y, idx_x])

            if label != target_label:
                continue

            mask = self.zs_labeled == label
            repr_y = self.peak_repr_y_strategy.compute_representative_y(
                mask=mask,
                tip_x=idx_x,
                tip_y=idx_y,
            )
            if repr_y < repr_y_min:
                repr_y_min = repr_y

        return repr_y_min

    @functools.cached_property
    def f01(self):
        idx_max_height = np.argmax(self.heights)
        max_height = self.heights[idx_max_height]
        max_height_db = self.heights_db[idx_max_height]

        if max_height_db < self.config.f01_height_min:
            return None

        idx_y = len(self.zs) - max_height

        candidates = np.where(np.asarray(self.heights) == max_height)[0]
        idx_max = np.argmax(np.abs(self.zs[idx_y, candidates]))
        idx_x = candidates[idx_max]

        frequency = cast(float, self.xs[idx_x])
        label = cast(int, self.zs_labeled[idx_y, idx_x])
        repr_y = self.compute_representative_y(label)
        if repr_y < self.zs.shape[0]:
            repr_db = self.ys[repr_y]
        else:
            repr_db = self.config.top_power

        moment = self.compute_moment(
            self.zs, self.zs_labeled, self.levers, self.y_diffs, label
        )
        quality_level = np.searchsorted(
            self.config.f01_moment_thresholds, moment, side='left'
        )
        quality_level = int(quality_level)
        return QubitResponse.F01(
            idx_x=idx_x,
            idx_y=idx_y,
            frequency=frequency,
            repr_db=repr_db,
            label=label,
            moment=moment,
            quality_level=quality_level,
        )

    @functools.cached_property
    def f12(self):
        if self.f01 is None:
            return None

        peaks = [
            peak
            for peak in self.peaks
            if self.config.f12_distance_min
            <= self.f01.frequency - peak.frequency_right
            <= self.config.f12_distance_max
            and peak.height_db >= self.config.f12_height_min
        ]

        if not peaks:
            return None

        max_height = max(peak.height for peak in peaks)
        peaks = [peak for peak in peaks if peak.height == max_height]
        peak = max(peaks, key=lambda p: p.x_end)

        idx_y = self.zs.shape[0] - peak.height
        idx_x = np.argmax(abs(self.zs[idx_y][peak.x_start : peak.x_end])) + peak.x_start
        frequency = cast(float, self.xs[idx_x])

        return QubitResponse.F12(
            idx_x=cast(int, idx_x),
            idx_y=idx_y,
            frequency=frequency,
        )

    @functools.cached_property
    def peaks(self):
        _peaks: list[QubitResponse.Peak] = []
        x_start: int | None = None

        heights = zip(self.heights, self.heights_db)
        heights = itertools.chain([(0, 0)], heights, [(0, 0)])
        for x, ((height_prev, height_db_prev), (height, _)) in enumerate(
            itertools.pairwise(heights)
        ):
            if height > height_prev:
                x_start = x

            elif height < height_prev and x_start is not None:
                _peaks.append(
                    QubitResponse.Peak(
                        x_start=x_start,
                        x_end=x,
                        height=height_prev,
                        height_db=height_db_prev,
                        frequency_right=self.xs[x - 1],
                    )
                )
                x_start = None

        return _peaks

    @functools.cached_property
    def heights(self) -> npt.NDArray[np.int32]:
        return self.compute_heights(self.zs_labeled)

    @functools.cached_property
    def heights_db(self) -> npt.NDArray[np.float64]:
        h_map = np.append(0.0, self.config.top_power - self.ys[::-1])
        return h_map[self.heights]

    @functools.cached_property
    def levers(self) -> npt.NDArray[np.float64]:
        return self.config.top_power - self.ys

    @functools.cached_property
    def y_diffs(self) -> npt.NDArray[np.float64]:
        return np.diff(np.append(self.ys, self.config.top_power))

    def _validate_input(self):
        if self.zs.ndim != 2:
            raise ValueError(f'zs must be 2D, got {self.zs.ndim}D')
        if self.zs.shape != (len(self.ys), len(self.xs)):
            raise ValueError(
                f'shape mismatch: zs{self.zs.shape} vs (len(ys),len(xs))={(len(self.ys),len(self.xs))}'
            )
        if not np.all(np.isfinite(self.zs)):
            raise ValueError('zs contains NaN/Inf')
        if len(self.xs) < 2 or len(self.ys) < 2:
            raise ValueError('xs/ys too short')
        if np.any(np.diff(self.xs) <= 0):
            raise ValueError('xs must be strictly increasing')
        if np.any(np.diff(self.ys) <= 0):
            raise ValueError('ys must be strictly increasing')
        if self.config.top_power <= np.max(self.ys):
            raise ValueError(
                '`top_power` must be greater than the maximum value of ys.'
            )

    @staticmethod
    def compute_moment(
        zs: npt.NDArray[np.float64],
        zs_labeled: npt.NDArray[np.int32],
        levers: npt.NDArray[np.float64],
        y_diffs: npt.NDArray[np.float64],
        label: int,
    ) -> float:
        indices_y, indices_x = np.where(zs_labeled == label)
        weights = np.abs(zs[indices_y, indices_x])
        return float(np.sum(weights * levers[indices_y] * y_diffs[indices_y]))

    @staticmethod
    def standardize(zs: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        std = zs.std()
        if std < 1e-12:
            raise ValueError('degenerate std')
        return (zs - zs.mean()) / std

    @staticmethod
    def binarize(
        zs: npt.NDArray[np.float64],
        threshold_plus: float,
        threshold_minus: float,
    ) -> npt.NDArray[np.int32]:
        return np.where((zs > threshold_plus) | (zs < threshold_minus), 1, 0).astype(
            np.int32, copy=False
        )

    @staticmethod
    def remove_noise(zs: npt.NDArray[np.int32]):
        result = scipy.ndimage.label(zs)
        labeled, _ = cast(tuple[npt.NDArray[np.int32], int], result)
        objects = scipy.ndimage.find_objects(labeled)
        valid_labels = [
            i + 1
            for i, obj in enumerate(objects)
            if obj is not None and obj[0].stop == zs.shape[0]
        ]
        return labeled * np.isin(labeled, valid_labels).astype(np.int32)

    @staticmethod
    def compute_heights(
        zs_bin: npt.NDArray[np.int32],
    ) -> npt.NDArray[np.int32]:
        mask = zs_bin != 0

        first = np.argmax(mask, axis=0)
        first[~mask.any(axis=0)] = mask.shape[0]

        return (mask.shape[0] - first).astype(np.int32, copy=False)

    @dataclasses.dataclass
    class F01:
        idx_x: int
        idx_y: int
        frequency: float
        repr_db: float
        label: int
        moment: float
        quality_level: int

    @dataclasses.dataclass
    class F12:
        idx_x: int
        idx_y: int
        frequency: float

    @dataclasses.dataclass
    class Peak:
        x_start: int
        x_end: int
        height: int
        height_db: float
        frequency_right: float


@dataclasses.dataclass
class EstimateBinarizeThresholdConfig:
    sweep_min: float
    sweep_max: float
    resolution: int

    def __post_init__(self):
        self._validate()

    def _validate(self):
        if self.resolution <= 1:
            raise ValueError('resolution must be >= 1')

    @property
    def step(self):
        return (self.sweep_max - self.sweep_min) / (self.resolution - 1)


@dataclasses.dataclass
class EstimateQubitFrequencyConfig:
    qubit_response_config: QubitResponseConfig
    estimate_binarize_threshold_config: EstimateBinarizeThresholdConfig | None


@dataclasses.dataclass
class OutputConfig:
    qubit_name: str
    image_dir_base: str | None
    plot_binarize_threshold_estimation: bool
    write_binarize_threshold_estimation: bool

    @property
    def qubit_dir(self):
        if self.image_dir_base:
            return os.path.join(self.image_dir_base, self.qubit_name)
        else:
            return None


@dataclasses.dataclass
class ComputeNoiseRatioArtifacts:
    zs_bin_raw: npt.NDArray[np.int32]
    zs_bin_denoised: npt.NDArray[np.int32]


def compute_noise_ratio(
    zs: npt.NDArray[np.float64],
    sigma_plus: float,
    sigma_minus: float,
) -> tuple[float, ComputeNoiseRatioArtifacts]:
    _zs = QubitResponse.standardize(zs)
    _zs = QubitResponse.binarize(_zs, sigma_plus, sigma_minus)
    _zs_bin_raw = (_zs != 0).astype(_zs.dtype)
    _zs_bin_denoised = QubitResponse.remove_noise(_zs)
    _zs_bin_denoised = (_zs_bin_denoised != 0).astype(_zs.dtype)

    heights = QubitResponse.compute_heights(_zs_bin_denoised)
    _zs_bin_denoised[:, heights == 1] = 0

    count_raw = np.count_nonzero(_zs_bin_raw)
    count_denoised = np.count_nonzero(_zs_bin_denoised)
    if count_raw == 0:
        noise_ratio = 1.0
    else:
        noise_ratio = 1.0 - count_denoised / count_raw

    artifacts = ComputeNoiseRatioArtifacts(
        zs_bin_raw=_zs_bin_raw,
        zs_bin_denoised=_zs_bin_denoised,
    )

    return noise_ratio, artifacts


@dataclasses.dataclass
class ThresholdEstimationOutputConfig:
    output_conf: OutputConfig | None = None

    @property
    def save_path_base(self) -> Path | None:
        return (
            Path(self.output_conf.qubit_dir)
            if self.output_conf and self.output_conf.qubit_dir
            else None
        )

    @property
    def show_noise_ratios(self) -> bool:
        return bool(
            self.output_conf and self.output_conf.plot_binarize_threshold_estimation
        )

    @property
    def save_noise_ratios(self) -> bool:
        return bool(
            self.output_conf and self.output_conf.write_binarize_threshold_estimation
        )

    @property
    def title_noise_ratios(self) -> str:
        if self.output_conf:
            return f'{self.output_conf.qubit_name}: threshold selection'
        else:
            return 'threshold selection'

    @property
    def save_path_noise_ratios(self) -> Path | None:
        if not self.save_noise_ratios:
            return None

        base = self.save_path_base

        if base is None:
            return None

        return base / 'noise_ratios_elbow.png'

    @property
    def save_binarized_zs(self) -> bool:
        return bool(
            self.output_conf and self.output_conf.write_binarize_threshold_estimation
        )

    def save_path_binarized_zs(self, sigma: float) -> Path | None:
        if not self.save_binarized_zs:
            return None

        base = self.save_path_base

        if base is None:
            return None

        sigma_id = round(abs(sigma) * 100)
        return base / f'{sigma_id}.png'


def estimate_binarize_threshold(
    data,
    conf: EstimateBinarizeThresholdConfig,
    output_conf: ThresholdEstimationOutputConfig,
) -> float:
    zs = data['data'][0]['z']
    _zs = np.asarray(zs, dtype=np.float64)

    sigmas: list[float] = []
    noise_ratios: list[float] = []
    for i in range(conf.resolution):
        sigma_plus = conf.sweep_min + i * conf.step
        sigma_minus = -sigma_plus
        sigmas.append(sigma_plus)
        noise_ratio, artifacts = compute_noise_ratio(_zs, sigma_plus, sigma_minus)
        noise_ratios.append(noise_ratio)

        save_path = output_conf.save_path_binarized_zs(sigma_plus)
        if save_path is not None:
            save_path.parent.mkdir(parents=True, exist_ok=True)
            fig = create_figure(data, artifacts.zs_bin_raw)
            fig.write_image(save_path)

    save_path = output_conf.save_path_noise_ratios
    if output_conf.show_noise_ratios or (save_path is not None):
        mpl_fig, _, selection = plot_threshold_elbow(
            sigmas,
            noise_ratios,
            title=output_conf.title_noise_ratios,
            save_path=save_path,
            show=output_conf.show_noise_ratios,
        )

        plt.close(mpl_fig)

    else:
        selection = analyze_sigma_by_elbow(sigmas, noise_ratios)

    return selection.sigma


def create_figure(data, zs=None):
    if zs is not None:
        data = copy.deepcopy(data)
        data['data'][0]['z'] = zs.tolist()

    return go.Figure(**data)


def retry_trim(data, conf):
    conf.top_power = data['data'][0]['y'][-1]
    data['data'][0]['y'] = data['data'][0]['y'][:-1]
    data['data'][0]['z'] = data['data'][0]['z'][:-1]
    return data, conf


def estimate_config(
    data,
    conf: EstimateQubitFrequencyConfig,
    output_conf: OutputConfig,
) -> EstimateQubitFrequencyConfig:
    new_conf = EstimateQubitFrequencyConfig(**conf.__dict__)

    if conf.estimate_binarize_threshold_config:
        sigma_opt = estimate_binarize_threshold(
            data,
            conf.estimate_binarize_threshold_config,
            ThresholdEstimationOutputConfig(output_conf),
        )
        new_conf.qubit_response_config.binarize_threshold_sigma_plus = sigma_opt
        new_conf.qubit_response_config.binarize_threshold_sigma_minus = -sigma_opt

    return new_conf


def process_data(
    data,
    conf: EstimateQubitFrequencyConfig,
    output_conf: OutputConfig,
    image_dir_base=None,
    plot=False,
    json_output=False,
    retry_with_trim=False,
):
    retry_attempts = []

    try:
        try:
            conf = estimate_config(data, conf, output_conf)
        except NoThresholdCandidateError:
            if not retry_with_trim:
                raise

            retry_attempts.append({'strategy': 'trim'})
            data, conf.qubit_response_config = retry_trim(
                data, conf.qubit_response_config
            )
            conf = estimate_config(data, conf, output_conf)

        qubit_response = QubitResponse(
            data['data'][0]['x'],
            data['data'][0]['y'],
            data['data'][0]['z'],
            conf.qubit_response_config,
        )

        if qubit_response.f01 is None and retry_with_trim and not retry_attempts:
            retry_attempts.append({'strategy': 'trim'})
            data, conf.qubit_response_config = retry_trim(
                data, conf.qubit_response_config
            )
            conf = estimate_config(data, conf, output_conf)
            qubit_response = QubitResponse(
                data['data'][0]['x'],
                data['data'][0]['y'],
                data['data'][0]['z'],
                conf.qubit_response_config,
            )

        f01 = qubit_response.f01
        f12 = qubit_response.f12
    except Exception as e:
        if json_output:
            result = {
                'f01_frequency': None,
                'f12_frequency': None,
                'f01_repr_db': None,
                'quality_level': None,
                'status': 'ERROR',
                'error': str(e),
                'retry': {
                    'performed': bool(retry_attempts),
                    'attempts': retry_attempts,
                },
            }
            print(json.dumps(result))
            return
        raise

    if image_dir_base or plot:
        fig = create_figure(data)

        if f01:
            fig.add_vline(
                x=f01.frequency,
                line_width=1,
                line_color='red',
                line_dash='dash',
            )
            fig.add_trace(
                go.Scatter(
                    x=[f01.frequency],
                    y=[f01.repr_db],
                    mode='markers',
                    marker=dict(
                        color='red',
                        size=8,
                        symbol='x',
                    ),
                    showlegend=False,
                )
            )

        if f12:
            fig.add_vline(
                x=f12.frequency,
                line_width=1,
                line_color='purple',
                line_dash='dash',
            )

        if image_dir_base:
            if f01:
                moment = int(f01.moment)
                quality_level = f01.quality_level
            else:
                moment = 0
                quality_level = 0

            image_dir = os.path.join(image_dir_base, str(quality_level))
            os.makedirs(image_dir, exist_ok=True)
            qubit_idx = data['layout']['title']['text'][-3:]

            fig.write_image(
                os.path.join(image_dir, f'qubit_{qubit_idx}_{moment:06}.png')
            )

            fig.write_image(
                os.path.join(image_dir_base, f'qubit_{qubit_idx}_0_marked.png')
            )

            fig1 = create_figure(data)
            fig1.write_image(
                os.path.join(image_dir_base, f'qubit_{qubit_idx}_1_orig.png')
            )

            mask = qubit_response.zs_labeled == 2
            tmp = qubit_response.zs_labeled
            tmp[mask] = np.max(tmp) + 1
            fig2 = create_figure(data, qubit_response.zs_labeled)
            fig2.write_image(
                os.path.join(image_dir_base, f'qubit_{qubit_idx}_2_binarize.png')
            )

        if plot:
            fig.show()

    if json_output:
        if f01:
            f01_freq = f01.frequency
            f01_repr_db = f01.repr_db
            quality_level = f01.quality_level
        else:
            f01_freq = None
            f01_repr_db = None
            quality_level = 0

        if f12:
            f12_freq = f12.frequency
        else:
            f12_freq = None

        result = {
            'f01_frequency': f01_freq,
            'f12_frequency': f12_freq,
            'f01_repr_db': f01_repr_db,
            'quality_level': quality_level,
            'status': 'OK',
            'error': None,
            'retry': {
                'performed': bool(retry_attempts),
                'attempts': retry_attempts,
            },
        }
        print(json.dumps(result))
    return qubit_response


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('-f', '--input-file', required=True)
    parser.add_argument('-c', '--conf-file', required=True)
    parser.add_argument('--image-dir')
    parser.add_argument('--plot', action='store_true')
    parser.add_argument('--json', action='store_true')
    parser.add_argument('--retry-with-trim', action='store_true')
    parser.add_argument('--debug', action='store_true')
    args = parser.parse_args()

    with open(args.conf_file) as f:
        _conf = json.load(f)
        if 'qubit_response' not in _conf:
            conf = EstimateQubitFrequencyConfig(
                qubit_response_config=QubitResponseConfig(**_conf),
                estimate_binarize_threshold_config=None,
            )
        else:
            if 'estimate_binarize_threshold' in _conf:
                estimate_binarize_threshold_config = EstimateBinarizeThresholdConfig(
                    **_conf['estimate_binarize_threshold']
                )
            else:
                estimate_binarize_threshold_config = None

            conf = EstimateQubitFrequencyConfig(
                qubit_response_config=QubitResponseConfig(**_conf['qubit_response']),
                estimate_binarize_threshold_config=estimate_binarize_threshold_config,
            )

    with open(args.input_file) as f:
        data = json.load(f)

    output_conf = OutputConfig(
        qubit_name=Path(args.input_file).stem,
        image_dir_base=args.image_dir,
        plot_binarize_threshold_estimation=args.debug and args.plot,
        write_binarize_threshold_estimation=args.debug and args.image_dir,
    )

    if args.debug and output_conf.qubit_dir:
        Path(output_conf.qubit_dir).mkdir(parents=True, exist_ok=True)

    process_data(
        data,
        conf,
        output_conf,
        args.image_dir,
        args.plot,
        args.json,
        args.retry_with_trim,
    )


if __name__ == '__main__':
    main()
