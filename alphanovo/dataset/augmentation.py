"""Spectrum augmentation configuration and factory."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal, Self

from alphanovo.dataset.transforms import (
    Compose,
    EmpiricalPeakMaskConfig,
    IntensityNoise,
    L2Normalize,
    MzJitter,
    PeakMask,
    SpectrumTransform,
)


@dataclass(frozen=True, slots=True)
class AugmentationConfig:
    """Spectrum augmentation settings.

    Parameters
    ----------
    enabled : bool
        Enable augmentation for training spectra.
    peak_mask_mode : {"uniform", "annotation_aware"}
        Peak masking policy.
    peak_mask_prob : float, optional
        Drop probability for uniform masking; absent for annotation-aware masking.
    peak_mask_min_peaks : int
        Minimum number of surviving peaks.
    peak_mask_intensity_bin_edges : tuple of float, optional
        Raw relative-intensity bin thresholds for annotation-aware masking.
    peak_mask_intensity_keep_probs : tuple of float, optional
        Annotated-ion retention probabilities for each bin.
    peak_mask_noise_keep_probs : tuple of float, optional
        Unannotated-peak retention probabilities for each bin.
    peak_mask_target_keep_rate : float, optional
        Mean retention target for each spectrum before minimum-peak rescue.
    intensity_noise_sigma : float
        Log-normal intensity multiplier standard deviation.
    mz_jitter_sigma_ppm : float
        Fragment m/z noise standard deviation in ppm.
    precursor_mz_noise_sigma_ppm : float
        Precursor m/z noise standard deviation in ppm.
    """

    enabled: bool = False
    peak_mask_mode: Literal["uniform", "annotation_aware"] = "uniform"
    peak_mask_prob: float | None = 0.0
    peak_mask_min_peaks: int = 5
    peak_mask_intensity_bin_edges: tuple[float, ...] | None = None
    peak_mask_intensity_keep_probs: tuple[float, ...] | None = None
    peak_mask_noise_keep_probs: tuple[float, ...] | None = None
    peak_mask_target_keep_rate: float | None = None
    intensity_noise_sigma: float = 0.0
    mz_jitter_sigma_ppm: float = 0.0
    precursor_mz_noise_sigma_ppm: float = 0.0
    _peak_mask: PeakMask = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "_peak_mask", self._build_peak_mask())
        if self.intensity_noise_sigma < 0.0:
            raise ValueError(f"intensity_noise_sigma must be >= 0, got {self.intensity_noise_sigma}")
        if self.mz_jitter_sigma_ppm < 0.0:
            raise ValueError(f"mz_jitter_sigma_ppm must be >= 0, got {self.mz_jitter_sigma_ppm}")
        if self.precursor_mz_noise_sigma_ppm < 0.0:
            raise ValueError(f"precursor_mz_noise_sigma_ppm must be >= 0, got {self.precursor_mz_noise_sigma_ppm}")

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any]) -> Self:
        """Build an immutable configuration from a Hydra or plain mapping.

        Parameters
        ----------
        values : Mapping[str, Any]
            Augmentation values, including optional sequence-valued keep curves.

        Returns
        -------
        AugmentationConfig
            Validated configuration with curves stored as tuples.
        """
        config = dict(values)
        for name in ("peak_mask_intensity_bin_edges", "peak_mask_intensity_keep_probs", "peak_mask_noise_keep_probs"):
            if name in config and config[name] is not None:
                config[name] = tuple(config[name])
        return cls(**config)

    def _build_peak_mask(self) -> PeakMask:
        curve_fields = (
            self.peak_mask_intensity_bin_edges,
            self.peak_mask_intensity_keep_probs,
            self.peak_mask_noise_keep_probs,
            self.peak_mask_target_keep_rate,
        )
        empirical_config = None
        if self.peak_mask_mode == "uniform":
            if any(value is not None for value in curve_fields):
                raise ValueError("Uniform peak masking does not accept empirical keep curves.")
        elif self.peak_mask_mode == "annotation_aware":
            if any(value is None for value in curve_fields):
                raise ValueError("Annotation-aware peak masking requires intensity and noise curves and a target rate.")
            empirical_config = EmpiricalPeakMaskConfig(
                bin_edges=self.peak_mask_intensity_bin_edges,
                keep_probs=self.peak_mask_intensity_keep_probs,
                noise_keep_probs=self.peak_mask_noise_keep_probs,
                target_keep_rate=self.peak_mask_target_keep_rate,
            )
        return PeakMask(
            mode=self.peak_mask_mode,
            prob=self.peak_mask_prob,
            min_peaks=self.peak_mask_min_peaks,
            empirical_config=empirical_config,
        )


def build_augmentation(cfg: AugmentationConfig) -> SpectrumTransform | None:
    """Build a spectrum augmentation pipeline from *cfg*.

    Parameters
    ----------
    cfg : AugmentationConfig
        Augmentation configuration.

    Returns
    -------
    SpectrumTransform | None
        A :class:`Compose` pipeline when at least one transform is active,
        or ``None`` when augmentation is disabled.
    """
    if not cfg.enabled:
        return None

    transforms: list[SpectrumTransform] = []

    if cfg.peak_mask_mode == "annotation_aware" or (cfg.peak_mask_prob is not None and cfg.peak_mask_prob > 0.0):
        transforms.append(cfg._peak_mask)

    if cfg.intensity_noise_sigma > 0.0:
        transforms.append(IntensityNoise(sigma=cfg.intensity_noise_sigma))

    if cfg.mz_jitter_sigma_ppm > 0.0:
        transforms.append(MzJitter(sigma_ppm=cfg.mz_jitter_sigma_ppm))

    if not transforms:
        return None

    transforms.append(L2Normalize())

    return Compose(transforms)
