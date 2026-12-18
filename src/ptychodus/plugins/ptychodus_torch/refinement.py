"""The spectral refinement's device side, in PyTorch.

Imported only inside :meth:`~.reconstructor.SpectralReconstructor.reconstruct`, after the
host has computed what the CPU refinement computes before its first step
(:func:`ptychodus.api.simulate.object.prepare_spectral_refinement`). The numerics are those
of :func:`ptychodus.api.simulate.object.generate_spectral_object`, with substitutions exact
up to single-precision rounding:

- the Fresnel transform as one FFT pair per wave, its input-plane phase folded into the
  probes as :class:`~ptychodus.api.forward_model.FoldedFresnelTransform` folds it, and for
  even extents ``(-1)^(i+j)`` too, which keeps the weights in detector order; for an odd
  extent the detector maps and patterns are put in FFT order once instead;
- the angular spectrum as ``ifft2(H * fft2(x))``, its adjoint through ``conj(H)``;
- no ``1 / mean`` normalization of the identity weights, which the power steps undo;
- the probes shifted onto the positions, the weights and the measured amplitudes
  recomputed for every chunk of every pass from the raw patterns kept on the device;
- patch indexes formed inside the kernels, and complex arithmetic on real views, which
  the compiler fuses.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass
import logging
import math
import time
from typing import Any

import numpy
import numpy.typing
import torch

from ptychodus.api.constants import TWO_PI
from ptychodus.api.forward_model import (
    AmplitudeFit,
    ForwardModel,
    compute_probe_consistency,
    measure_corrected_intensities,
    split_into_chunks,
    warn_if_probe_inconsistent,
)
from ptychodus.api.object import Object
from ptychodus.api.product import LossValue, Product
from ptychodus.api.propagate import AngularSpectrumPropagator, FresnelTransformPropagator
from ptychodus.api.reconstruct import ReconstructInput, ReconstructOutput
from ptychodus.api.simulate.object import SpectralModulus, SpectralSetup
from ptychodus.api.spectral import SpectralPreprocessing, measure_intensity_scale
from ptychodus.api.typing import RealArrayType

from .options import SpectralCompile, SpectralRefinementOptions

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------------------
# Kernels: module-level functions over real views, compiled on request.
# ---------------------------------------------------------------------------------------


def _shift_spectra(
    spectra: torch.Tensor, ramp_y: torch.Tensor, ramp_x: torch.Tensor
) -> torch.Tensor:
    """``spectra (.., m, h, w)`` times each placement's ramps ``(n, h)`` and ``(n, w)``."""
    s = torch.view_as_real(spectra)
    y = torch.view_as_real(ramp_y)[:, None, :, None, :]
    x = torch.view_as_real(ramp_x)[:, None, None, :, :]
    yx_real = y[..., 0] * x[..., 0] - y[..., 1] * x[..., 1]
    yx_imaginary = y[..., 0] * x[..., 1] + y[..., 1] * x[..., 0]
    real = s[..., 0] * yx_real - s[..., 1] * yx_imaginary
    imaginary = s[..., 0] * yx_imaginary + s[..., 1] * yx_real
    return torch.view_as_complex(torch.stack((real, imaginary), dim=-1))


def _multiply(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """``a * b`` for complex *b* broadcast against complex *a*."""
    p = torch.view_as_real(a)
    q = torch.view_as_real(b)
    real = p[..., 0] * q[..., 0] - p[..., 1] * q[..., 1]
    imaginary = p[..., 0] * q[..., 1] + p[..., 1] * q[..., 0]
    return torch.view_as_complex(torch.stack((real, imaginary), dim=-1))


def _gather_multiply(
    probes: torch.Tensor, canvas: torch.Tensor, starts: torch.Tensor, offsets: torch.Tensor
) -> torch.Tensor:
    """``probes (n, m, h, w)`` times each placement's patch of the flat *canvas*."""
    patch = torch.view_as_real(canvas)[starts[:, None, None] + offsets][:, None]
    s = torch.view_as_real(probes)
    real = s[..., 0] * patch[..., 0] - s[..., 1] * patch[..., 1]
    imaginary = s[..., 0] * patch[..., 1] + s[..., 1] * patch[..., 0]
    return torch.view_as_complex(torch.stack((real, imaginary), dim=-1))


def _multiply_weights(spectra: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """``spectra (n, m, h, w)`` times the real ``weights (n, h, w)`` of each placement."""
    return torch.view_as_complex(
        torch.view_as_real(spectra) * weights[:, None, :, :, None]
    ).contiguous()


def _scatter_conjugate_products(
    probes: torch.Tensor,
    back: torch.Tensor,
    starts: torch.Tensor,
    offsets: torch.Tensor,
    real_out: torch.Tensor,
    imaginary_out: torch.Tensor,
) -> None:
    """``out[patch] += sum_k conj(probes_k) * back_k``, by atomic adds on real views."""
    s = torch.view_as_real(probes)
    c = torch.view_as_real(back)
    real = (s[..., 0] * c[..., 0] + s[..., 1] * c[..., 1]).sum(dim=1)
    imaginary = (s[..., 0] * c[..., 1] - s[..., 1] * c[..., 0]).sum(dim=1)
    indexes = (starts[:, None, None] + offsets).reshape(-1)
    real_out.index_put_((indexes,), real.reshape(-1), accumulate=True)
    imaginary_out.index_put_((indexes,), imaginary.reshape(-1), accumulate=True)


def _correct(
    raw: torch.Tensor, subtrahend: torch.Tensor | None, divisor: torch.Tensor | None
) -> torch.Tensor:
    """``(raw - background) / flat_field`` clipped at zero, as the detector corrections
    apply them: in double precision for double-precision patterns, else in single."""
    dtype = torch.float64 if raw.dtype == torch.float64 else torch.float32
    values = raw.to(dtype)

    if subtrahend is None and divisor is None:
        return values

    if subtrahend is not None:
        values = values - subtrahend.to(dtype)

    if divisor is not None:
        values = values / divisor.to(dtype)

    return values.clamp_min(0.0)


def _identity_weights(
    raw: torch.Tensor,
    subtrahend: torch.Tensor | None,
    divisor: torch.Tensor | None,
    good: torch.Tensor,
) -> torch.Tensor:
    return (_correct(raw, subtrahend, divisor) * good).to(torch.float32)


def _optimal_weights(
    raw: torch.Tensor,
    subtrahend: torch.Tensor | None,
    divisor: torch.Tensor | None,
    good: torch.Tensor,
    inverse_mean: torch.Tensor,
    floor: torch.Tensor,
) -> torch.Tensor:
    normalized = _correct(raw, subtrahend, divisor) * inverse_mean
    return ((1.0 - 1.0 / torch.maximum(normalized, floor)) * good).to(torch.float32)


def _threshold_weights(
    raw: torch.Tensor,
    subtrahend: torch.Tensor | None,
    divisor: torch.Tensor | None,
    good: torch.Tensor,
    mean: torch.Tensor,
    threshold: torch.Tensor,
) -> torch.Tensor:
    # In double precision, as the CPU compares, so counts tied at the cut fall alike.
    normalized = _correct(raw, subtrahend, divisor).to(torch.float64) / mean
    return (normalized > threshold).to(torch.float32) * good


def _statistics(
    raw: torch.Tensor,
    subtrahend: torch.Tensor | None,
    divisor: torch.Tensor | None,
    good: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The sum over the good pixels, the per-pixel sum and the measured power, in double."""
    values = _correct(raw, subtrahend, divisor)
    return (
        (values * good).sum(dtype=torch.float64),
        values.sum(dim=0, dtype=torch.float64),
        (values.clamp_min(0.0) * good).sum(dtype=torch.float64),
    )


def _fit_sums(
    spectra: torch.Tensor,
    raw: torch.Tensor,
    subtrahend: torch.Tensor | None,
    divisor: torch.Tensor | None,
    good: torch.Tensor,
    normalization: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``sum a m`` and ``sum a^2`` over the good pixels, in double, for the predicted
    amplitudes ``a`` of *spectra* and the measured ``m`` of *raw*."""
    f = torch.view_as_real(spectra)
    predicted = ((f[..., 0] * f[..., 0] + f[..., 1] * f[..., 1]).sum(dim=1) * normalization).sqrt()
    predicted = predicted * good
    measured = _correct(raw, subtrahend, divisor).clamp_min(0.0).sqrt().to(torch.float32) * good
    return (predicted * measured).sum(dtype=torch.float64), (predicted * predicted).sum(
        dtype=torch.float64
    )


def _predicted_intensities(spectra: torch.Tensor, normalization: torch.Tensor) -> torch.Tensor:
    """``sum_k |spectra_k|^2`` per placement, normalized."""
    f = torch.view_as_real(spectra)
    return (f[..., 0] * f[..., 0] + f[..., 1] * f[..., 1]).sum(dim=1) * normalization


def _scatter_intensities(
    probes: torch.Tensor, starts: torch.Tensor, offsets: torch.Tensor, out: torch.Tensor
) -> None:
    """``out[patch] += sum_k |probes_k|^2``, the summed illumination, by atomic adds."""
    power = torch.view_as_real(probes).square().sum(dim=(-1, 1))
    out.index_put_(
        ((starts[:, None, None] + offsets).reshape(-1),), power.reshape(-1), accumulate=True
    )


# Uncompiled, complex arithmetic is faster as itself than through real views, whose
# intermediates only a compiler fuses away, and index_add_ scatters by atomic adds where an
# uncompiled accumulating index_put_ sorts its indexes first, over twenty times slower.


def _shift_spectra_natively(
    spectra: torch.Tensor, ramp_y: torch.Tensor, ramp_x: torch.Tensor
) -> torch.Tensor:
    return spectra * ramp_y[:, None, :, None] * ramp_x[:, None, None, :]


def _multiply_natively(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return a * b


def _gather_multiply_natively(
    probes: torch.Tensor, canvas: torch.Tensor, starts: torch.Tensor, offsets: torch.Tensor
) -> torch.Tensor:
    return probes * canvas[starts[:, None, None] + offsets][:, None]


def _multiply_weights_natively(spectra: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    return spectra * weights[:, None]


def _scatter_conjugate_products_natively(
    probes: torch.Tensor,
    back: torch.Tensor,
    starts: torch.Tensor,
    offsets: torch.Tensor,
    real_out: torch.Tensor,
    imaginary_out: torch.Tensor,
) -> None:
    update = (torch.conj_physical(probes) * back).sum(dim=1)
    indexes = (starts[:, None, None] + offsets).reshape(-1)
    real_out.index_add_(0, indexes, update.real.reshape(-1))
    imaginary_out.index_add_(0, indexes, update.imag.reshape(-1))


def _scatter_intensities_natively(
    probes: torch.Tensor, starts: torch.Tensor, offsets: torch.Tensor, out: torch.Tensor
) -> None:
    power = torch.view_as_real(probes).square().sum(dim=(-1, 1))
    out.index_add_(0, (starts[:, None, None] + offsets).reshape(-1), power.reshape(-1))


_COMPILED: dict[tuple[Callable[..., Any], bool], Callable[..., Any]] = {}


def _kernel(function: Callable[..., Any], compile_mode: SpectralCompile) -> Callable[..., Any]:
    """*function* compiled once per process for the static or dynamic mode."""
    dynamic = compile_mode is SpectralCompile.DYNAMIC
    key = (function, dynamic)

    if key not in _COMPILED:
        _COMPILED[key] = torch.compile(function, dynamic=dynamic)

    return _COMPILED[key]


@dataclass(frozen=True)
class _Kernels:
    shift_spectra: Callable[..., torch.Tensor]
    multiply: Callable[..., torch.Tensor]
    gather_multiply: Callable[..., torch.Tensor]
    multiply_weights: Callable[..., torch.Tensor]
    scatter_conjugate_products: Callable[..., None]
    identity_weights: Callable[..., torch.Tensor]
    optimal_weights: Callable[..., torch.Tensor]
    threshold_weights: Callable[..., torch.Tensor]
    statistics: Callable[..., tuple[torch.Tensor, torch.Tensor, torch.Tensor]]
    fit_sums: Callable[..., tuple[torch.Tensor, torch.Tensor]]
    predicted_intensities: Callable[..., torch.Tensor]
    scatter_intensities: Callable[..., None]

    @classmethod
    def create(cls, compile_mode: SpectralCompile) -> _Kernels:
        if compile_mode is SpectralCompile.EAGER:
            return cls(
                shift_spectra=_shift_spectra_natively,
                multiply=_multiply_natively,
                gather_multiply=_gather_multiply_natively,
                multiply_weights=_multiply_weights_natively,
                scatter_conjugate_products=_scatter_conjugate_products_natively,
                identity_weights=_identity_weights,
                optimal_weights=_optimal_weights,
                threshold_weights=_threshold_weights,
                statistics=_statistics,
                fit_sums=_fit_sums,
                predicted_intensities=_predicted_intensities,
                scatter_intensities=_scatter_intensities_natively,
            )

        import torch._dynamo

        # Each kernel specializes per chunk and canvas shape; past the default limit of
        # eight, compilation silently falls back to eager kernels.
        limit = torch._dynamo.config.recompile_limit
        torch._dynamo.config.recompile_limit = max(limit, 64)

        return cls(
            shift_spectra=_kernel(_shift_spectra, compile_mode),
            multiply=_kernel(_multiply, compile_mode),
            gather_multiply=_kernel(_gather_multiply, compile_mode),
            multiply_weights=_kernel(_multiply_weights, compile_mode),
            scatter_conjugate_products=_kernel(_scatter_conjugate_products, compile_mode),
            identity_weights=_kernel(_identity_weights, compile_mode),
            optimal_weights=_kernel(_optimal_weights, compile_mode),
            threshold_weights=_kernel(_threshold_weights, compile_mode),
            statistics=_kernel(_statistics, compile_mode),
            fit_sums=_kernel(_fit_sums, compile_mode),
            predicted_intensities=_kernel(_predicted_intensities, compile_mode),
            scatter_intensities=_kernel(_scatter_intensities, compile_mode),
        )


# ---------------------------------------------------------------------------------------
# The problem on the device
# ---------------------------------------------------------------------------------------


def _select_device() -> torch.device:
    """CUDA when PyTorch sees a GPU, else the CPU; the spawner's visibility mask decides."""
    if torch.cuda.is_available():
        device = torch.device('cuda')
        logger.info(f'Refining on {torch.cuda.get_device_name(device)}.')
    else:
        device = torch.device('cpu')
        logger.info('No GPU is visible; refining on the CPU.')

    return device


def _to_detector_grid(
    array: numpy.typing.NDArray[Any], *, fft_order: bool
) -> numpy.typing.NDArray[Any]:
    return numpy.fft.ifftshift(array, axes=(-2, -1)) if fft_order else array


def _device_dtype(dtype: numpy.dtype[Any]) -> torch.dtype:
    """What a pattern of *dtype* is kept as: integers as they are where PyTorch can hold
    them, double precision as it is, since the detector corrections keep it, and everything
    else in single precision."""
    if dtype == numpy.float64:
        return torch.float64

    if numpy.issubdtype(dtype, numpy.integer):
        try:
            return torch.from_numpy(numpy.zeros(1, dtype=dtype)).dtype
        except TypeError:
            pass

    return torch.float32


def _quantile(values: torch.Tensor, probability: float) -> float:
    """numpy's ``linear`` quantile of a flat tensor, from two order statistics."""
    count = values.numel()
    position = (count - 1) * probability
    lower = math.floor(position)
    upper = min(lower + 1, count - 1)
    low = float(torch.kthvalue(values, lower + 1).values)
    high = float(torch.kthvalue(values, upper + 1).values) if upper != lower else low
    return low + (high - low) * (position - lower)


class _DeviceProblem:
    """The patterns, detector maps, probe and placements on the device, and the passes over them."""

    def __init__(
        self,
        input_: ReconstructInput,
        forward_model: ForwardModel,
        options: SpectralRefinementOptions,
        *,
        device: torch.device,
        kernels: _Kernels,
    ) -> None:
        patterns = input_.diffraction_patterns
        num_patterns = patterns.shape[0]
        height_px, width_px = patterns.shape[-2:]
        geometry = input_.product.object_.get_geometry()
        self._kernels = kernels
        self._device = device
        self._options = options
        self._forward_model = forward_model
        self._canvas_shape = (geometry.height_px, geometry.width_px)
        self._chunks = split_into_chunks(num_patterns, options.max_patterns_per_chunk)

        forward = forward_model.forward
        self._is_fourier = isinstance(forward, FresnelTransformPropagator)
        uses_checkerboard = self._is_fourier and height_px % 2 == 0 and width_px % 2 == 0
        # For an odd extent the weights cannot stay in detector order, so the patterns and
        # maps are put in FFT order once, where the transform's spectra already are.
        self._fft_order = self._is_fourier and not uses_checkerboard

        dtype = _device_dtype(patterns.dtype)
        self._patterns = torch.empty(
            (num_patterns, height_px, width_px), dtype=dtype, device=device
        )

        for chunk in self._chunks:
            block = _to_detector_grid(numpy.array(patterns[chunk]), fft_order=self._fft_order)

            if dtype == torch.float32:
                block = block.astype(numpy.float32)

            self._patterns[chunk] = torch.from_numpy(block).to(device)

        subtrahend = forward_model.corrections.get_background_subtrahend()
        divisor = forward_model.corrections.get_flat_field_divisor()
        # In double, so the kernels round them to each pattern's precision as the
        # corrections do.
        self._subtrahend = (
            None if subtrahend is None else self._real_map(subtrahend, dtype=numpy.float64)
        )
        self._divisor = None if divisor is None else self._real_map(divisor, dtype=numpy.float64)
        self._good = self._real_map(forward_model.good_pixels, dtype=numpy.float32)

        ensemble = input_.product.probes
        self._mode_spectra = self._complex(numpy.fft.fft2(ensemble.get_array()[0]))[None]
        opr_weights = ensemble.get_opr_weights_or_none()
        self._opr_weights = (
            None
            if opr_weights is None
            else torch.from_numpy(opr_weights.astype(numpy.float32)).to(device)
        )
        self._basis_spectra = (
            None if opr_weights is None else self._complex(numpy.fft.fft2(ensemble.get_opr_basis()))
        )

        self._phase: torch.Tensor | None = None
        self._transfer_function: torch.Tensor | None = None
        self._adjoint_transfer_function: torch.Tensor | None = None

        if isinstance(forward, FresnelTransformPropagator):
            phase = forward.get_input_plane_phase()

            if uses_checkerboard:
                rows, columns = numpy.indices(phase.shape)
                phase = phase * numpy.where((rows + columns) % 2 == 0, 1.0, -1.0)

            self._phase = self._complex(phase)
            self._normalization = torch.tensor(1.0 / (height_px * width_px), device=device)
        elif isinstance(forward, AngularSpectrumPropagator):
            self._transfer_function = self._complex(forward.get_transfer_function())
            # Materialized: the kernels view it as real, which a lazy conjugate refuses.
            self._adjoint_transfer_function = self._transfer_function.conj().resolve_conj()
            self._normalization = torch.tensor(1.0, device=device)
        else:
            raise ValueError(f'No device propagation for {type(forward).__name__}!')

        bounds = forward_model.bounds
        canvas_width_px = geometry.width_px
        self._starts = torch.tensor(
            [b.y_slice.start * canvas_width_px + b.x_slice.start for b in bounds],
            dtype=torch.int64,
            device=device,
        )
        self._dx = torch.tensor([b.dx for b in bounds], dtype=torch.float64, device=device)
        self._dy = torch.tensor([b.dy for b in bounds], dtype=torch.float64, device=device)
        self._offsets = (
            torch.arange(height_px, device=device)[:, None] * canvas_width_px
            + torch.arange(width_px, device=device)[None, :]
        )
        self._fy = torch.from_numpy(numpy.fft.fftfreq(height_px)).to(device)
        self._fx = torch.from_numpy(numpy.fft.fftfreq(width_px)).to(device)

        self._measure_data(input_)

        if options.modulus is SpectralModulus.REFERENCE:
            self._measure_reference()

    def compute_illumination(self) -> RealArrayType:
        """The summed probe intensity on the canvas, as
        :func:`~ptychodus.api.patch.accumulate_probe_intensity_on` sums it."""
        illumination = torch.zeros(
            math.prod(self._canvas_shape), dtype=torch.float32, device=self._device
        )

        for chunk in self._chunks:
            self._kernels.scatter_intensities(
                self.place_probes(chunk), self._starts[chunk], self._offsets, illumination
            )

        return illumination.reshape(self._canvas_shape).cpu().numpy().astype(numpy.float64)

    def attach(self, setup: SpectralSetup) -> None:
        """Take the support, the shift, the start and its modulus from *setup*."""
        self._setup = setup
        self._support = torch.from_numpy(setup.support).to(self._device)
        self._start_modulus = (
            None
            if setup.start_modulus is None
            else torch.from_numpy(setup.start_modulus.astype(numpy.float32)).to(self._device)
        )

    def _real_map(self, array: numpy.typing.NDArray[Any], *, dtype: type[Any]) -> torch.Tensor:
        shifted = _to_detector_grid(numpy.asarray(array, dtype=dtype), fft_order=self._fft_order)
        return torch.from_numpy(numpy.ascontiguousarray(shifted)).to(self._device)

    def _complex(self, array: Any) -> torch.Tensor:
        return torch.from_numpy(numpy.ascontiguousarray(array, dtype=numpy.complex64)).to(
            self._device
        )

    # -- the measured data --------------------------------------------------------------

    def _measure_data(self, input_: ReconstructInput) -> None:
        kernels = self._kernels
        good_sum = torch.zeros((), dtype=torch.float64, device=self._device)
        pattern_sum = torch.zeros(
            self._patterns.shape[-2:], dtype=torch.float64, device=self._device
        )
        data_power = torch.zeros((), dtype=torch.float64, device=self._device)

        for chunk in self._chunks:
            chunk_sum, chunk_pattern_sum, chunk_power = kernels.statistics(
                self._patterns[chunk], self._subtrahend, self._divisor, self._good
            )
            good_sum += chunk_sum
            pattern_sum += chunk_pattern_sum
            data_power += chunk_power

        num_patterns = self._patterns.shape[0]
        num_good = int(self._forward_model.good_pixels.sum())
        mean = float(good_sum) / (num_patterns * num_good) if num_good > 0 else 0.0
        threshold = 0.0

        if self._options.preprocessing is SpectralPreprocessing.THRESHOLD:
            # The cut on the host, by the CPU's own measurement, so the comparison of counts
            # tied at it falls exactly as the CPU's.
            forward_model = self._forward_model
            scale = measure_intensity_scale(
                (
                    measure_corrected_intensities(
                        chunk,
                        patterns=input_.diffraction_patterns,
                        pattern_rows=numpy.arange(num_patterns),
                        corrections=forward_model.corrections,
                    )
                    for chunk in self._chunks
                ),
                forward_model.good_pixels,
                threshold_fraction=self._options.threshold_fraction,
            )
            mean, threshold = scale.mean, scale.threshold

        if not mean > 0.0:
            raise ValueError('The diffraction patterns hold no signal on their good pixels!')

        mean_pattern = (pattern_sum / num_patterns).cpu().numpy()
        self.mean_pattern = (
            numpy.fft.fftshift(mean_pattern, axes=(-2, -1)) if self._fft_order else mean_pattern
        )
        self._data_power = float(data_power)
        self._data_mean = mean
        self._data_threshold = threshold

    def _measure_reference(self) -> None:
        """The mean and the cut of the empty object's patterns ``sum_k |D P_jk|^2``."""
        good_sum = torch.zeros((), dtype=torch.float64, device=self._device)
        is_threshold = self._options.preprocessing is SpectralPreprocessing.THRESHOLD
        good_values: list[torch.Tensor] = []
        good = self._good > 0

        for chunk in self._chunks:
            predicted = self._predict_empty(chunk, self.place_probes(chunk))
            good_sum += (predicted * self._good).sum(dtype=torch.float64)

            if is_threshold:
                good_values.append(predicted[:, good].reshape(-1))

        num_good = int(self._forward_model.good_pixels.sum())
        mean = float(good_sum) / (self._patterns.shape[0] * num_good) if num_good > 0 else 0.0

        if not mean > 0.0:
            raise ValueError('The probe predicts no signal on the good pixels!')

        self._reference_mean = mean
        self._reference_threshold = (
            _quantile(torch.cat(good_values), 1.0 - self._options.threshold_fraction) / mean
            if is_threshold
            else 0.0
        )

    # -- the probes and the propagator --------------------------------------------------

    def place_probes(self, chunk: slice) -> torch.Tensor:
        """The probe modes shifted onto the placements of *chunk*, prepared for the
        propagation, ``(n, modes, h, w)``."""
        kernels = self._kernels
        spectra = self._mode_spectra

        if self._opr_weights is not None and self._basis_spectra is not None:
            weights = self._opr_weights[chunk]
            spectra = self._mode_spectra.repeat(weights.shape[0], 1, 1, 1)
            spectra[:, 0] = torch.einsum(
                'nc,chw->nhw', weights.to(torch.complex64), self._basis_spectra
            )

        # The phase ramps in double, as the CPU's Fourier shift takes them.
        ramp_y = torch.polar(
            torch.ones_like(self._dy[chunk])[:, None].expand(-1, self._fy.numel()),
            -TWO_PI * self._dy[chunk][:, None] * self._fy[None, :],
        ).to(torch.complex64)
        ramp_x = torch.polar(
            torch.ones_like(self._dx[chunk])[:, None].expand(-1, self._fx.numel()),
            -TWO_PI * self._dx[chunk][:, None] * self._fx[None, :],
        ).to(torch.complex64)
        probes = torch.fft.ifft2(kernels.shift_spectra(spectra, ramp_y, ramp_x))

        if self._phase is not None:
            probes = kernels.multiply(probes, self._phase)

        return probes

    def _propagate(self, waves: torch.Tensor) -> torch.Tensor:
        spectra = torch.fft.fft2(waves)

        if self._transfer_function is None:
            return spectra

        return torch.fft.ifft2(self._kernels.multiply(spectra, self._transfer_function))

    def _propagate_back(self, waves: torch.Tensor) -> torch.Tensor:
        if self._adjoint_transfer_function is None:
            return torch.fft.ifft2(waves)

        return torch.fft.ifft2(
            self._kernels.multiply(torch.fft.fft2(waves), self._adjoint_transfer_function)
        )

    def _predict_empty(self, chunk: slice, probes: torch.Tensor) -> torch.Tensor:
        return self._kernels.predicted_intensities(self._propagate(probes), self._normalization)

    # -- the weights ----------------------------------------------------------------------

    def _weigh(
        self,
        raw: torch.Tensor,
        subtrahend: torch.Tensor | None,
        divisor: torch.Tensor | None,
        *,
        mean: float,
        threshold: float,
    ) -> torch.Tensor:
        kernels = self._kernels
        device = self._device

        match self._options.preprocessing:
            case SpectralPreprocessing.OPTIMAL:
                return kernels.optimal_weights(
                    raw,
                    subtrahend,
                    divisor,
                    self._good,
                    torch.tensor(1.0 / mean, device=device),
                    torch.tensor(1.0 / (1.0 + self._options.lower_bound), device=device),
                )
            case SpectralPreprocessing.THRESHOLD:
                return kernels.threshold_weights(
                    raw,
                    subtrahend,
                    divisor,
                    self._good,
                    torch.tensor(mean, dtype=torch.float64, device=device),
                    torch.tensor(threshold, dtype=torch.float64, device=device),
                )
            case SpectralPreprocessing.IDENTITY:
                return kernels.identity_weights(raw, subtrahend, divisor, self._good)

    def data_weights(self, chunk: slice, probes: torch.Tensor) -> torch.Tensor:
        return self._weigh(
            self._patterns[chunk],
            self._subtrahend,
            self._divisor,
            mean=self._data_mean,
            threshold=self._data_threshold,
        )

    def reference_weights(self, chunk: slice, probes: torch.Tensor) -> torch.Tensor:
        return self._weigh(
            self._predict_empty(chunk, probes),
            None,
            None,
            mean=self._reference_mean,
            threshold=self._reference_threshold,
        )

    # -- the passes -------------------------------------------------------------------------

    def step(
        self, vector: torch.Tensor, weigh: Callable[[slice, torch.Tensor], torch.Tensor]
    ) -> torch.Tensor:
        """One power step ``(Z + sigma I) v / ||.||`` of the flat canvas *vector*."""
        kernels = self._kernels
        real = torch.zeros(vector.numel(), dtype=torch.float32, device=self._device)
        imaginary = torch.zeros_like(real)

        for chunk in self._chunks:
            probes = self.place_probes(chunk)
            starts = self._starts[chunk]
            exit_waves = kernels.gather_multiply(probes, vector, starts, self._offsets)
            weighted = kernels.multiply_weights(self._propagate(exit_waves), weigh(chunk, probes))
            back = self._propagate_back(weighted)
            kernels.scatter_conjugate_products(probes, back, starts, self._offsets, real, imaginary)

        product = torch.complex(real, imaginary) + self._setup.shift * vector
        return product / _norm(product)

    def start_vector(self) -> torch.Tensor:
        start = torch.from_numpy(self._setup.start.astype(numpy.complex64)).to(self._device)
        return start / _norm(start)

    def reference_start_vector(self) -> torch.Tensor:
        support = self._support.reshape(-1).to(torch.complex64)
        return support / _norm(support)

    def finalize(self, vector: torch.Tensor, reference_vector: torch.Tensor | None) -> torch.Tensor:
        """The canvas the CPU refinement returns for *vector*, flattened: its modulus
        replaced or divided as configured, rotated real and positive over the support, unit
        mean modulus there and one beyond it."""
        support = self._support
        estimate = vector.reshape(self._canvas_shape)

        if self._start_modulus is not None:
            estimate = torch.polar(self._start_modulus, torch.angle(estimate))
        elif reference_vector is not None:
            reference_modulus = reference_vector.reshape(self._canvas_shape).abs()
            floor = self._options.reference_floor * reference_modulus[support].max()
            estimate = estimate / torch.maximum(reference_modulus, floor)

        supported_sum = complex(estimate[support].to(torch.complex128).sum())

        if abs(supported_sum) > 0.0:
            estimate = estimate * (abs(supported_sum) / supported_sum)

        mean_modulus = float(estimate[support].abs().to(torch.float64).mean())

        if not mean_modulus > 0.0:
            raise ValueError('The spectral estimate vanishes on the illuminated region!')

        finalized = torch.where(support, estimate / mean_modulus, torch.ones_like(estimate))
        return finalized.reshape(-1)

    def fit(self, estimate: torch.Tensor) -> AmplitudeFit:
        """The amplitude fit of the flat canvas *estimate*, as
        :func:`~ptychodus.api.forward_model.measure_amplitude_fit` measures it."""
        kernels = self._kernels
        cross = torch.zeros((), dtype=torch.float64, device=self._device)
        model_power = torch.zeros_like(cross)

        for chunk in self._chunks:
            probes = self.place_probes(chunk)
            exit_waves = kernels.gather_multiply(
                probes, estimate, self._starts[chunk], self._offsets
            )
            chunk_cross, chunk_model_power = kernels.fit_sums(
                self._propagate(exit_waves),
                self._patterns[chunk],
                self._subtrahend,
                self._divisor,
                self._good,
                self._normalization,
            )
            cross += chunk_cross
            model_power += chunk_model_power

        cross_value = float(cross)
        model_value = float(model_power)

        if not (model_value > 0.0 and self._data_power > 0.0):
            return AmplitudeFit(residual=math.inf, scale=math.nan)

        return AmplitudeFit(
            residual=max(1.0 - cross_value * cross_value / (model_value * self._data_power), 0.0),
            scale=cross_value / model_value,
        )

    def to_product(
        self, input_: ReconstructInput, estimate: torch.Tensor, losses: list[LossValue]
    ) -> Product:
        product = input_.product
        object_ = product.object_
        array = estimate.reshape(self._canvas_shape).cpu().numpy().astype(numpy.complex128)
        return Product(
            metadata=product.metadata,
            probe_positions=product.probe_positions,
            probes=product.probes,
            object_=Object(
                array=array[numpy.newaxis],
                pixel_geometry=object_.get_pixel_geometry(),
                center=object_.get_center(),
                layer_spacing_m=object_.layer_spacing_m,
            ),
            losses=list(losses),
        )


def _norm(vector: torch.Tensor) -> torch.Tensor:
    """The Euclidean norm of a complex vector, accumulated in double, as a float32 scalar."""
    real = torch.view_as_real(vector).to(torch.float64)
    return real.square().sum().sqrt().to(torch.float32)


# ---------------------------------------------------------------------------------------
# The refinement
# ---------------------------------------------------------------------------------------


def refine(
    input_: ReconstructInput,
    forward_model: ForwardModel,
    prepare: Callable[..., SpectralSetup],
    options: SpectralRefinementOptions,
) -> Iterator[ReconstructOutput]:
    """Take the power steps on the device, yielding each step's fit-scaled product.

    *prepare* completes the host setup given the illumination the device sums, so the
    one per-position pass over the probe runs here.
    """
    began_s = time.perf_counter()
    device = _select_device()
    compile_mode = options.compile

    if device.type != 'cuda' and compile_mode is not SpectralCompile.EAGER:
        logger.info('The CPU runs eager kernels; not compiling.')
        compile_mode = SpectralCompile.EAGER

    problem = _DeviceProblem(
        input_, forward_model, options, device=device, kernels=_Kernels.create(compile_mode)
    )
    setup = prepare(illumination=problem.compute_illumination())
    problem.attach(setup)
    warn_if_probe_inconsistent(
        compute_probe_consistency(
            problem.mean_pattern, setup.predicted_probe_intensity, forward_model.good_pixels
        ),
        minimum=options.min_probe_consistency,
        logger=logger,
    )
    logger.info(f'Spectral refinement set up in {time.perf_counter() - began_s:.3g} s.')

    vector = problem.start_vector()
    reference_vector = (
        problem.reference_start_vector() if options.modulus is SpectralModulus.REFERENCE else None
    )
    num_iterations = options.num_iterations
    losses: list[LossValue] = []
    residuals: list[float] = []
    best_iteration = 0
    best_residual = math.inf

    for iteration in range(1, num_iterations + 1):
        step_began_s = time.perf_counter()
        vector = problem.step(vector, problem.data_weights)

        if reference_vector is not None:
            reference_vector = problem.step(reference_vector, problem.reference_weights)

        estimate = problem.finalize(vector, reference_vector)
        fit = problem.fit(estimate)
        residuals.append(fit.residual)

        if options.stop_when_residual_rises and iteration > 1 and not fit.residual < best_residual:
            break

        if not math.isfinite(fit.scale):
            raise ValueError('The refined object predicts no signal to fit a scale to!')

        best_iteration, best_residual = iteration, fit.residual
        losses.append(LossValue(epoch=iteration, value=fit.residual))
        logger.debug(f'Step {iteration}: residual {fit.residual:.4g}, scale {fit.scale:.4g}.')
        logger.info(
            f'Spectral step {iteration} of {num_iterations} took'
            f' {time.perf_counter() - step_began_s:.3g} s.'
        )
        yield ReconstructOutput(
            product=problem.to_product(input_, estimate * fit.scale, losses),
            progress=iteration,
            progress_goal=num_iterations,
        )

    if options.stop_when_residual_rises:
        logger.debug(f'Spectral amplitude residuals {residuals}.')
        logger.info(
            f'Spectral refinement stopped after {best_iteration} of {num_iterations}'
            f' iterations at amplitude residual {best_residual:.4g}.'
        )
