from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import Any
import logging
import math
import threading

from ptychodus.api.diffraction import Polarization
from ptychodus.api.defocus import (
    AutofocusEstimate,
    ParallaxEstimate,
    estimate_defocus_by_autofocus,
    estimate_defocus_from_assembled_data,
)
from ptychodus.api.probe import OPRWeightPolicy
from ptychodus.api.propagate import ExitWavePropagation
from ptychodus.api.scattering.geometry import ScatteringGeometry
from ptychodus.api.product import (
    Product,
    ProductFileReader,
    ProductFileWriter,
    ProductMetadata,
)

from ..diffraction import AssembledDiffractionDataset
from ..file_types import FileTypeChooser
from ..plugins import PluginChooser
from ..task_manager import TaskManager
from .item import ProductRepositoryItem, ProductState
from .item_factory import ProductRepositoryItemFactory, resolve_product_name
from .monitor import ProductTaskMonitor
from .object.builder_factory import ObjectBuilderFactory
from .object.settings import ObjectSettings
from .object_repository import ObjectRepository
from .probe.builder_factory import ProbeBuilderFactory
from .probe.settings import ProbeSettings
from .probe_repository import ProbeRepository
from .repository import ProductRepository
from .probe_positions.builder_factory import ProbePositionsBuilderFactory
from .probe_positions.settings import ProbePositionsSettings
from .probe_positions_repository import ProbePositionsRepository
from .settings import ProductSettings

logger = logging.getLogger(__name__)


class ProbePositionsAPI:
    def __init__(
        self,
        settings: ProbePositionsSettings,
        repository: ProbePositionsRepository,
        builder_factory: ProbePositionsBuilderFactory,
    ) -> None:
        self._settings = settings
        self._repository = repository
        self._builder_factory = builder_factory
        self.file_readers = builder_factory.file_readers
        self.file_writers = builder_factory.file_writers

    def builder_names(self) -> Iterator[str]:
        return iter(self._builder_factory)

    def build_probe_positions(
        self, index: int, builder_name: str, builder_parameters: Mapping[str, Any] | None = None
    ) -> None:
        try:
            item = self._repository[index]
        except IndexError:
            logger.warning(f'Failed to access item {index}!')
            return

        try:
            builder = self._builder_factory.create(builder_name)
        except KeyError:
            logger.warning(f'Unknown probe positions source "{builder_name}"!')
            return

        if builder_parameters is not None:
            for parameter_name, parameter_value in builder_parameters.items():
                try:
                    parameter = builder.parameters()[parameter_name]
                except KeyError:
                    logger.warning(
                        f'Probe positions generator "{builder.get_name()}" does not have'
                        f' parameter "{parameter_name}"!'
                    )
                else:
                    parameter.set_value(parameter_value)

        item.set_builder(builder)

    def build_probe_positions_from_settings(self, index: int) -> None:
        try:
            item = self._repository[index]
        except IndexError:
            logger.warning(f'Failed to access item {index}!')
            return

        try:
            builder = self._builder_factory.create_from_settings()
        except KeyError:
            logger.warning('Unknown probe positions source in the settings!')
            return

        item.set_builder(builder)

    def open_probe_positions(
        self, index: int, file_path: Path, *, file_type: str | None = None
    ) -> None:
        builder = self._builder_factory.create_probe_positions_from_file(
            file_path,
            self._settings.file_type.get_value() if file_type is None else file_type,
        )

        try:
            item = self._repository[index]
        except IndexError:
            logger.warning(f'Failed to open probe positions {index}!')
        else:
            item.set_builder(builder)

    def copy_probe_positions(self, source_index: int, destination_index: int) -> None:
        logger.debug(f'Copying {source_index} -> {destination_index}')

        try:
            source_item = self._repository[source_index]
        except IndexError:
            logger.warning(f'Failed to access source probe positions {source_index} for copying!')
            return

        try:
            destination_item = self._repository[destination_index]
        except IndexError:
            logger.warning(
                f'Failed to access destination probe positions {destination_index} for copying!'
            )
            return

        destination_item.assign_item(source_item)

    def save_probe_positions(self, index: int, file_path: Path, file_type: str) -> None:
        try:
            item = self._repository[index]
        except IndexError:
            logger.warning(f'Failed to save probe positions {index}!')
        else:
            self._builder_factory.save_probe_positions(
                file_path, file_type, item.get_probe_positions()
            )


class ProbeAPI:
    def __init__(
        self,
        settings: ProbeSettings,
        repository: ProbeRepository,
        builder_factory: ProbeBuilderFactory,
    ) -> None:
        self._settings = settings
        self._repository = repository
        self._builder_factory = builder_factory
        self.file_readers = builder_factory.file_readers
        self.file_writers = builder_factory.file_writers

    def builder_names(self) -> Iterator[str]:
        return iter(self._builder_factory)

    def build_probe(
        self,
        index: int,
        builder_name: str,
        builder_parameters: Mapping[str, Any] | None = None,
    ) -> None:
        try:
            item = self._repository[index]
        except IndexError:
            logger.warning(f'Failed to access item {index}!')
            return

        dataset = self._repository.get_dataset(index)

        try:
            builder = self._builder_factory.create(
                builder_name, has_diffraction_data=dataset is not None
            )
        except (KeyError, RuntimeError) as exc:
            logger.warning(f'Cannot use probe source "{builder_name}": {exc}')
            return

        if builder_parameters is not None:
            for parameter_name, parameter_value in builder_parameters.items():
                try:
                    parameter = builder.parameters()[parameter_name]
                except KeyError:
                    logger.warning(
                        f'Probe generator "{builder.get_name()}" does not have'
                        f' parameter "{parameter_name}"!'
                    )
                else:
                    parameter.set_value(parameter_value)

        item.set_builder(builder)

    def build_probe_from_settings(self, index: int) -> None:
        try:
            item = self._repository[index]
        except IndexError:
            logger.warning(f'Failed to access item {index}!')
            return

        dataset = self._repository.get_dataset(index)

        try:
            builder = self._builder_factory.create_from_settings(
                has_diffraction_data=dataset is not None
            )
        except (KeyError, RuntimeError) as exc:
            logger.warning(f'Cannot use the probe source in the settings: {exc}')
            return

        item.set_builder(builder)

    def peek_opr_weights(
        self, file_path: Path, *, file_type: str | None = None
    ) -> tuple[int, int] | None:
        """Shape of the OPR weights in a probe file, or ``None`` when it carries none.

        Returns ``(number of weight rows, number of coherent modes)``. The row count is
        the number of probe positions the file was solved on, which is what a caller
        compares against this run before choosing how to ingest it.

        The file is read to answer this, and a read error propagates rather than being
        reported as an absence.
        """
        probes = self._builder_factory.read_probe_from_file(
            file_path,
            self._settings.file_type.get_value() if file_type is None else file_type,
        )
        weights = probes.get_opr_weights_or_none()

        if weights is None:
            return None

        return int(weights.shape[0]), int(weights.shape[1])

    def open_probe(
        self,
        index: int,
        file_path: Path,
        *,
        file_type: str | None = None,
        opr_weight_policy: OPRWeightPolicy | None = None,
    ) -> None:
        builder = self._builder_factory.create_probe_from_file(
            file_path,
            self._settings.file_type.get_value() if file_type is None else file_type,
            opr_weight_policy=opr_weight_policy,
        )

        try:
            item = self._repository[index]
        except IndexError:
            logger.warning(f'Failed to open probe {index}!')
        else:
            item.set_builder(builder)

    def copy_probe(self, source_index: int, destination_index: int) -> None:
        logger.debug(f'Copying {source_index} -> {destination_index}')

        try:
            source_item = self._repository[source_index]
        except IndexError:
            logger.warning(f'Failed to access source probe {source_index} for copying!')
            return

        try:
            destination_item = self._repository[destination_index]
        except IndexError:
            logger.warning(f'Failed to access destination probe {destination_index} for copying!')
            return

        destination_item.assign_item(source_item)

    def save_probe(self, index: int, file_path: Path, file_type: str) -> None:
        try:
            item = self._repository[index]
        except IndexError:
            logger.warning(f'Failed to save probe {index}!')
        else:
            self._builder_factory.save_probe(file_path, file_type, item.get_probes())


class ObjectAPI:
    def __init__(
        self,
        settings: ObjectSettings,
        repository: ObjectRepository,
        builder_factory: ObjectBuilderFactory,
    ) -> None:
        self._settings = settings
        self._repository = repository
        self._builder_factory = builder_factory
        self.file_readers = builder_factory.file_readers
        self.file_writers = builder_factory.file_writers

    def builder_names(self) -> Iterator[str]:
        return iter(self._builder_factory)

    def build_object(
        self,
        index: int,
        builder_name: str,
        builder_parameters: Mapping[str, Any] | None = None,
    ) -> None:
        try:
            item = self._repository[index]
        except IndexError:
            logger.warning(f'Failed to access item {index}!')
            return

        dataset = self._repository.get_dataset(index)

        try:
            builder = self._builder_factory.create(
                builder_name, has_diffraction_data=dataset is not None
            )
        except (KeyError, RuntimeError) as exc:
            logger.warning(f'Cannot use object source "{builder_name}": {exc}')
            return

        if builder_parameters is not None:
            for parameter_name, parameter_value in builder_parameters.items():
                try:
                    parameter = builder.parameters()[parameter_name]
                except KeyError:
                    logger.warning(
                        f'Object generator "{builder.get_name()}" does not have'
                        f' parameter "{parameter_name}"!'
                    )
                else:
                    parameter.set_value(parameter_value)

        item.set_builder(builder)

    def build_object_from_settings(self, index: int) -> None:
        try:
            item = self._repository[index]
        except IndexError:
            logger.warning(f'Failed to access item {index}!')
            return

        dataset = self._repository.get_dataset(index)

        try:
            builder = self._builder_factory.create_from_settings(
                has_diffraction_data=dataset is not None
            )
        except (KeyError, RuntimeError) as exc:
            logger.warning(f'Cannot use the object source in the settings: {exc}')
            return

        item.set_builder(builder)

    def open_object(self, index: int, file_path: Path, *, file_type: str | None = None) -> None:
        builder = self._builder_factory.create_object_from_file(
            file_path,
            self._settings.file_type.get_value() if file_type is None else file_type,
        )

        try:
            item = self._repository[index]
        except IndexError:
            logger.warning(f'Failed to open object {index}!')
        else:
            item.set_builder(builder)

    def copy_object(self, source_index: int, destination_index: int) -> None:
        logger.debug(f'Copying {source_index} -> {destination_index}')

        try:
            source_item = self._repository[source_index]
        except IndexError:
            logger.warning(f'Failed to access source object {source_index} for copying!')
            return

        try:
            destination_item = self._repository[destination_index]
        except IndexError:
            logger.warning(f'Failed to access destination object {destination_index} for copying!')
            return

        destination_item.assign_item(source_item)

    def save_object(self, index: int, file_path: Path, file_type: str) -> None:
        try:
            item = self._repository[index]
        except IndexError:
            logger.warning(f'Failed to save object {index}!')
        else:
            self._builder_factory.save_object(file_path, file_type, item.get_object())


class ProductAPI:
    def __init__(
        self,
        settings: ProductSettings,
        repository: ProductRepository,
        item_factory: ProductRepositoryItemFactory,
        file_reader_chooser: PluginChooser[ProductFileReader],
        file_writer_chooser: PluginChooser[ProductFileWriter],
        task_manager: TaskManager,
        task_monitor: ProductTaskMonitor,
    ) -> None:
        self._settings = settings
        self._repository = repository
        self._item_factory = item_factory
        self.file_readers = FileTypeChooser(file_reader_chooser)
        self.file_writers = FileTypeChooser(file_writer_chooser)
        self._task_manager = task_manager
        self._task_monitor = task_monitor
        self._queue_lock = threading.Lock()
        self._queued_total = 0
        self._queued_done = 0

    def get_task_monitor(self) -> ProductTaskMonitor:
        return self._task_monitor

    def _begin_queued_product(self) -> None:
        """Register one queued product, entering the monitor for the first of a burst."""
        with self._queue_lock:
            if self._queued_total == 0:
                self._queued_done = 0
                self._task_monitor.__enter__()

            self._queued_total += 1
            self._task_monitor.update_progress(self._queued_done, self._queued_total)

    def _end_queued_product(self) -> None:
        """Retire one queued product, leaving the monitor once the burst is drained."""
        with self._queue_lock:
            self._queued_done += 1
            self._task_monitor.update_progress(self._queued_done, self._queued_total)

            if self._queued_done >= self._queued_total:
                self._queued_total = 0
                self._queued_done = 0
                self._task_monitor.__exit__(None, None, None)

    def _insert_via_queue(
        self,
        dataset: AssembledDiffractionDataset | None,
        build: Callable[[], ProductRepositoryItem],
        *,
        block: bool,
        stub_name: str,
        estimate_defocus: bool,
    ) -> int:
        """If dataset is None or already loaded, run build() synchronously and insert.
        Otherwise, insert a pending stub, then enqueue construction to run after the
        dataset's load task finishes (via the shared FIFO background worker).

        With *estimate_defocus*, a product that states no focus has it measured where the
        settings ask; without, the product keeps the focus it was built with.
        """
        if dataset is None or not dataset.is_load_in_progress():
            item = build()
            index = self._repository.insert_product(item)

            if estimate_defocus:
                self._maybe_estimate_defocus(index, block=True)

            return index

        finished_event = dataset.get_last_load_finished_event()

        if block:
            if finished_event is not None:
                while not self._task_manager.is_stopping:
                    if finished_event.wait(timeout=TaskManager.WAIT_TIME_S):
                        break
            error = dataset.get_last_load_error()
            if error is not None:
                raise RuntimeError('Diffraction dataset failed to load') from error
            item = build()
            index = self._repository.insert_product(item)

            if estimate_defocus:
                self._maybe_estimate_defocus(index, block=True)

            return index

        stub = self._item_factory.create_pending_stub(name=stub_name)
        index = self._repository.insert_product(stub)

        # Mark the monitor busy from enqueue, not from when the background step runs:
        # a queued product spends nearly all its life waiting behind the dataset load,
        # and that is exactly the window in which Stop has to be reachable.
        self._begin_queued_product()

        def background_finalize() -> Callable[[], None]:
            stopping = self._task_monitor.is_stopping
            error = None if stopping else dataset.get_last_load_error()

            def foreground_finalize() -> None:
                try:
                    if stopping:
                        logger.info(f'Cancelling queued product {index}: stop requested.')
                        stub.set_state(ProductState.FAILED)
                        return

                    if error is not None:
                        logger.error(
                            f'Cancelling queued product {index} because dataset '
                            f'failed to load: {error!r}'
                        )
                        stub.set_state(ProductState.FAILED)
                        return

                    try:
                        real = build()
                    except Exception:
                        logger.exception(f'Queued product {index} construction failed')
                        stub.set_state(ProductState.FAILED)
                        return

                    stub.copy_contents_from(real)
                    stub.set_state(ProductState.READY)

                    if estimate_defocus:
                        self._maybe_estimate_defocus(index, block=False)
                finally:
                    self._end_queued_product()

            return foreground_finalize

        self._task_manager.put_background_task(background_finalize)
        return index

    def insert_new_product(
        self,
        name: str = '',
        *,
        comments: str = '',
        detector_distance_m: float | None = None,
        focus_object_distance_m: float | None = None,
        photon_energy_eV: float | None = None,  # noqa: N803
        probe_photon_count: float | None = None,
        exposure_time_s: float | None = None,
        mass_attenuation_m2_per_kg: float | None = None,
        tomography_angle_deg: float | None = None,
        tilt_angle_deg: float | None = None,
        polarization: Polarization | None = None,
        exit_wave_propagation: ExitWavePropagation | None = None,
        i0_photons_per_count: float | None = None,
        scattering_geometry: ScatteringGeometry | None = None,
        dataset: AssembledDiffractionDataset | None = None,
        block: bool = True,
    ) -> int:
        def build() -> ProductRepositoryItem:
            return self._item_factory.create_from_values(
                name=name,
                comments=comments,
                detector_distance_m=detector_distance_m,
                focus_object_distance_m=focus_object_distance_m,
                photon_energy_eV=photon_energy_eV,
                probe_photon_count=probe_photon_count,
                exposure_time_s=exposure_time_s,
                mass_attenuation_m2_per_kg=mass_attenuation_m2_per_kg,
                tomography_angle_deg=tomography_angle_deg,
                tilt_angle_deg=tilt_angle_deg,
                polarization=polarization,
                exit_wave_propagation=exit_wave_propagation,
                i0_photons_per_count=i0_photons_per_count,
                scattering_geometry=scattering_geometry,
                dataset=dataset,
            )

        return self._insert_via_queue(
            dataset,
            build,
            block=block,
            stub_name=resolve_product_name(name, dataset),
            estimate_defocus=True,
        )

    def insert_product(
        self,
        product: Product,
        *,
        name: str | None = None,
        dataset: AssembledDiffractionDataset | None = None,
        block: bool = True,
    ) -> int:
        """Insert a copy of product, optionally overriding the name it carries.

        Passing name here rather than renaming the inserted item keeps the repository from
        ever reserving the product's own name as a transient collision, which would push
        the intended name onto a counter suffix.
        """

        def build() -> ProductRepositoryItem:
            return self._item_factory.create_from_product(product, name=name, dataset=dataset)

        return self._insert_via_queue(
            dataset,
            build,
            block=block,
            stub_name=product.metadata.name if name is None else name,
            # A copy, a loaded file or a result keeps the focus it carries.
            estimate_defocus=False,
        )

    def insert_product_from_settings(
        self,
        *,
        dataset: AssembledDiffractionDataset | None = None,
        block: bool = True,
    ) -> int:
        def build() -> ProductRepositoryItem:
            return self._item_factory.create_from_settings(dataset=dataset)

        return self._insert_via_queue(
            dataset,
            build,
            block=block,
            stub_name=resolve_product_name('', dataset),
            estimate_defocus=True,
        )

    def get_item(self, product_index: int) -> ProductRepositoryItem:
        return self._repository[product_index]

    def estimate_defocus(
        self,
        product_index: int,
        *,
        block: bool = False,
        bin_size_px: int | None = None,
        minimum_significance: float | None = None,
        minimum_defocus_dof: float | None = None,
        autofocus: bool | None = None,
        on_finished: Callable[[ParallaxEstimate | None, AutofocusEstimate | None, bool], None]
        | None = None,
    ) -> None:
        """Measure the defocus from the patterns and set the product's focus position.

        One pass over the bound patterns, binned *bin_size_px* detector pixels a side and
        corrected for beam decay by I0, gives :func:`estimate_defocus_from_assembled_data`'s
        parallax estimate. When :meth:`ParallaxEstimate.is_resolved` holds for the
        thresholds, *autofocus* refines it by
        :func:`~ptychodus.api.defocus.estimate_defocus_by_autofocus` (which keeps
        it near focus), and the product's focus position is set to the negated defocus; a
        focus the product already stated is replaced, and a disagreement reported. Every
        threshold, and *autofocus*, defaults to the corresponding product setting.
        *on_finished* receives the parallax estimate (None when none could be made), the
        autofocus estimate (None when autofocus did not run or failed), and whether a
        defocus was applied. Unavailable under angular-spectrum (near-field) propagation.

        The work runs in the background unless *block*, which runs it inline so the focus
        position is set by the time this returns.
        """
        settings = self._settings
        bins = settings.parallax_bin_size_px.get_value() if bin_size_px is None else bin_size_px
        significance = (
            settings.parallax_min_significance.get_value()
            if minimum_significance is None
            else minimum_significance
        )
        defocus_dof = (
            settings.parallax_min_defocus_dof.get_value()
            if minimum_defocus_dof is None
            else minimum_defocus_dof
        )
        refine = (
            settings.refine_defocus_by_autofocus.get_value() if autofocus is None else autofocus
        )
        item = self._repository[product_index]
        dataset = item.get_dataset()
        metadata = item.get_metadata_item().get_metadata()

        def finish(
            estimate: ParallaxEstimate | None, refined: AutofocusEstimate | None, applied: bool
        ) -> None:
            if on_finished is not None:
                on_finished(estimate, refined, applied)

        if dataset is None:
            logger.warning('No diffraction data to estimate the defocus from.')
            finish(None, None, False)
            return

        if metadata.exit_wave_propagation.is_near_field:
            logger.warning('The defocus is not estimated from near-field data.')
            finish(None, None, False)
            return

        data = dataset.get_assembled_data()
        positions = item.get_probe_positions_item().get_probe_positions()
        geometry = item.get_geometry()
        object_geometry = geometry.get_object_geometry()
        probe_geometry = geometry.get_probe_geometry()

        def estimate_in_background() -> Callable[[], None]:
            estimate: ParallaxEstimate | None = None
            refined: AutofocusEstimate | None = None

            try:
                estimate = estimate_defocus_from_assembled_data(
                    data,
                    positions,
                    object_geometry,
                    probe_geometry,
                    photon_wavelength_m=metadata.photon_wavelength_m,
                    i0_photons_per_count=metadata.i0_photons_per_count,
                    bin_size_px=bins,
                )
            except Exception:
                logger.exception('Failed to estimate the defocus from the parallax!')

            resolved = estimate is not None and estimate.is_resolved(
                minimum_significance=significance,
                minimum_defocus_dof=defocus_dof,
            )

            if resolved and refine and estimate is not None:
                try:
                    refined = estimate_defocus_by_autofocus(
                        data,
                        positions,
                        object_geometry,
                        probe_geometry,
                        photon_wavelength_m=metadata.photon_wavelength_m,
                        detector_distance_m=metadata.detector_distance_m,
                        initial_defocus_m=estimate.defocus_distance_m,
                        depth_of_focus_m=estimate.depth_of_focus_m,
                    )
                except Exception:
                    logger.exception('Autofocus failed; keeping the parallax defocus.')

            def apply_in_foreground() -> None:
                if estimate is None:
                    logger.warning('The parallax gives no defocus estimate.')
                elif resolved:
                    defocus_m = estimate.defocus_distance_m
                    logger.info(
                        f'Parallax defocus {defocus_m * 1e3:.4g} '
                        f'+/- {estimate.standard_error_m * 1e3:.2g} mm.'
                    )

                    if refined is not None and not refined.kept_initial:
                        defocus_m = refined.defocus_distance_m
                        logger.info(f'Autofocus defocus {defocus_m * 1e3:.4g} mm.')

                    if refined is not None and refined.on_edge:
                        logger.warning(
                            'The autofocus minimum lies on its outermost candidate; the '
                            'defocus may lie further from the parallax estimate.'
                        )

                    logger.info('Setting the focus position.')
                    self._warn_if_defocus_disagrees(metadata, defocus_m)
                    item.get_metadata_item().focus_object_distance_m.set_value(-defocus_m)
                else:
                    logger.warning(
                        f'Parallax defocus {estimate.defocus_distance_m * 1e3:.4g} '
                        f'+/- {estimate.standard_error_m * 1e3:.2g} mm is not resolved; '
                        'leaving the focus position.'
                    )

                finish(estimate, refined, resolved)

            return apply_in_foreground

        if block:
            estimate_in_background()()
        else:
            self._task_manager.put_background_task(estimate_in_background)

    def _warn_if_defocus_disagrees(self, metadata: ProductMetadata, measured_m: float) -> None:
        """Report a measured defocus that contradicts the one the product already stated.

        A sign difference is a flipped or transposed detector, and a large one a mistyped
        focus; both are worth saying out loud, because the measurement replaces the stated
        value either way.
        """
        stated_m = metadata.defocus_distance_m

        if stated_m == 0.0:
            return

        rtol = self._settings.parallax_rtol.get_value()

        if math.copysign(1.0, measured_m) != math.copysign(1.0, stated_m) or abs(
            measured_m - stated_m
        ) > rtol * abs(stated_m):
            logger.warning(
                f'The data measure a defocus of {measured_m * 1e3:.4g} mm against the '
                f'{stated_m * 1e3:.4g} mm the product stated; replacing it.'
            )

    def _maybe_estimate_defocus(self, product_index: int, *, block: bool) -> None:
        """Measure the defocus of a newly created product, where the settings ask.

        Only while the product states no focus of its own: a stated one is a measurement
        or a design value the user supplied, and nothing about creating a product is a
        reason to overrule it.
        """
        if not self._settings.estimate_defocus_from_parallax.get_value():
            return

        item = self._repository[product_index]

        if item.get_dataset() is None:
            return

        metadata = item.get_metadata_item().get_metadata()

        if metadata.focus_object_distance_m != 0.0 or metadata.exit_wave_propagation.is_near_field:
            return

        self.estimate_defocus(product_index, block=block)

    def open_product(
        self,
        file_path: Path,
        *,
        file_type: str | None = None,
        dataset: AssembledDiffractionDataset | None = None,
        block: bool = True,
    ) -> int:
        if file_path.is_file():
            plugin = self.file_readers.select(file_type)
            logger.debug(f'Reading "{file_path}" as "{plugin.simple_name}"')

            try:
                product = plugin.strategy.read(file_path)
            except Exception as exc:
                raise RuntimeError(f'Failed to read "{file_path}"') from exc
            else:
                return self.insert_product(product, dataset=dataset, block=block)
        else:
            logger.warning(f'Refusing to create product with invalid file path "{file_path}"')

        return -1

    def rename_product(self, product_index: int, new_name: str) -> None:
        try:
            item = self._repository[product_index]
        except IndexError:
            logger.warning(f'Failed to access product {product_index} for renaming!')
            return

        item.set_name(new_name)

    def save_product(self, index: int, file_path: Path, *, file_type: str | None = None) -> None:
        try:
            item = self._repository[index]
        except IndexError:
            logger.warning(f'Failed to save product {index}!')
            return

        plugin = self.file_writers.select(file_type)
        logger.debug(f'Writing "{file_path}" as "{plugin.simple_name}"')
        plugin.strategy.write(file_path, item.get_product())
