import { api, type ExitWavePropagation, type ProductRead } from '../api.js';
import { createDownloadBar } from '../components/download_bar.js';
import { createTable } from '../components/table.js';
import { buildPageLayout, infoLabel } from '../layout.js';
import { findLinked, showLink } from '../routes.js';
import {
  MISSING,
  fmt,
  fmtBytes,
  ingestRowState,
  infoText,
  scale,
  runBadge,
  sumBytes,
  withRunBadge,
} from '../format.js';

export async function mountProduct(root: HTMLElement, uuid: string | null): Promise<void> {
  const { page, left, right, setActiveTab } = buildPageLayout('product');
  root.replaceChildren(page);

  const detail = document.createElement('div');
  detail.className = 'detail-panel';
  right.replaceChildren(detail);
  showEmpty(detail);

  let items: ProductRead[] = [];
  let total = 0;
  try {
    const listing = await api.listProduct();
    items = listing.items;
    total = listing.total;
  } catch (err) {
    left.replaceChildren(errorBlock(err as Error));
    return;
  }

  const found = await findLinked(items, uuid, api.getProduct);
  items = found.items;
  if (found.error !== null) detail.replaceChildren(errorBlock(found.error));

  if (items.length === 0) {
    left.replaceChildren(emptyBlock('No products in the storage root.'));
    return;
  }

  const select = (row: ProductRead): void => {
    setActiveTab('right');
    showDetail(detail, row);
    showLink('product', row.uuid);
  };

  const table = createTable<ProductRead>(
    [
      { header: 'Name', render: (p) => withRunBadge(p.name ?? p.uuid.slice(0, 8), p) },
      { header: 'Diffraction\nDataset', render: datasetName },
      {
        header: 'Detector-Object\nDistance [m]',
        render: (p) => fmt(p.detector_distance_m),
        sortKey: (p) => p.detector_distance_m,
        numeric: true,
      },
      {
        header: 'Photon Energy\n[keV]',
        render: (p) => fmt(scale(p.photon_energy_eV, 1e-3)),
        sortKey: (p) => p.photon_energy_eV,
        numeric: true,
      },
      {
        header: 'Probe Photon\nCount',
        render: (p) => fmt(p.probe_photon_count),
        sortKey: (p) => p.probe_photon_count,
        numeric: true,
      },
      {
        header: 'Exit Wave\nPropagation',
        render: (p) => propagationText(p.exit_wave_propagation),
      },
      {
        header: 'Pixel Width\n[nm]',
        render: (p) => fmt(scale(p.object_pixel_width_m, 1e9)),
        sortKey: (p) => p.object_pixel_width_m,
        numeric: true,
      },
      {
        header: 'Pixel Height\n[nm]',
        render: (p) => fmt(scale(p.object_pixel_height_m, 1e9)),
        sortKey: (p) => p.object_pixel_height_m,
        numeric: true,
      },
      {
        header: 'Size',
        render: (p) => fmtBytes(totalBytes(p)),
        sortKey: (p) => totalBytes(p),
        numeric: true,
      },
    ],
    select,
    { rowState: ingestRowState }
  );
  left.replaceChildren(table.el, infoLabel(infoText('Products', total, items.map(totalBytes))));
  table.setRows(items);

  if (found.linked !== null) {
    table.setSelected(items.indexOf(found.linked));
    select(found.linked);
  }
}

/** The run badge with its reason and command, or the missing mark for imported data. */
function runDetail(p: ProductRead): string {
  if (p.run === null) return MISSING;
  const badge = runBadge(p) || p.run.state;
  const reason = p.run.reason === null ? '' : ` (${p.run.reason})`;
  return `${badge}${reason} — ${p.run.command}`;
}

function showEmpty(host: HTMLElement): void {
  host.replaceChildren(emptyBlock('Select a product row.'));
}

function showDetail(host: HTMLElement, p: ProductRead): void {
  host.replaceChildren();
  host.appendChild(createDownloadBar(api.productFileUrl(p.uuid), `${p.name ?? p.uuid}.h5`));

  const title = document.createElement('h2');
  title.textContent = p.name ?? p.uuid;
  host.appendChild(title);

  const dl = document.createElement('dl');
  dl.className = 'detail-list';
  // In the order and with the labels of the GUI's product property table.
  const rows: [string, string][] = [
    ['UUID', p.uuid],
    ['State', p.ingest_state],
    ['Run', runDetail(p)],
    ['Photon Wavelength [nm]', fmt(scale(p.photon_wavelength_m, 1e9))],
    ['Probe Wavenumber [1/nm]', fmt(scale(p.probe_wavenumber_per_m, 1e-9))],
    ['Probe Angular Wavenumber [rad/nm]', fmt(scale(p.probe_angular_wavenumber_rad_per_m, 1e-9))],
    ['Probe Photon Flux [ph/s]', fmt(p.probe_photon_flux_per_s)],
    ['Probe Power [W]', fmt(p.probe_power_W)],
    ['Object Plane Pixel Width [nm]', fmt(scale(p.object_plane_pixel_width_m, 1e9))],
    ['Object Plane Pixel Height [nm]', fmt(scale(p.object_plane_pixel_height_m, 1e9))],
    ['Exposure Time [s]', fmt(p.exposure_time_s)],
    ['I0 Calibration [photons/count]', fmt(p.i0_photons_per_count)],
    ['Mass Attenuation [m²/kg]', fmt(p.mass_attenuation_m2_per_kg)],
    ['Tomography Angle [deg]', fmt(p.tomography_angle_deg)],
    ['XMCD Tilt Angle [deg]', fmt(p.tilt_angle_deg)],
    ['Polarization', p.polarization ?? '(unset)'],
    ['Fresnel Number', fmt(p.fresnel_number)],
    ['Detector Numerical Aperture', fmt(p.detector_numerical_aperture)],
    ['Depth of Field [nm]', fmt(scale(p.depth_of_field_m, 1e9))],
    ['Magnification', fmt(p.magnification)],
    [
      'Object-Plane Propagation Distance [mm]',
      fmt(scale(p.object_plane_propagation_distance_m, 1e3)),
    ],
    ['Diffraction Dataset', datasetName(p)],
    ['Focus-Object Distance [mm]', fmt(scale(p.focus_object_distance_m, 1e3))],
    ['Exit Wave Propagation', propagationText(p.exit_wave_propagation)],
    ['Two Theta [deg]', fmt(p.two_theta_deg)],
    ['Detector Gamma [deg]', fmt(p.detector_gamma_deg)],
    ['Incidence Angle [deg]', fmt(p.incidence_angle_deg)],
    ['Scattering Geometry', scatteringText(p)],
  ];
  for (const [k, v] of rows) {
    const dt = document.createElement('dt');
    dt.textContent = k;
    const dd = document.createElement('dd');
    dd.textContent = v;
    dl.append(dt, dd);
  }
  host.appendChild(dl);

  if (p.comments) {
    const h3 = document.createElement('h3');
    h3.textContent = 'Comments';
    const pre = document.createElement('pre');
    pre.className = 'detail-comments';
    pre.textContent = p.comments;
    host.append(h3, pre);
  }
}

function errorBlock(err: Error): HTMLElement {
  const el = document.createElement('div');
  el.style.color = '#ff8080';
  el.style.padding = '1rem';
  el.textContent = err.message;
  return el;
}

function emptyBlock(msg: string): HTMLElement {
  const el = document.createElement('div');
  el.style.color = 'var(--fg-muted)';
  el.style.padding = '1rem';
  el.style.fontStyle = 'italic';
  el.textContent = msg;
  return el;
}

/** The diffraction dataset a product derives from, by name, as the GUI shows it. */
function datasetName(p: ProductRead): string {
  const edge = p.derived_from.find((e) => e.kind === 'diffraction');
  if (edge === undefined) return MISSING;
  return edge.label || edge.uuid.slice(0, 8);
}

// As the GUI editor's geometry row reads: the regime, then the propagation.
function scatteringText(p: ProductRead): string {
  if (p.scattering_regime === null) return MISSING;
  const regime = p.scattering_regime.charAt(0).toUpperCase() + p.scattering_regime.slice(1);
  return `${regime}, ${propagationText(p.exit_wave_propagation).toLowerCase()}`;
}

const PROPAGATION_LABELS: Record<ExitWavePropagation, string> = {
  fraunhofer: 'Fraunhofer (far field)',
  fresnel_transform: 'Fresnel transform',
  angular_spectrum: 'Angular spectrum (near field)',
};

function propagationText(propagation: ExitWavePropagation | null): string {
  if (propagation === null) return MISSING;
  return PROPAGATION_LABELS[propagation];
}

function totalBytes(p: ProductRead): number | null {
  return sumBytes([p.probe_nbytes, p.object_nbytes, p.probe_positions_nbytes]);
}
