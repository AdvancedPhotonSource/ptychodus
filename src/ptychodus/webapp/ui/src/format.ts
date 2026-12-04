/** Shared cell formatting, so every table renders a missing value the same way. */

import type { IngestState, RunRead } from './api.js';

export const MISSING = '—';

function isMissing(x: number | null | undefined): x is null | undefined {
  return x === null || x === undefined || !Number.isFinite(x);
}

/**
 * Python's `format(x, '.<precision>g')`, which the GUI applies to every derived
 * quantity: significant digits without trailing zeros, switching to an exponent with
 * at least two digits below 1e-4 or at 10**precision and above.
 */
export function formatG(x: number, precision = 4): string {
  if (x === 0) return '0';

  const [mantissa, exponentText] = x.toExponential(precision - 1).split('e');
  const exponent = Number(exponentText);

  if (exponent < -4 || exponent >= precision) {
    const digits = mantissa!.includes('.') ? mantissa!.replace(/\.?0+$/, '') : mantissa!;
    const sign = exponent < 0 ? '-' : '+';
    return `${digits}e${sign}${String(Math.abs(exponent)).padStart(2, '0')}`;
  }

  const fixed = x.toFixed(Math.max(0, precision - 1 - exponent));
  return fixed.includes('.') ? fixed.replace(/\.?0+$/, '') : fixed;
}

/**
 * Every digit of the shortest decimal that round-trips `x`, as
 * `ptychodus.api.constants.format_exact` renders a value the GUI lets you edit:
 * positional when 1e-4 <= |x| < 1e16, otherwise scientific with a signed exponent of at
 * least two digits, as in `1e-05`. A zero of either sign is `0`.
 */
export function formatExact(x: number): string {
  if (x === 0) return '0';
  if (!Number.isFinite(x)) return String(x);

  // With no argument, toExponential keeps the shortest digits that round-trip.
  const [mantissa, exponentText] = Math.abs(x).toExponential().split('e');
  const digits = mantissa!.replace('.', '');
  const exponent = Number(exponentText);
  const prefix = x < 0 ? '-' : '';

  if (exponent < -4 || exponent >= 16) {
    const sign = exponent < 0 ? '-' : '+';
    return `${prefix}${mantissa}e${sign}${String(Math.abs(exponent)).padStart(2, '0')}`;
  }

  // The decimal point falls after the leading digit's power of ten.
  const point = exponent + 1;
  if (point <= 0) return `${prefix}0.${'0'.repeat(-point)}${digits}`;
  if (point >= digits.length) return `${prefix}${digits}${'0'.repeat(point - digits.length)}`;
  return `${prefix}${digits.slice(0, point)}.${digits.slice(point)}`;
}

/**
 * The length units an automatic choice picks from, largest first, as
 * `ptychodus.api.constants.LengthUnit.from_meters` admits them: every SI-prefixed
 * member, the angstrom being chosen only explicitly.
 */
const LENGTH_UNITS: [number, string][] = [
  [1, 'm'],
  [1e-3, 'mm'],
  [1e-6, 'µm'],
  [1e-9, 'nm'],
  [1e-12, 'pm'],
];

/**
 * The largest unit that leaves `lengthM` a magnitude of at least one, as
 * `LengthUnit.from_meters` picks it: sign ignored, clamped at both ends, and meters for
 * zero and a non-finite length. Returns the unit's size in meters and its label.
 */
export function lengthUnitFromMeters(lengthM: number): [number, string] {
  const magnitude = Math.abs(lengthM);
  if (magnitude === 0 || !Number.isFinite(magnitude)) return LENGTH_UNITS[0]!;
  return LENGTH_UNITS.find(([size]) => magnitude >= size) ?? LENGTH_UNITS.at(-1)!;
}

/**
 * A derived quantity, as the GUI's `:.4g`. A precision of 6 matches a cell the
 * GUI hands Qt as a bare float, which Qt renders as `%g`.
 */
export function fmt(x: number | null | undefined, precision = 4): string {
  return isMissing(x) ? MISSING : formatG(x, precision);
}

/** A count the GUI shows exactly: pixels, patterns, bad pixels. */
export function fmtInt(x: number | null | undefined): string {
  return isMissing(x) ? MISSING : String(x);
}

/** A fixed number of decimals, as the GUI's `:.<digits>f`. */
export function fmtFixed(x: number | null | undefined, digits: number): string {
  return isMissing(x) ? MISSING : x.toFixed(digits);
}

export function scale(x: number | null | undefined, factor: number): number | null {
  return x === null || x === undefined ? null : x * factor;
}

export function shape(h: number | null, w: number | null): string {
  return h === null || w === null ? MISSING : `${h} × ${w}`;
}

/** Decimal byte units, as ptychodus.api.constants.ByteUnit renders them. */
const BYTE_UNITS: [number, string][] = [
  [0, 'B'],
  [3, 'kB'],
  [6, 'MB'],
  [9, 'GB'],
  [12, 'TB'],
  [15, 'PB'],
];

export function fmtBytes(n: number | null | undefined): string {
  if (isMissing(n)) return MISSING;

  let [power, label] = BYTE_UNITS[0]!;
  for (const [candidatePower, candidateLabel] of BYTE_UNITS) {
    if (n < 10 ** candidatePower) break;
    [power, label] = [candidatePower, candidateLabel];
  }

  return power === 0 ? `${n} ${label}` : `${(n / 10 ** power).toFixed(2)} ${label}`;
}

/** A fraction as a whole percentage, truncated as the GUI's `int(100 * x)` is. */
export function fmtPercent(x: number | null | undefined): string {
  return isMissing(x) ? MISSING : `${Math.trunc(100 * x)}%`;
}

/** Bytes per element of a numpy dtype name such as `uint16` or `complex64`. */
export function dtypeItemsize(dtype: string | null): number | null {
  if (dtype === null) return null;
  if (dtype === 'bool' || dtype === 'int8' || dtype === 'uint8') return 1;

  const bits = /(\d+)$/.exec(dtype);
  return bits === null ? null : Number(bits[1]) / 8;
}

/** Sum of the byte counts that are known, or null when none are. */
export function sumBytes(parts: (number | null | undefined)[]): number | null {
  const known = parts.filter((n): n is number => n !== null && n !== undefined);
  return known.length === 0 ? null : known.reduce((a, b) => a + b, 0);
}

/** A repository's totals, as the GUI's info label reads, e.g. "Products: 3 [1.20 GB]". */
export function infoText(noun: string, count: number, nbytes: (number | null)[]): string {
  return `${noun}: ${count} [${fmtBytes(sumBytes(nbytes) ?? 0)}]`;
}

/** How a row reads when its files are not, or not yet, usable. */
export interface RowState {
  className: 'row-pending' | 'row-failed';
  title: string;
}

/**
 * The GUI greys a failed item out and italicises one still loading; the webapp's
 * counterparts are a manifest that failed to ingest and one not yet ingested.
 */
export function ingestRowState(row: {
  ingest_state: IngestState;
  error_message: string | null;
}): RowState | null {
  switch (row.ingest_state) {
    case 'VALID':
      return null;
    case 'DISCOVERED':
      return { className: 'row-pending', title: 'Not yet ingested' };
    case 'AWAITING_DATA':
      return { className: 'row-pending', title: 'Running; no result yet' };
    default:
      return { className: 'row-failed', title: row.error_message ?? row.ingest_state };
  }
}

/**
 * A run that has not succeeded, as its badge reads: "running · 120/300", "running ·
 * waiting for first result", "cancelled" or "failed". Empty for a succeeded run and for
 * imported data, which has none.
 */
export function runBadge(row: { run: RunRead | null; ingest_state: IngestState }): string {
  const run = row.run;
  if (run === null || run.state === 'succeeded') return '';
  if (run.state !== 'running') return run.state;
  if (row.ingest_state === 'AWAITING_DATA') return 'running · waiting for first result';
  if (run.progress_goal > 0) return `running · ${run.progress}/${run.progress_goal}`;
  return `running · ${run.progress}`;
}

/** `label` with the row's run badge after it, where it has one. */
export function withRunBadge(
  label: string,
  row: { run: RunRead | null; ingest_state: IngestState }
): string {
  const badge = runBadge(row);
  return badge === '' ? label : `${label} [${badge}]`;
}
