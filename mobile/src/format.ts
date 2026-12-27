/** The API sends null when a value is unknown. It is shown as a dash, never as a number. */

const isKnown = (value: number | null | undefined): value is number => value !== null && value !== undefined;

export const formatUsd = (value: number | null | undefined): string =>
  isKnown(value) ? `${value < 0 ? '-' : ''}$${Math.abs(value).toFixed(2)}` : '—';

export const formatPercent = (value: number | null | undefined, digits: number): string =>
  isKnown(value) ? `${value.toFixed(digits)}%` : '—';

export const formatPrice = (value: number | null | undefined): string =>
  isKnown(value) ? `$${value.toLocaleString('en-US')}` : '—';
