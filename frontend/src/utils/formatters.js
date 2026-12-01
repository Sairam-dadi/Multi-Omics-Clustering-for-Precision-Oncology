/**
 * Neutral statistical formatting helpers.
 * Never fabricates missing numbers or adds clinical judgment colors.
 */

export function formatNumber(value, digits = 4) {
  if (value === null || value === undefined || Number.isNaN(Number(value))) {
    return 'Not stored'
  }
  return Number(value).toFixed(digits)
}

export function formatInteger(value) {
  if (value === null || value === undefined || Number.isNaN(Number(value))) {
    return 'Not stored'
  }
  return Math.round(Number(value)).toLocaleString('en-US')
}

export function formatPercentage(value, digits = 2) {
  if (value === null || value === undefined || Number.isNaN(Number(value))) {
    return 'Not stored'
  }
  return `${Number(value).toFixed(digits)}%`
}

export function formatPValue(pValue) {
  if (pValue === null || pValue === undefined || Number.isNaN(Number(pValue))) {
    return 'Not stored'
  }
  const p = Number(pValue)
  if (p === 0) {
    return '0.0000'
  }
  if (p < 0.0001) {
    return p.toExponential(2)
  }
  return p.toFixed(4)
}

export function formatStatisticalComparison(rawP, fdrP) {
  return {
    rawFormatted: formatPValue(rawP),
    fdrFormatted: formatPValue(fdrP),
    fdrThresholdNote:
      fdrP === null || fdrP === undefined || Number.isNaN(Number(fdrP))
        ? 'Not stored'
        : Number(fdrP) < 0.05
          ? 'FDR < 0.05'
          : 'NS (FDR >= 0.05)',
  }
}

export function formatCI(lower, upper, digits = 2, unit = '') {
  if (
    lower === null ||
    lower === undefined ||
    upper === null ||
    upper === undefined ||
    Number.isNaN(Number(lower)) ||
    Number.isNaN(Number(upper))
  ) {
    return 'Not stored'
  }
  const suffix = unit ? ` ${unit}` : ''
  return `[${Number(lower).toFixed(digits)} – ${Number(upper).toFixed(digits)}${suffix}]`
}

export function formatEstimateWithCI(estimate, lower, upper, digits = 2, unit = '') {
  if (estimate === null || estimate === undefined || Number.isNaN(Number(estimate))) {
    return 'Not stored'
  }
  const suffix = unit ? ` ${unit}` : ''
  return `${Number(estimate).toFixed(digits)}${suffix} ${formatCI(lower, upper, digits)}`
}

export function formatRMST(rmstObj) {
  if (!rmstObj || typeof rmstObj !== 'object' || rmstObj.rmst_days === undefined) {
    return {
      summaryText: 'Not stored',
      daysFormatted: 'Not stored',
      seFormatted: 'Not stored',
      ciFormatted: 'Not stored',
      horizonFormatted: 'Not stored',
    }
  }
  const days = Number(rmstObj.rmst_days).toFixed(2)
  const se = rmstObj.se_days !== undefined ? Number(rmstObj.se_days).toFixed(2) : 'Not stored'
  const ci = formatCI(rmstObj.ci_95_lower_days, rmstObj.ci_95_upper_days, 2, 'd')
  const horizon =
    rmstObj.horizon_days !== undefined
      ? `${Number(rmstObj.horizon_years ?? 5).toFixed(1)} yrs (${Number(rmstObj.horizon_days).toFixed(2)} d)`
      : 'Not stored'

  return {
    summaryText: `${days} d (SE ${se}) ${ci}`,
    daysFormatted: `${days} days`,
    seFormatted: `${se} days`,
    ciFormatted: ci,
    horizonFormatted: horizon,
  }
}

/**
 * Normalize backend `multiple_testing_family` across partitions:
 * - `cnv_weighted` returns `{ method, tests: [...] }`
 * - `equal_variance` returns `{ AJCC_Stage_Main: { raw, fdr }, ... }`
 */
export function normalizeMultipleTestingFamily(mtf) {
  if (!mtf || typeof mtf !== 'object') {
    return []
  }
  if (Array.isArray(mtf.tests)) {
    return mtf.tests.map((item) => ({
      testName: item.test_name || 'Unnamed test',
      rawP: item.raw_p_value,
      fdrP: item.fdr_adjusted_p_value_4test_family,
    }))
  }
  return Object.entries(mtf)
    .filter(([, val]) => val && typeof val === 'object' && 'raw' in val && 'fdr' in val)
    .map(([key, val]) => ({
      testName: key.replace(/_/g, ' '),
      rawP: val.raw,
      fdrP: val.fdr,
    }))
}
