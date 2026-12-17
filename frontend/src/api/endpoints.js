import { apiFetchJson, apiPostJson, getFileDownloadUrl } from './client.js'

const VALID_PARTITIONS = new Set(['cnv_weighted', 'equal_variance'])

function assertPartition(partition) {
  if (!VALID_PARTITIONS.has(partition)) {
    throw new Error(`Unsupported partition parameter: ${String(partition)}`)
  }
  return partition
}

export async function fetchHealth(options = {}) {
  return apiFetchJson('/api/health', options)
}

export async function fetchMetadata(options = {}) {
  return apiFetchJson('/api/metadata', options)
}

export async function fetchClusterSummary(partition = 'cnv_weighted', options = {}) {
  const p = assertPartition(partition)
  return apiFetchJson(`/api/clusters/summary?partition=${encodeURIComponent(p)}`, {
    ...options,
    allowNotStored: true,
  })
}

export async function fetchClusterAssignments(
  partition = 'cnv_weighted',
  { limit = 50, offset = 0, ...options } = {},
) {
  const p = assertPartition(partition)
  const params = new URLSearchParams({
    partition: p,
    limit: String(limit),
    offset: String(offset),
  })
  return apiFetchJson(`/api/clusters/assignments?${params.toString()}`, {
    ...options,
    allowNotStored: true,
  })
}

export async function fetchSurvivalSummary(partition = 'cnv_weighted', options = {}) {
  const p = assertPartition(partition)
  return apiFetchJson(`/api/survival/summary?partition=${encodeURIComponent(p)}`, {
    ...options,
    allowNotStored: true,
  })
}

export async function fetchSurvivalCox(partition = 'cnv_weighted', options = {}) {
  const p = assertPartition(partition)
  return apiFetchJson(`/api/survival/cox?partition=${encodeURIComponent(p)}`, {
    ...options,
    allowNotStored: true,
  })
}

export async function fetchClinicalAssociations(partition = 'cnv_weighted', options = {}) {
  const p = assertPartition(partition)
  return apiFetchJson(`/api/clinical/associations?partition=${encodeURIComponent(p)}`, {
    ...options,
    allowNotStored: true,
  })
}

export async function fetchMarkersSummary(partition = 'cnv_weighted', options = {}) {
  const p = assertPartition(partition)
  return apiFetchJson(`/api/markers/summary?partition=${encodeURIComponent(p)}`, {
    ...options,
    allowNotStored: true,
  })
}

export async function fetchValidationSummary(partition = 'cnv_weighted', options = {}) {
  const p = assertPartition(partition)
  return apiFetchJson(`/api/validation/summary?partition=${encodeURIComponent(p)}`, {
    ...options,
    allowNotStored: true,
  })
}

export async function fetchFilesList(options = {}) {
  return apiFetchJson('/api/files', options)
}

/**
 * Retrieve verified limitations from validation or survival endpoints for pages
 * whose primary endpoint (/api/files, /api/metadata, /api/health) omits `limitations`.
 * Never substitutes the general research disclaimer if unavailable.
 */
export async function fetchVerifiedLimitations(partition = 'cnv_weighted', options = {}) {
  const p = assertPartition(partition)
  try {
    const valRes = await fetchValidationSummary(p, options)
    if (valRes.ok && Array.isArray(valRes.data?.limitations) && valRes.data.limitations.length > 0) {
      return { available: true, sourceEndpoint: '/api/validation/summary', limitations: valRes.data.limitations }
    }
  } catch (err) {
    if (err?.name === 'AbortError') throw err
  }

  try {
    const survRes = await fetchSurvivalSummary(p, options)
    if (survRes.ok && Array.isArray(survRes.data?.limitations) && survRes.data.limitations.length > 0) {
      return { available: true, sourceEndpoint: '/api/survival/summary', limitations: survRes.data.limitations }
    }
  } catch (err) {
    if (err?.name === 'AbortError') throw err
  }

  return { available: false, sourceEndpoint: null, limitations: null }
}

export async function fetchPatientPredictorMetadata(options = {}) {
  return apiFetchJson('/api/patient-predictor/metadata', options)
}

export async function submitPatientPredictorPrediction(payload, options = {}) {
  return apiPostJson('/api/patient-predictor/predict', payload, options)
}

export { getFileDownloadUrl }
