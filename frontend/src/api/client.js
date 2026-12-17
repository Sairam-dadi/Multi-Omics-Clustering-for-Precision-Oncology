const RAW_API_BASE = import.meta.env?.VITE_API_URL || 'http://127.0.0.1:8000'
export const API_BASE_URL = RAW_API_BASE.replace(/\/+$/, '')

export class ApiError extends Error {
  constructor(message, { status = null, kind = 'http_error', detail = null, fieldErrors = null } = {}) {
    super(message)
    this.name = 'ApiError'
    this.status = status
    this.kind = kind
    this.detail = detail || message
    this.fieldErrors = fieldErrors
  }
}

/**
 * Fetch JSON from the FastAPI backend safely without fabricating missing data.
 *
 * When `allowNotStored` is true and the backend returns HTTP 404 (e.g. uncomputed
 * equal-variance assignments or markers), returns a structured `{ notStored: true }`
 * descriptor so the UI can render an explicit "Not stored" message cleanly.
 */
export async function apiFetchJson(path, { signal, allowNotStored = false } = {}) {
  const normalizedPath = path.startsWith('/') ? path : `/${path}`
  const url = `${API_BASE_URL}${normalizedPath}`

  let response
  try {
    response = await fetch(url, {
      method: 'GET',
      headers: { Accept: 'application/json' },
      signal,
    })
  } catch (err) {
    if (err?.name === 'AbortError') {
      throw err
    }
    throw new ApiError(
      'Unable to reach the backend API. Confirm FastAPI is running on the configured URL.',
      { status: null, kind: 'network_error', detail: err?.message || 'Network error' },
    )
  }

  let payload = null
  const rawText = await response.text()
  if (rawText) {
    try {
      payload = JSON.parse(rawText)
    } catch {
      throw new ApiError(
        `Backend returned malformed JSON (HTTP ${response.status}) for ${normalizedPath}.`,
        { status: response.status, kind: 'malformed_json' },
      )
    }
  } else {
    throw new ApiError(
      `Backend returned an empty response body (HTTP ${response.status}) for ${normalizedPath}.`,
      { status: response.status, kind: 'malformed_json' },
    )
  }

  if (response.status === 404 && allowNotStored) {
    return {
      ok: false,
      notStored: true,
      status: 404,
      detail:
        (payload && typeof payload.detail === 'string' && payload.detail) ||
        'Requested precomputed output is not stored in backend files.',
      researchStatus: payload?.research_status || null,
    }
  }

  if (!response.ok) {
    const serverDetail =
      payload && typeof payload.detail === 'string'
        ? payload.detail
        : `Backend request failed with HTTP ${response.status}.`
    throw new ApiError(serverDetail, {
      status: response.status,
      kind: 'http_error',
      detail: serverDetail,
    })
  }

  if (payload === null || typeof payload !== 'object' || Array.isArray(payload)) {
    throw new ApiError(
      `Unexpected non-object JSON payload received from ${normalizedPath}.`,
      { status: response.status, kind: 'malformed_json' },
    )
  }

  return {
    ok: true,
    notStored: false,
    status: response.status,
    data: payload,
  }
}

export function getFileDownloadUrl(fileId) {
  return `${API_BASE_URL}/api/files/${encodeURIComponent(fileId)}`
}

/**
 * Isolated JSON POST helper for experimental endpoints without altering GET `apiFetchJson`.
 */
export async function apiPostJson(path, body, { signal } = {}) {
  const normalizedPath = path.startsWith('/') ? path : `/${path}`
  const url = `${API_BASE_URL}${normalizedPath}`

  let response
  try {
    response = await fetch(url, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Accept: 'application/json',
      },
      body: JSON.stringify(body),
      signal,
    })
  } catch (err) {
    if (err?.name === 'AbortError') {
      throw err
    }
    throw new ApiError(
      'Unable to reach the backend API. Confirm FastAPI is running on the configured URL.',
      { status: null, kind: 'network_error', detail: err?.message || 'Network error' },
    )
  }

  let payload = null
  const rawText = await response.text()
  if (rawText) {
    try {
      payload = JSON.parse(rawText)
    } catch {
      throw new ApiError(
        `Backend returned malformed JSON (HTTP ${response.status}) for ${normalizedPath}.`,
        { status: response.status, kind: 'malformed_json' },
      )
    }
  } else {
    throw new ApiError(
      `Backend returned an empty response body (HTTP ${response.status}) for ${normalizedPath}.`,
      { status: response.status, kind: 'malformed_json' },
    )
  }

  if (!response.ok) {
    const detailObj = payload?.detail
    const fieldErrors =
      detailObj && typeof detailObj === 'object' && !Array.isArray(detailObj)
        ? detailObj.field_errors || null
        : null
    const serverDetail =
      typeof detailObj === 'string'
        ? detailObj
        : detailObj?.message ||
          (Array.isArray(detailObj) ? detailObj.map((d) => d?.msg).filter(Boolean).join('; ') : null) ||
          `Backend request failed with HTTP ${response.status}.`
    throw new ApiError(serverDetail, {
      status: response.status,
      kind: 'http_error',
      detail: serverDetail,
      fieldErrors,
    })
  }

  return {
    ok: true,
    status: response.status,
    data: payload,
  }
}
