import { Info } from 'lucide-react'

/**
 * Neutral banner for uncomputed / unstored results (e.g., HTTP 404 for equal_variance
 * patient assignments or candidate markers, or null validation sections).
 */
export default function NotStoredBanner({
  title = 'Result Not Stored',
  detail = 'Requested precomputed output is not stored for the active partition and is not recomputed by the API.',
  onSwitchToPrimary = null,
  primaryLabel = null,
}) {
  return (
    <div
      role="status"
      className="rounded-lg border border-slate-300 bg-white p-4 shadow-sm"
    >
      <div className="flex flex-col gap-3 sm:flex-row sm:items-start sm:justify-between">
        <div className="flex items-start gap-3">
          <Info className="mt-0.5 h-5 w-5 shrink-0 text-slate-600" aria-hidden="true" />
          <div>
            <h3 className="text-sm font-semibold text-slate-900">{title}</h3>
            <p className="mt-1 text-sm text-slate-600">{detail}</p>
          </div>
        </div>
        {onSwitchToPrimary && (
          <button
            type="button"
            onClick={onSwitchToPrimary}
            className="shrink-0 rounded-md border border-slate-300 bg-slate-50 px-3 py-1.5 text-xs font-medium text-slate-700 transition hover:bg-slate-100"
          >
            Switch to {primaryLabel || 'cnv_weighted'}
          </button>
        )}
      </div>
    </div>
  )
}
