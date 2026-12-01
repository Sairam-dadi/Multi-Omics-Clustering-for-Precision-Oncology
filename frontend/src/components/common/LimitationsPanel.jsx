import { AlertCircle } from 'lucide-react'

/**
 * Visible (non-collapsed) panel rendering actual backend `limitations` items.
 * Never substitutes the general research disclaimer when limitations are unavailable.
 */
export default function LimitationsPanel({ limitations, sourceNote = null, loading = false }) {
  return (
    <section
      aria-label="Study Limitations"
      className="rounded-lg border border-slate-300 bg-slate-100/80 p-4 text-slate-800"
    >
      <div className="flex items-start gap-2.5">
        <AlertCircle className="mt-0.5 h-5 w-5 shrink-0 text-slate-600" aria-hidden="true" />
        <div className="min-w-0 flex-1">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h2 className="text-sm font-semibold text-slate-900">
              Methodological Limitations & Scope
            </h2>
            {sourceNote && (
              <span className="text-xs text-slate-500">Source: {sourceNote}</span>
            )}
          </div>

          {loading ? (
            <p className="mt-2 text-sm text-slate-600">Loading verified limitations...</p>
          ) : Array.isArray(limitations) && limitations.length > 0 ? (
            <ul className="mt-2 list-disc space-y-1.5 pl-5 text-sm leading-relaxed text-slate-700">
              {limitations.map((item, idx) => (
                <li key={idx}>{item}</li>
              ))}
            </ul>
          ) : (
            <p className="mt-2 text-sm font-medium text-slate-700">Limitations unavailable</p>
          )}
        </div>
      </div>
    </section>
  )
}
