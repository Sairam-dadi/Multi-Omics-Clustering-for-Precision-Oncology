/**
 * Neutral metric summary card without clinical success/danger coloring.
 */
export default function StatCard({ label, value, sublabel = null, footnote = null }) {
  return (
    <div className="rounded-lg border border-slate-200 bg-white p-4 shadow-sm">
      <p className="text-xs font-medium uppercase tracking-wide text-slate-500">{label}</p>
      <p className="mt-1.5 text-2xl font-semibold tabular-nums text-slate-900">{value}</p>
      {sublabel && <p className="mt-1 text-xs text-slate-600">{sublabel}</p>}
      {footnote && <p className="mt-1.5 border-t border-slate-100 pt-1.5 text-[11px] text-slate-500">{footnote}</p>}
    </div>
  )
}
