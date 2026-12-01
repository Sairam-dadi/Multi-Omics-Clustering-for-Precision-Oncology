/**
 * Displays the active partition label strictly sourced from the backend API response
 * or backend metadata, preventing partition label leakage.
 */
export default function PartitionBadge({ partition, label }) {
  const isEqualVariance = partition === 'equal_variance'
  const displayLabel = label || partition

  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded-md border px-2.5 py-1 text-xs font-medium ${
        isEqualVariance
          ? 'border-stone-300 bg-stone-100 text-stone-800'
          : 'border-slate-300 bg-slate-100 text-slate-800'
      }`}
    >
      <span className="h-1.5 w-1.5 rounded-full bg-slate-500" aria-hidden="true" />
      <span>{displayLabel}</span>
    </span>
  )
}
