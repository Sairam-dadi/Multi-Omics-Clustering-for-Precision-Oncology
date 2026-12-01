import PartitionBadge from '../common/PartitionBadge.jsx'

/**
 * Consistent page header showing title, subtitle, exploratory research tag, and
 * active partition badge sourced strictly from backend responses.
 */
export default function PageHeader({
  title,
  description,
  partition = null,
  partitionLabel = null,
  showPartition = false,
}) {
  return (
    <header className="mb-6 border-b border-slate-200 pb-4">
      <div className="flex flex-col gap-3 md:flex-row md:items-start md:justify-between">
        <div>
          <p className="text-xs font-medium uppercase tracking-wider text-slate-500">
            Exploratory Multi-Omics Research
          </p>
          <h1 className="mt-1 text-2xl font-semibold tracking-tight text-slate-900">
            {title}
          </h1>
          {description && (
            <p className="mt-1.5 max-w-3xl text-sm leading-relaxed text-slate-600">
              {description}
            </p>
          )}
        </div>
        {showPartition && partition && (
          <div className="shrink-0 pt-1">
            <PartitionBadge partition={partition} label={partitionLabel} />
          </div>
        )}
      </div>
    </header>
  )
}
