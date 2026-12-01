/**
 * Accessible horizontal-scroll data table with neutral styling and tabular numerals.
 */
export default function DataTable({
  columns,
  rows,
  rowKey = (_row, idx) => idx,
  emptyMessage = 'No records available.',
  caption = null,
}) {
  return (
    <div className="overflow-x-auto rounded-lg border border-slate-200 bg-white shadow-sm">
      <table className="min-w-full divide-y divide-slate-200 text-left text-sm">
        {caption && <caption className="sr-only">{caption}</caption>}
        <thead className="bg-slate-50">
          <tr>
            {columns.map((col) => (
              <th
                key={col.key}
                scope="col"
                className={`whitespace-nowrap px-4 py-2.5 text-xs font-semibold uppercase tracking-wide text-slate-600 ${
                  col.align === 'right' ? 'text-right' : col.align === 'center' ? 'text-center' : 'text-left'
                }`}
              >
                {col.header}
              </th>
            ))}
          </tr>
        </thead>
        <tbody className="divide-y divide-slate-100 bg-white">
          {!rows || rows.length === 0 ? (
            <tr>
              <td colSpan={columns.length} className="px-4 py-6 text-center text-sm text-slate-500">
                {emptyMessage}
              </td>
            </tr>
          ) : (
            rows.map((row, idx) => (
              <tr key={rowKey(row, idx)} className="hover:bg-slate-50/70">
                {columns.map((col) => {
                  const rawVal = col.render ? col.render(row, idx) : row[col.key]
                  const displayVal =
                    rawVal === null || rawVal === undefined || rawVal === '' ? 'Not stored' : rawVal
                  return (
                    <td
                      key={col.key}
                      className={`whitespace-nowrap px-4 py-2.5 text-slate-700 tabular-nums ${
                        col.align === 'right' ? 'text-right' : col.align === 'center' ? 'text-center' : 'text-left'
                      }`}
                    >
                      {displayVal}
                    </td>
                  )
                })}
              </tr>
            ))
          )}
        </tbody>
      </table>
    </div>
  )
}
