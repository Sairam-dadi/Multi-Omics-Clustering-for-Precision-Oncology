import { useState } from 'react'
import { Download, Image as ImageIcon } from 'lucide-react'
import { getFileDownloadUrl } from '../../api/client.js'

/**
 * Displays an allow-listed precomputed figure streamed from GET /api/files/{file_id}.
 */
export default function FigureViewer({ fileId, title, caption = null }) {
  const [hasError, setHasError] = useState(false)
  const srcUrl = getFileDownloadUrl(fileId)

  return (
    <figure className="rounded-lg border border-slate-200 bg-white p-4 shadow-sm">
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <ImageIcon className="h-4 w-4 text-slate-500" aria-hidden="true" />
          <h3 className="text-sm font-semibold text-slate-900">{title}</h3>
        </div>
        <a
          href={srcUrl}
          download
          className="inline-flex items-center gap-1.5 rounded-md border border-slate-300 bg-slate-50 px-2.5 py-1 text-xs font-medium text-slate-700 transition hover:bg-slate-100"
        >
          <Download className="h-3.5 w-3.5" aria-hidden="true" />
          <span>Download PNG</span>
        </a>
      </div>

      {hasError ? (
        <div className="flex h-48 items-center justify-center rounded-md border border-dashed border-slate-300 bg-slate-50 p-4 text-center text-sm text-slate-500">
          Figure <code>{fileId}</code> could not be loaded from the backend API.
        </div>
      ) : (
        <div className="overflow-hidden rounded-md border border-slate-100 bg-white">
          <img
            src={srcUrl}
            alt={title}
            loading="lazy"
            onError={() => setHasError(true)}
            className="mx-auto max-h-[460px] w-auto object-contain"
          />
        </div>
      )}

      {caption && (
        <figcaption className="mt-2.5 text-xs leading-relaxed text-slate-600">{caption}</figcaption>
      )}
    </figure>
  )
}
