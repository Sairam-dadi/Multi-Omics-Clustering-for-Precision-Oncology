import { useEffect, useMemo, useState } from 'react'
import { Download, Eye, FileText, X } from 'lucide-react'
import { fetchFilesList, fetchVerifiedLimitations, getFileDownloadUrl } from '../api/endpoints.js'
import { usePartition } from '../context/PartitionContext.jsx'
import PageHeader from '../components/layout/PageHeader.jsx'
import StatCard from '../components/common/StatCard.jsx'
import FigureViewer from '../components/common/FigureViewer.jsx'
import LimitationsPanel from '../components/common/LimitationsPanel.jsx'
import NotStoredBanner from '../components/common/NotStoredBanner.jsx'
import { formatInteger, formatNumber } from '../utils/formatters.js'

function classifyFileGroup(file) {
  const id = String(file.file_id || '').toLowerCase()
  const cat = String(file.category || '').toLowerCase()

  if (cat === 'report_json' || cat === 'report_markdown' || cat === 'report_csv') {
    return 'Scientific Reports & Tables'
  }
  if (id.includes('pca') || id.includes('similarity_fusion')) {
    return 'PCA & Multi-Omics Integration Figures'
  }
  if (id.includes('clustering') || id.includes('consensus') || id.includes('pam50')) {
    return 'Clustering Figures'
  }
  if (id.includes('km_survival') || id.includes('fusion_sensitivity')) {
    return 'Survival Figures'
  }
  if (id.includes('clinical_')) {
    return 'Clinical Association Figures'
  }
  if (id.includes('single_vs_multiomics')) {
    return 'Validation Figures'
  }
  return 'Other Available Research Outputs'
}

const SECTION_ORDER = [
  'Scientific Reports & Tables',
  'PCA & Multi-Omics Integration Figures',
  'Clustering Figures',
  'Survival Figures',
  'Clinical Association Figures',
  'Validation Figures',
  'Other Available Research Outputs',
]

function formatBytes(bytes) {
  if (bytes === null || bytes === undefined || Number.isNaN(Number(bytes))) {
    return 'Not stored'
  }
  const kb = Number(bytes) / 1024
  return `${formatNumber(kb, 1)} KB`
}

export default function ReportsDownloadsPage() {
  const { partition, resolvePartitionLabel } = usePartition()
  const [filesState, setFilesState] = useState({ loading: true, data: null, error: null })
  const [limState, setLimState] = useState({ loading: true, available: false, sourceEndpoint: null, limitations: null })
  const [previewFile, setPreviewFile] = useState(null)

  useEffect(() => {
    const controller = new AbortController()
    let active = true

    async function loadReportsAndLimitations() {
      setFilesState({ loading: true, data: null, error: null })
      setLimState({ loading: true, available: false, sourceEndpoint: null, limitations: null })

      try {
        const [fRes, lRes] = await Promise.all([
          fetchFilesList({ signal: controller.signal }),
          fetchVerifiedLimitations(partition, { signal: controller.signal }),
        ])
        if (!active) return
        setFilesState({
          loading: false,
          data: fRes.ok ? fRes.data : null,
          error: fRes.ok ? null : fRes.detail,
        })
        setLimState({
          loading: false,
          available: lRes.available,
          sourceEndpoint: lRes.sourceEndpoint,
          limitations: lRes.limitations,
        })
      } catch (err) {
        if (!active || err?.name === 'AbortError') return
        setFilesState({
          loading: false,
          data: null,
          error: err?.detail || err?.message || 'Unable to load downloadable files catalog.',
        })
        setLimState({ loading: false, available: false, sourceEndpoint: null, limitations: null })
      }
    }

    loadReportsAndLimitations()
    return () => {
      active = false
      controller.abort()
    }
  }, [partition])

  const groupedFiles = useMemo(() => {
    const files = filesState.data?.files || []
    const groups = {}
    files.forEach((f) => {
      const grp = classifyFileGroup(f)
      if (!groups[grp]) groups[grp] = []
      groups[grp].push(f)
    })
    return SECTION_ORDER.filter((name) => groups[name] && groups[name].length > 0).map((name) => ({
      sectionName: name,
      items: groups[name],
    }))
  }, [filesState.data])

  const allFiles = filesState.data?.files || []
  const availableCount = allFiles.filter((f) => f.available).length
  const reportCount = allFiles.filter((f) => String(f.category || '').startsWith('report_')).length
  const figureCount = allFiles.filter((f) => f.category === 'figure_png').length

  return (
    <div className="space-y-6">
      <PageHeader
        title="Reports & Allow-Listed Downloads"
        description="Precomputed scientific JSON/Markdown/CSV reports and PNG figures exposed strictly through the backend allow-list. Raw TCGA datasets, NPZ matrices, and patient-level clinical files are excluded."
        partition={partition}
        partitionLabel={resolvePartitionLabel(partition)}
        showPartition
      />

      {filesState.error && <NotStoredBanner title="Files Catalog Error" detail={filesState.error} />}

      {/* Catalog Summary KPIs */}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
        <StatCard
          label="Allow-Listed Artifacts"
          value={filesState.loading ? 'Loading...' : formatInteger(filesState.data?.total_files)}
          sublabel={`${formatInteger(availableCount)} available on disk`}
        />
        <StatCard
          label="Scientific Reports & Tables"
          value={filesState.loading ? 'Loading...' : formatInteger(reportCount)}
          sublabel="Aggregate JSON, Markdown, and top-20 CSV only"
        />
        <StatCard
          label="Precomputed Figures"
          value={filesState.loading ? 'Loading...' : formatInteger(figureCount)}
          sublabel="Previewable PNG outputs via /api/files/{file_id}"
        />
      </div>

      {/* Inline PNG Preview Drawer / Panel */}
      {previewFile && (
        <section aria-label="Selected Figure Preview" className="space-y-2 rounded-lg border border-slate-300 bg-slate-100 p-4">
          <div className="flex items-center justify-between">
            <span className="text-xs font-semibold uppercase tracking-wide text-slate-700">
              Previewing: {previewFile.filename}
            </span>
            <button
              type="button"
              onClick={() => setPreviewFile(null)}
              className="inline-flex items-center gap-1 rounded border border-slate-300 bg-white px-2.5 py-1 text-xs font-medium text-slate-700 hover:bg-slate-50"
            >
              <X className="h-3.5 w-3.5" aria-hidden="true" />
              <span>Close Preview</span>
            </button>
          </div>
          <FigureViewer
            fileId={previewFile.file_id}
            title={previewFile.filename}
            caption={previewFile.description}
          />
        </section>
      )}

      {/* Categorized File Sections */}
      {filesState.loading ? (
        <div className="rounded-lg border border-slate-200 bg-white p-6 text-center text-sm text-slate-500 shadow-sm">
          Loading allow-listed research files...
        </div>
      ) : groupedFiles.length === 0 ? (
        <NotStoredBanner title="No Allow-Listed Files Returned" detail="Backend file listing returned zero artifacts." />
      ) : (
        <div className="space-y-6">
          {groupedFiles.map(({ sectionName, items }) => (
            <section key={sectionName} aria-label={sectionName} className="space-y-3">
              <h2 className="text-base font-semibold text-slate-900">{sectionName}</h2>
              <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
                {items.map((item) => {
                  const isPng = item.media_type === 'image/png'
                  const downloadHref = getFileDownloadUrl(item.file_id)
                  return (
                    <div
                      key={item.file_id}
                      className="flex flex-col justify-between gap-3 rounded-lg border border-slate-200 bg-white p-4 shadow-sm"
                    >
                      <div>
                        <div className="flex flex-wrap items-start justify-between gap-2">
                          <div className="flex items-center gap-2 min-w-0">
                            <FileText className="h-4 w-4 shrink-0 text-slate-500" aria-hidden="true" />
                            <h3 className="truncate text-sm font-semibold text-slate-900" title={item.filename}>
                              {item.filename}
                            </h3>
                          </div>
                          <span className="shrink-0 rounded border border-slate-200 bg-slate-50 px-2 py-0.5 text-[11px] font-medium text-slate-700">
                            {item.category}
                          </span>
                        </div>
                        <p className="mt-1.5 text-xs leading-relaxed text-slate-600">{item.description}</p>
                        <div className="mt-2 flex flex-wrap gap-3 text-[11px] text-slate-500 tabular-nums">
                          <span>Type: {item.media_type}</span>
                          <span>Size: {formatBytes(item.size_bytes)}</span>
                          <span>Status: {item.available ? 'Available' : 'Unavailable'}</span>
                        </div>
                      </div>

                      <div className="flex flex-wrap items-center gap-2 border-t border-slate-100 pt-2.5">
                        {isPng && item.available && (
                          <button
                            type="button"
                            onClick={() => setPreviewFile(item)}
                            className="inline-flex items-center gap-1.5 rounded-md border border-slate-300 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50"
                          >
                            <Eye className="h-3.5 w-3.5" aria-hidden="true" />
                            <span>Preview PNG</span>
                          </button>
                        )}
                        {item.available ? (
                          <a
                            href={downloadHref}
                            download={item.filename}
                            className="inline-flex items-center gap-1.5 rounded-md border border-slate-900 bg-slate-900 px-3 py-1.5 text-xs font-medium text-white hover:bg-slate-800"
                          >
                            <Download className="h-3.5 w-3.5" aria-hidden="true" />
                            <span>Download</span>
                          </a>
                        ) : (
                          <span className="text-xs font-medium text-slate-500">
                            File unavailable for download
                          </span>
                        )}
                      </div>
                    </div>
                  )
                })}
              </div>
            </section>
          ))}
        </div>
      )}

      <LimitationsPanel
        loading={limState.loading}
        limitations={limState.limitations}
        sourceNote={limState.sourceEndpoint}
      />
    </div>
  )
}
