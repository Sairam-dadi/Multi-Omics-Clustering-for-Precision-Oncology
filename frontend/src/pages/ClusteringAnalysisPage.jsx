import { useEffect, useState } from 'react'
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import { fetchClusterAssignments, fetchClusterSummary } from '../api/endpoints.js'
import { usePartition } from '../context/PartitionContext.jsx'
import PageHeader from '../components/layout/PageHeader.jsx'
import StatCard from '../components/common/StatCard.jsx'
import DataTable from '../components/common/DataTable.jsx'
import FigureViewer from '../components/common/FigureViewer.jsx'
import LimitationsPanel from '../components/common/LimitationsPanel.jsx'
import NotStoredBanner from '../components/common/NotStoredBanner.jsx'
import { formatInteger, formatNumber, formatPercentage } from '../utils/formatters.js'

const SUBGROUP_COLORS = ['#334155', '#475569', '#64748b', '#94a3b8']

export default function ClusteringAnalysisPage() {
  const { partition, setPartition, resolvePartitionLabel, registerPartitionLabel, metadata } =
    usePartition()

  const [summaryState, setSummaryState] = useState({ loading: true, data: null, error: null })
  const [limit, setLimit] = useState(50)
  const [offset, setOffset] = useState(0)
  const [assignState, setAssignState] = useState({
    loading: true,
    notStored: false,
    notStoredDetail: null,
    data: null,
    error: null,
  })

  // Reset pagination when partition or page size changes
  useEffect(() => {
    setOffset(0)
  }, [partition, limit])

  useEffect(() => {
    const controller = new AbortController()
    let active = true

    async function loadSummary() {
      setSummaryState({ loading: true, data: null, error: null })
      try {
        const res = await fetchClusterSummary(partition, { signal: controller.signal })
        if (!active) return
        if (res.ok) {
          registerPartitionLabel(res.data.partition, res.data.partition_label)
          setSummaryState({ loading: false, data: res.data, error: null })
        } else {
          setSummaryState({ loading: false, data: null, error: res.detail })
        }
      } catch (err) {
        if (!active || err?.name === 'AbortError') return
        setSummaryState({
          loading: false,
          data: null,
          error: err?.detail || err?.message || 'Unable to load clustering summary.',
        })
      }
    }

    loadSummary()
    return () => {
      active = false
      controller.abort()
    }
  }, [partition, registerPartitionLabel])

  useEffect(() => {
    const controller = new AbortController()
    let active = true

    async function loadAssignments() {
      setAssignState({
        loading: true,
        notStored: false,
        notStoredDetail: null,
        data: null,
        error: null,
      })
      try {
        const res = await fetchClusterAssignments(partition, {
          limit,
          offset,
          signal: controller.signal,
        })
        if (!active) return
        if (res.notStored) {
          setAssignState({
            loading: false,
            notStored: true,
            notStoredDetail: res.detail,
            data: null,
            error: null,
          })
        } else if (res.ok) {
          registerPartitionLabel(res.data.partition, res.data.partition_label)
          setAssignState({
            loading: false,
            notStored: false,
            notStoredDetail: null,
            data: res.data,
            error: null,
          })
        }
      } catch (err) {
        if (!active || err?.name === 'AbortError') return
        setAssignState({
          loading: false,
          notStored: false,
          notStoredDetail: null,
          data: null,
          error: err?.detail || err?.message || 'Unable to load subgroup assignments.',
        })
      }
    }

    loadAssignments()
    return () => {
      active = false
      controller.abort()
    }
  }, [partition, limit, offset, registerPartitionLabel])

  const summary = summaryState.data
  const activeLabel = resolvePartitionLabel(partition, summary)
  const metrics = summary?.metrics || {}
  const consensusStab = summary?.stability_summary?.consensus_comparable_stability
  const subgroupRows = (summary?.cluster_sizes || []).map((item) => ({
    ...item,
    subgroup_label: item.cluster_id.replace('Cluster', 'Molecular Subgroup'),
  }))

  const pagination = assignState.data?.pagination

  return (
    <div className="space-y-6">
      <PageHeader
        title="Clustering Analysis"
        description="Distribution of discovered TCGA-BRCA molecular subgroups, internal evaluation geometry, bootstrap resampling stability, and exploratory PAM50-like concordance."
        partition={partition}
        partitionLabel={activeLabel}
        showPartition
      />

      {summaryState.error && (
        <NotStoredBanner title="Clustering Summary Notice" detail={summaryState.error} />
      )}

      {summary && (
        <>
          <div className="rounded-lg border border-slate-200 bg-white p-4 shadow-sm">
            <div className="grid grid-cols-1 gap-3 md:grid-cols-3">
              <div>
                <p className="text-xs font-medium uppercase tracking-wide text-slate-500">
                  Method &amp; Subgroup Count
                </p>
                <p className="mt-1 text-sm font-medium text-slate-900">
                  {summary.clustering_method}
                </p>
              </div>
              <div>
                <p className="text-xs font-medium uppercase tracking-wide text-slate-500">
                  Evaluated Cohort
                </p>
                <p className="mt-1 text-sm font-medium text-slate-900 tabular-nums">
                  N = {formatInteger(summary.total_patients)} (k = {summary.k} molecular subgroups)
                </p>
              </div>
              <div>
                <p className="text-xs font-medium uppercase tracking-wide text-slate-500">
                  Source Artifacts
                </p>
                <p className="mt-1 text-xs text-slate-600">
                  {(summary.source_files || []).join(', ')}
                </p>
              </div>
            </div>
            {summary.notes && (
              <p className="mt-3 border-t border-slate-100 pt-2.5 text-xs text-slate-600">
                {summary.notes}
              </p>
            )}
          </div>

          {/* Metrics KPI Grid */}
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-5">
            <StatCard label="Silhouette Score" value={formatNumber(metrics.silhouette_score)} />
            <StatCard label="Davies–Bouldin Index" value={formatNumber(metrics.davies_bouldin)} />
            <StatCard
              label="Calinski–Harabasz"
              value={formatNumber(metrics.calinski_harabasz, 2)}
            />
            <StatCard
              label="K-Means Bootstrap ARI"
              value={formatNumber(metrics.bootstrap_stability_ari)}
              sublabel={
                metrics.bootstrap_stability_ari_std !== undefined
                  ? `SD: ${formatNumber(metrics.bootstrap_stability_ari_std)}`
                  : null
              }
            />
            <StatCard
              label="PAM50-like ARI (Exploratory)"
              value={formatNumber(metrics.exploratory_pam50_ari)}
              sublabel={`NMI: ${formatNumber(metrics.exploratory_pam50_nmi)}`}
              footnote="RNA-derived Parker centroids; not an official TCGA PAM50 clinical call."
            />
          </div>

          {/* Subgroup Sizes Chart & Table */}
          <section className="grid grid-cols-1 gap-6 lg:grid-cols-2">
            <div className="rounded-lg border border-slate-200 bg-white p-4 shadow-sm">
              <h2 className="text-base font-semibold text-slate-900">
                Molecular Subgroup Proportions
              </h2>
              <p className="mb-3 text-xs text-slate-500">{activeLabel}</p>
              <div className="h-64 w-full">
                <ResponsiveContainer width="100%" height={256}>
                  <BarChart data={subgroupRows} margin={{ top: 10, right: 16, left: 0, bottom: 8 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                    <XAxis dataKey="subgroup_label" tick={{ fontSize: 11, fill: '#334155' }} />
                    <YAxis tick={{ fontSize: 12, fill: '#334155' }} />
                    <Tooltip
                      formatter={(val, _name, item) => [
                        `${val} patients (${formatPercentage(item?.payload?.percentage)})`,
                        'Subgroup Size',
                      ]}
                    />
                    <Bar dataKey="size" radius={[4, 4, 0, 0]}>
                      {subgroupRows.map((entry, idx) => (
                        <Cell key={entry.cluster_id} fill={SUBGROUP_COLORS[idx % SUBGROUP_COLORS.length]} />
                      ))}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="space-y-4">
              <DataTable
                caption="Molecular subgroup sizes and cohort percentages"
                columns={[
                  { key: 'subgroup_label', header: 'Molecular Subgroup' },
                  { key: 'size', header: 'Patients', align: 'right', render: (r) => formatInteger(r.size) },
                  { key: 'percentage', header: 'Cohort %', align: 'right', render: (r) => formatPercentage(r.percentage) },
                ]}
                rows={subgroupRows}
                rowKey={(r) => r.cluster_id}
              />

              <div className="rounded-lg border border-slate-200 bg-white p-4 shadow-sm">
                <h3 className="text-sm font-semibold text-slate-900">
                  Consensus Clustering Stability Summary
                </h3>
                {consensusStab ? (
                  <div className="mt-2 grid grid-cols-2 gap-2 text-xs text-slate-700 sm:grid-cols-3">
                    <div>
                      <span className="text-slate-500">Comparable Bootstrap ARI:</span>{' '}
                      <span className="font-semibold tabular-nums">
                        {formatNumber(consensusStab.mean_stability_ari)}
                      </span>
                    </div>
                    <div>
                      <span className="text-slate-500">ARI Range:</span>{' '}
                      <span className="font-medium tabular-nums">
                        {formatNumber(consensusStab.min_stability_ari)} –{' '}
                        {formatNumber(consensusStab.max_stability_ari)}
                      </span>
                    </div>
                    <div>
                      <span className="text-slate-500">Internal CDF AUC:</span>{' '}
                      <span className="font-medium tabular-nums">
                        {formatNumber(consensusStab.cdf_auc)}
                      </span>
                    </div>
                  </div>
                ) : (
                  <p className="mt-1.5 text-xs text-slate-600">
                    {summary.stability_summary?.note ||
                      'Consensus clustering stability metrics are not stored for the active partition.'}
                  </p>
                )}
              </div>
            </div>
          </section>
        </>
      )}

      {/* Paginated Patient Assignments (or 404 NotStoredBanner for equal_variance) */}
      <section aria-label="Patient Molecular Subgroup Assignments" className="space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="text-base font-semibold text-slate-900">
              Patient Molecular Subgroup Assignments
            </h2>
            <p className="text-xs text-slate-500">
              Patient-level clinical variables are omitted from this endpoint. Active partition: {activeLabel}.
            </p>
          </div>
          {!assignState.notStored && pagination && (
            <div className="flex items-center gap-2 text-xs">
              <label htmlFor="page-size-select" className="text-slate-600">
                Rows per page:
              </label>
              <select
                id="page-size-select"
                value={limit}
                onChange={(e) => setLimit(Number(e.target.value))}
                className="rounded border border-slate-300 bg-white px-2 py-1 text-slate-700"
              >
                <option value={25}>25</option>
                <option value={50}>50</option>
                <option value={100}>100</option>
              </select>
            </div>
          )}
        </div>

        {assignState.loading ? (
          <div className="rounded-lg border border-slate-200 bg-white p-6 text-center text-sm text-slate-500">
            Loading molecular subgroup assignments...
          </div>
        ) : assignState.notStored ? (
          <NotStoredBanner
            title="Equal-Variance Patient Assignments Not Stored (HTTP 404)"
            detail={assignState.notStoredDetail}
            onSwitchToPrimary={() => setPartition('cnv_weighted')}
            primaryLabel={metadata?.primary_partition_label}
          />
        ) : assignState.error ? (
          <NotStoredBanner title="Error Loading Assignments" detail={assignState.error} />
        ) : assignState.data ? (
          <>
            <DataTable
              caption="Paginated patient molecular subgroup assignments"
              columns={[
                { key: 'patient_id', header: 'TCGA Patient ID' },
                { key: 'cluster_index', header: 'Subgroup Index (0-based)', align: 'right' },
                {
                  key: 'cluster_label',
                  header: 'Molecular Subgroup',
                  render: (r) => r.cluster_label.replace('Cluster', 'Molecular Subgroup'),
                },
              ]}
              rows={assignState.data.assignments}
              rowKey={(r) => r.patient_id}
            />

            {pagination && (
              <div className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-slate-200 bg-white px-4 py-2.5 text-xs text-slate-600">
                <span className="tabular-nums">
                  Showing {pagination.total === 0 ? 0 : pagination.offset + 1}–
                  {pagination.offset + pagination.returned} of {formatInteger(pagination.total)} patients
                </span>
                <div className="flex items-center gap-2">
                  <button
                    type="button"
                    disabled={!pagination.has_previous}
                    onClick={() => setOffset((prev) => Math.max(0, prev - limit))}
                    className="rounded border border-slate-300 px-3 py-1 font-medium text-slate-700 disabled:cursor-not-allowed disabled:opacity-40 hover:bg-slate-50"
                  >
                    Previous
                  </button>
                  <button
                    type="button"
                    disabled={!pagination.has_next}
                    onClick={() => setOffset((prev) => prev + limit)}
                    className="rounded border border-slate-300 px-3 py-1 font-medium text-slate-700 disabled:cursor-not-allowed disabled:opacity-40 hover:bg-slate-50"
                  >
                    Next
                  </button>
                </div>
              </div>
            )}
          </>
        ) : null}
      </section>

      {/* Precomputed figures apply strictly to cnv_weighted baseline — never displayed under equal_variance */}
      {partition === 'cnv_weighted' ? (
        <section aria-label="Clustering Visualizations" className="grid grid-cols-1 gap-6 lg:grid-cols-2">
          <FigureViewer
            fileId="fig_early_fusion_pca_2d"
            title="Early Fusion Joint PCA 2D Projection (k=4)"
            caption="Molecular subgroups projected onto the first two Joint Principal Components under CNV-weighted early fusion."
          />
          <FigureViewer
            fileId="fig_pam50_cross_tabulation"
            title="Molecular Subgroups vs. Exploratory PAM50-like Calls"
            caption="Cross-tabulation against internal RNA-derived Spearman PAM50-like calls (descriptive comparator only, not official TCGA PAM50 validation)."
          />
          <FigureViewer
            fileId="fig_consensus_clustering_heatmap"
            title="Consensus Clustering Co-Classification Matrix (k=4)"
            caption="Early Fusion Consensus Clustering matrix stored from Phase 2."
          />
          <FigureViewer
            fileId="fig_similarity_fusion_spectral_2d"
            title="Similarity Network Fusion Spectral Embedding"
            caption="Reference SNF 2D spectral embedding from Phase 2 comparison."
          />
        </section>
      ) : (
        <NotStoredBanner
          title="Partition-Specific Clustering Figures Not Stored for Equal-Variance"
          detail="Stored 2D projection, consensus matrix, and cross-tabulation PNG figures correspond to CNV-weighted early fusion and are intentionally omitted here so CNV-weighted visuals are not shown under equal-variance selection."
        />
      )}

      <LimitationsPanel
        loading={summaryState.loading}
        limitations={summary?.limitations}
        sourceNote="/api/clusters/summary"
      />
    </div>
  )
}
