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
import { fetchValidationSummary } from '../api/endpoints.js'
import { usePartition } from '../context/PartitionContext.jsx'
import PageHeader from '../components/layout/PageHeader.jsx'
import StatCard from '../components/common/StatCard.jsx'
import DataTable from '../components/common/DataTable.jsx'
import FigureViewer from '../components/common/FigureViewer.jsx'
import LimitationsPanel from '../components/common/LimitationsPanel.jsx'
import NotStoredBanner from '../components/common/NotStoredBanner.jsx'
import { formatInteger, formatNumber, formatPercentage } from '../utils/formatters.js'

const MODALITY_COLORS = ['#334155', '#475569', '#64748b', '#94a3b8']

export default function MultiOmicsOverviewPage() {
  const { partition, resolvePartitionLabel, registerPartitionLabel, metadata } = usePartition()
  const [state, setState] = useState({ loading: true, data: null, error: null })

  useEffect(() => {
    const controller = new AbortController()
    let active = true

    async function loadData() {
      setState({ loading: true, data: null, error: null })
      try {
        const res = await fetchValidationSummary(partition, { signal: controller.signal })
        if (!active) return
        if (res.ok) {
          registerPartitionLabel(res.data.partition, res.data.partition_label)
          setState({ loading: false, data: res.data, error: null })
        } else {
          setState({ loading: false, data: null, error: res.detail })
        }
      } catch (err) {
        if (!active || err?.name === 'AbortError') return
        setState({
          loading: false,
          data: null,
          error: err?.detail || err?.message || 'Unable to load multi-omics validation summary.',
        })
      }
    }

    loadData()
    return () => {
      active = false
      controller.abort()
    }
  }, [partition, registerPartitionLabel])

  const activeLabel = resolvePartitionLabel(partition, state.data)
  const cohortSizes = metadata?.cohort_sizes
  const audit = state.data?.single_vs_multiomics?.early_fusion_weighting_audit
  const activeSummary =
    partition === 'equal_variance'
      ? audit?.sensitivity_equal_variance_summary
      : audit?.baseline_sqrt_dim_summary
  const pcaMeta = state.data?.single_vs_multiomics?.modality_pca_preprocessing

  const featureRows = (metadata?.selected_features || []).map((mod) => {
    const pcaInfo = pcaMeta?.[mod.modality]
    return {
      ...mod,
      pca_components: pcaInfo?.pca_components ?? null,
      pca_cumulative_variance: pcaInfo?.pca_cumulative_variance ?? null,
    }
  })

  const contributionsMap = activeSummary?.modality_variance_contributions || {}
  const varianceRows = Object.entries(contributionsMap).map(([modality, item]) => ({
    modality,
    dimensions: item.dimensions,
    weight: item.weight,
    raw_pca_total_variance: item.raw_pca_total_variance,
    weighted_concat_variance: item.weighted_concat_variance,
    weighted_concat_variance_pct: item.weighted_concat_variance_pct,
    joint_pca_variance_share_pct: item.joint_pca_variance_share_pct,
  }))

  return (
    <div className="space-y-6">
      <PageHeader
        title="Multi-Omics Overview"
        description="Modality dimensions, preprocessing filters, cohort intersections, and exact separation between concatenated input variance shares and retained 25-PC Joint PCA variance shares."
        partition={partition}
        partitionLabel={activeLabel}
        showPartition
      />

      {state.error && <NotStoredBanner title="Data Loading Notice" detail={state.error} />}

      {/* Cohort Size Cards */}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <StatCard
          label="4-Omics Primary Cohort"
          value={formatInteger(cohortSizes?.four_omics_primary)}
          sublabel="RNA + miRNA + Methylation + CNV"
        />
        <StatCard
          label="3-Omics Cohort (Metadata Only)"
          value={formatInteger(cohortSizes?.three_omics_comparison)}
          sublabel="RNA + miRNA + CNV intersection"
        />
        <StatCard
          label="Concatenated PCA Features"
          value={activeSummary ? formatInteger(activeSummary.total_concatenated_features) : 'Loading...'}
          sublabel="Sum of modality PCA subspaces"
        />
        <StatCard
          label="Retained Joint PCs"
          value={activeSummary ? formatInteger(activeSummary.joint_pca_components) : 'Loading...'}
          sublabel={
            activeSummary
              ? `Cumulative variance: ${formatPercentage((activeSummary.joint_pca_cumulative_variance || 0) * 100)}`
              : null
          }
        />
      </div>

      {/* Four Modality Preprocessing Table */}
      <section aria-label="Four Omics Layers Preprocessing" className="space-y-3">
        <div>
          <h2 className="text-base font-semibold text-slate-900">
            Four TCGA-BRCA Omics Modalities & Feature Selection
          </h2>
          <p className="text-xs text-slate-600">
            Variance-based feature filtering and z-score standardization were performed prior to modality-specific PCA. Modality PCA component counts shown when returned by `/api/validation/summary`.
          </p>
        </div>

        <DataTable
          caption="Four omics modalities preprocessing and PCA dimensions"
          columns={[
            { key: 'modality', header: 'Modality' },
            { key: 'raw_features', header: 'Raw Features', align: 'right', render: (r) => formatInteger(r.raw_features) },
            { key: 'selected_features', header: 'Selected Features', align: 'right', render: (r) => formatInteger(r.selected_features) },
            { key: 'pca_components', header: 'Modality PCs', align: 'right', render: (r) => (r.pca_components !== null ? formatInteger(r.pca_components) : 'Not in active view') },
            {
              key: 'pca_cumulative_variance',
              header: 'Modality PCA Variance',
              align: 'right',
              render: (r) =>
                r.pca_cumulative_variance !== null
                  ? formatPercentage(r.pca_cumulative_variance * 100)
                  : 'Not in active view',
            },
            { key: 'preprocessing_notes', header: 'Preprocessing Summary' },
          ]}
          rows={featureRows}
          rowKey={(r) => r.modality}
        />
      </section>

      {/* Two Separate Variance Contribution Charts */}
      <section aria-label="Modality Variance Share Charts" className="space-y-4">
        <div className="rounded-lg border border-slate-200 bg-white p-4 shadow-sm">
          <h2 className="text-base font-semibold text-slate-900">
            Modality Contributions Under Active Partition: {activeLabel}
          </h2>
          <p className="mt-1 text-xs leading-relaxed text-slate-600">
            These two charts report distinct measurements and are not interchangeable: Chart A measures each modality&apos;s share in the weighted concatenated PCA input matrix (102 features before Joint PCA), whereas Chart B measures each modality&apos;s share within the retained 25 joint principal components.
          </p>
          {audit?.imbalance_finding && (
            <p className="mt-2 rounded bg-slate-50 p-2.5 text-xs text-slate-700">
              {audit.imbalance_finding}
            </p>
          )}
        </div>

        <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
          {/* Chart A: weighted_concat_variance_pct */}
          <div className="rounded-lg border border-slate-200 bg-white p-4 shadow-sm">
            <h3 className="text-sm font-semibold text-slate-900">
              Chart A: Weighted Concatenated Input Variance Share (%)
            </h3>
            <p className="mt-1 text-xs text-slate-500">
              Source field: <code className="rounded bg-slate-100 px-1 py-0.5">weighted_concat_variance_pct</code> — share of total variance in the weighted 102-feature concatenated input matrix prior to Joint PCA.
            </p>
            {state.loading ? (
              <div className="flex h-64 items-center justify-center text-sm text-slate-500">
                Loading concatenated variance shares...
              </div>
            ) : varianceRows.length > 0 ? (
              <div className="mt-3 h-64 w-full">
                <ResponsiveContainer width="100%" height={256}>
                  <BarChart data={varianceRows} margin={{ top: 10, right: 16, left: 0, bottom: 8 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                    <XAxis dataKey="modality" tick={{ fontSize: 12, fill: '#334155' }} />
                    <YAxis domain={[0, 75]} unit="%" tick={{ fontSize: 12, fill: '#334155' }} />
                    <Tooltip formatter={(val) => [`${Number(val).toFixed(2)}%`, 'Concatenated Input Share']} />
                    <Bar dataKey="weighted_concat_variance_pct" radius={[4, 4, 0, 0]}>
                      {varianceRows.map((entry, idx) => (
                        <Cell key={entry.modality} fill={MODALITY_COLORS[idx % MODALITY_COLORS.length]} />
                      ))}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </div>
            ) : (
              <div className="flex h-64 items-center justify-center text-sm text-slate-500">
                Concatenated variance shares not stored.
              </div>
            )}
          </div>

          {/* Chart B: joint_pca_variance_share_pct */}
          <div className="rounded-lg border border-slate-200 bg-white p-4 shadow-sm">
            <h3 className="text-sm font-semibold text-slate-900">
              Chart B: Retained 25-PC Joint PCA Variance Share (%)
            </h3>
            <p className="mt-1 text-xs text-slate-500">
              Source field: <code className="rounded bg-slate-100 px-1 py-0.5">joint_pca_variance_share_pct</code> — modality contribution captured within the retained {activeSummary?.joint_pca_components ?? 25} joint principal components.
            </p>
            {state.loading ? (
              <div className="flex h-64 items-center justify-center text-sm text-slate-500">
                Loading Joint PCA variance shares...
              </div>
            ) : varianceRows.length > 0 ? (
              <div className="mt-3 h-64 w-full">
                <ResponsiveContainer width="100%" height={256}>
                  <BarChart data={varianceRows} margin={{ top: 10, right: 16, left: 0, bottom: 8 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                    <XAxis dataKey="modality" tick={{ fontSize: 12, fill: '#334155' }} />
                    <YAxis domain={[0, 75]} unit="%" tick={{ fontSize: 12, fill: '#334155' }} />
                    <Tooltip formatter={(val) => [`${Number(val).toFixed(2)}%`, 'Joint PCA Share']} />
                    <Bar dataKey="joint_pca_variance_share_pct" radius={[4, 4, 0, 0]}>
                      {varianceRows.map((entry, idx) => (
                        <Cell key={entry.modality} fill={MODALITY_COLORS[idx % MODALITY_COLORS.length]} />
                      ))}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </div>
            ) : (
              <div className="flex h-64 items-center justify-center text-sm text-slate-500">
                Joint PCA variance shares not stored.
              </div>
            )}
          </div>
        </div>

        {varianceRows.length > 0 && (
          <DataTable
            caption="Exact numeric comparison of concatenated input vs retained Joint PCA variance"
            columns={[
              { key: 'modality', header: 'Modality' },
              { key: 'dimensions', header: 'Block PCs', align: 'right', render: (r) => formatInteger(r.dimensions) },
              { key: 'weight', header: 'Scaling Weight', align: 'right', render: (r) => formatNumber(r.weight, 4) },
              {
                key: 'weighted_concat_variance_pct',
                header: 'Concatenated Input Share',
                align: 'right',
                render: (r) => formatPercentage(r.weighted_concat_variance_pct),
              },
              {
                key: 'joint_pca_variance_share_pct',
                header: 'Retained Joint PCA Share',
                align: 'right',
                render: (r) => formatPercentage(r.joint_pca_variance_share_pct),
              },
            ]}
            rows={varianceRows}
            rowKey={(r) => r.modality}
          />
        )}
      </section>

      <FigureViewer
        fileId="fig_pca_variance_scree"
        title="Modality-Specific PCA Explained Variance Scree Plot"
        caption="Precomputed Phase 2 figure served through GET /api/files/fig_pca_variance_scree."
      />

      <LimitationsPanel
        loading={state.loading}
        limitations={state.data?.limitations}
        sourceNote="/api/validation/summary"
      />
    </div>
  )
}
