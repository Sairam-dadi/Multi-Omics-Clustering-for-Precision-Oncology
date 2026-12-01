import { useEffect, useMemo, useState } from 'react'
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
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

export default function ValidationPage() {
  const { partition, resolvePartitionLabel, registerPartitionLabel } = usePartition()
  const [state, setState] = useState({ loading: true, data: null, error: null })

  useEffect(() => {
    const controller = new AbortController()
    let active = true

    async function loadValidation() {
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
          error: err?.detail || err?.message || 'Unable to load validation summary.',
        })
      }
    }

    loadValidation()
    return () => {
      active = false
      controller.abort()
    }
  }, [partition, registerPartitionLabel])

  const val = state.data
  const activeLabel = resolvePartitionLabel(partition, val)
  const isEqualVariance = partition === 'equal_variance'

  const svm = val?.single_vs_multiomics
  const comparisonRows = useMemo(() => {
    if (!svm?.comparison_table) return []
    // Never show CNV-weighted validation benchmark rows as equal-variance results
    if (isEqualVariance) {
      return svm.comparison_table.filter((r) =>
        String(r.representation || '').toLowerCase().includes('equal-variance'),
      )
    }
    return svm.comparison_table
  }, [svm, isEqualVariance])

  const kSweepRows = val?.early_fusion_kmeans_k2_to_k8 || null
  const algRows = val?.algorithm_comparison_k4 || null
  const consensusStab = val?.consensus_comparable_stability_k4 || null
  const eqMetrics = svm?.equal_variance_k4_metrics || null
  const hungarian = val?.equal_variance_partition_comparison?.hungarian_alignment
  const pam50 = val?.pam50_like_comparison
  const selAudit = val?.cluster_selection_audit

  const overlapRows = useMemo(() => {
    if (!hungarian?.overlap_table) return []
    return Object.entries(hungarian.overlap_table).map(([cnvName, cols]) => ({
      cnvSubgroup: cnvName.replace('Cluster', 'CNV-W Subgroup'),
      eq1: cols['1'] ?? cols[1] ?? 0,
      eq2: cols['2'] ?? cols[2] ?? 0,
      eq3: cols['3'] ?? cols[3] ?? 0,
      eq4: cols['4'] ?? cols[4] ?? 0,
      rowTotal:
        Number(cols['1'] ?? cols[1] ?? 0) +
        Number(cols['2'] ?? cols[2] ?? 0) +
        Number(cols['3'] ?? cols[3] ?? 0) +
        Number(cols['4'] ?? cols[4] ?? 0),
    }))
  }, [hungarian])

  const pam50DistRows = useMemo(() => {
    const dist = pam50?.provenance?.subtype_distribution
    if (!dist) return []
    const total = Object.values(dist).reduce((a, b) => a + Number(b || 0), 0)
    return Object.entries(dist).map(([subtype, count]) => ({
      subtype,
      count,
      share: total > 0 ? (Number(count) / total) * 100 : 0,
    }))
  }, [pam50])

  return (
    <div className="space-y-6">
      <PageHeader
        title="Validation & Sensitivity Analysis"
        description="Internal clustering geometry, bootstrap resampling stability, single-omics vs. multi-omics benchmarks, early-fusion weighting sensitivity, and exploratory PAM50-like provenance."
        partition={partition}
        partitionLabel={activeLabel}
        showPartition
      />

      {state.loading ? (
        <div className="rounded-lg border border-slate-200 bg-white p-6 text-center text-sm text-slate-500 shadow-sm">
          Loading validation summary...
        </div>
      ) : state.error ? (
        <NotStoredBanner title="Validation Data Notice" detail={state.error} />
      ) : val ? (
        <>
          {val.unavailable_sections_note && (
            <NotStoredBanner
              title="Partial Validation Scope for Equal-Variance Sensitivity"
              detail={val.unavailable_sections_note}
            />
          )}

          {/* Feature-Space Comparability Disclaimer */}
          <div className="rounded-lg border border-slate-300 bg-slate-100 p-4 text-xs leading-relaxed text-slate-800">
            <span className="font-semibold text-slate-900">Feature-Space Comparability Disclaimer: </span>
            {val.feature_space_disclaimer} Internal stability reflects algorithmic reproducibility under resampling rather than external biological or clinical validation.
          </div>

          {/* Equal-variance KPI view vs Single-vs-Multi-Omics Benchmark */}
          {isEqualVariance && eqMetrics ? (
            <section aria-label="Equal-Variance Partition Validation Metrics" className="space-y-4">
              <h2 className="text-base font-semibold text-slate-900">
                Stored Equal-Variance Sensitivity Metrics ({activeLabel})
              </h2>
              <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-5">
                <StatCard label="Silhouette Score" value={formatNumber(eqMetrics.silhouette_score)} sublabel={`${eqMetrics.dimensions} Joint PCs`} />
                <StatCard label="Davies–Bouldin" value={formatNumber(eqMetrics.davies_bouldin)} />
                <StatCard label="Calinski–Harabasz" value={formatNumber(eqMetrics.calinski_harabasz, 2)} />
                <StatCard
                  label="Bootstrap Stability ARI"
                  value={formatNumber(eqMetrics.stability_ari)}
                  sublabel={`SD: ${formatNumber(eqMetrics.stability_ari_std)}`}
                />
                <StatCard
                  label="PAM50-like ARI (Exploratory)"
                  value={formatNumber(eqMetrics.pam50_ari_exploratory)}
                  sublabel={`NMI: ${formatNumber(eqMetrics.pam50_nmi_exploratory)}`}
                />
              </div>
            </section>
          ) : (
            <section aria-label="Single-Omics vs Multi-Omics Comparison" className="space-y-4 rounded-lg border border-slate-200 bg-white p-4 shadow-sm">
              <div>
                <h2 className="text-base font-semibold text-slate-900">
                  Single-Omics vs. Multi-Omics Early Fusion Comparison (k = {val.k_selected})
                </h2>
                <p className="text-xs text-slate-600">
                  Metrics across differing subspace dimensionalities (12–30 single-omics PCs vs. 25 Joint PCs) are shown for context and are not directly comparable across feature spaces.
                </p>
              </div>

              {comparisonRows.length > 0 && (
                <>
                  <div className="h-72 w-full">
                    <ResponsiveContainer width="100%" height={288}>
                      <BarChart data={comparisonRows} margin={{ top: 10, right: 16, left: 0, bottom: 28 }}>
                        <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                        <XAxis
                          dataKey="representation"
                          tick={{ fontSize: 10, fill: '#334155' }}
                          interval={0}
                          angle={-12}
                          textAnchor="end"
                          height={58}
                        />
                        <YAxis domain={[0, 1]} tick={{ fontSize: 11, fill: '#334155' }} />
                        <Tooltip formatter={(v) => formatNumber(v, 4)} />
                        <Legend verticalAlign="top" height={32} wrapperStyle={{ fontSize: '12px' }} />
                        <Bar dataKey="silhouette_score" name="Silhouette" fill="#334155" isAnimationActive={false} />
                        <Bar dataKey="stability_ari" name="Bootstrap Stability ARI" fill="#64748b" isAnimationActive={false} />
                        <Bar dataKey="pam50_ari_exploratory" name="PAM50-like ARI (Exploratory)" fill="#94a3b8" isAnimationActive={false} />
                      </BarChart>
                    </ResponsiveContainer>
                  </div>

                  <DataTable
                    caption="Single-omics vs multi-omics evaluation metrics"
                    columns={[
                      { key: 'representation', header: 'Representation' },
                      { key: 'dimensions', header: 'Dims', align: 'right', render: (r) => formatInteger(r.dimensions) },
                      { key: 'silhouette_score', header: 'Silhouette', align: 'right', render: (r) => formatNumber(r.silhouette_score) },
                      { key: 'davies_bouldin', header: 'Davies–Bouldin', align: 'right', render: (r) => formatNumber(r.davies_bouldin) },
                      { key: 'calinski_harabasz', header: 'Calinski–Harabasz', align: 'right', render: (r) => formatNumber(r.calinski_harabasz, 2) },
                      { key: 'stability_ari', header: 'Bootstrap ARI', align: 'right', render: (r) => formatNumber(r.stability_ari) },
                      { key: 'pam50_ari_exploratory', header: 'PAM50-like ARI', align: 'right', render: (r) => formatNumber(r.pam50_ari_exploratory) },
                      { key: 'cluster_sizes_str', header: 'Subgroup Sizes' },
                    ]}
                    rows={comparisonRows}
                    rowKey={(r) => r.representation}
                  />
                </>
              )}
            </section>
          )}

          {/* Clustering Algorithm Comparison & Consensus Stability (or Not Stored under equal_variance) */}
          <section aria-label="Clustering Algorithm Comparison" className="space-y-4">
            <h2 className="text-base font-semibold text-slate-900">
              Clustering Algorithm Comparison &amp; Comparable Resampling Stability (k = {val.k_selected})
            </h2>
            {algRows ? (
              <div className="space-y-4">
                <DataTable
                  caption="Clustering algorithms evaluated across Early Fusion and SNF spaces"
                  columns={[
                    { key: 'strategy', header: 'Integration Space' },
                    { key: 'algorithm', header: 'Algorithm' },
                    { key: 'silhouette_score', header: 'Silhouette', align: 'right', render: (r) => formatNumber(r.silhouette_score) },
                    { key: 'davies_bouldin', header: 'Davies–Bouldin', align: 'right', render: (r) => formatNumber(r.davies_bouldin) },
                    { key: 'calinski_harabasz', header: 'CH Index', align: 'right', render: (r) => formatNumber(r.calinski_harabasz, 2) },
                    { key: 'stability_metric', header: 'Stored Stability Metric', align: 'right', render: (r) => formatNumber(r.stability_metric) },
                    { key: 'stability_metric_note', header: 'Metric Type' },
                    { key: 'pam50_ari_exploratory', header: 'PAM50-like ARI', align: 'right', render: (r) => formatNumber(r.pam50_ari_exploratory) },
                    { key: 'cluster_sizes_str', header: 'Subgroup Sizes' },
                  ]}
                  rows={algRows}
                  rowKey={(r) => `${r.strategy}_${r.algorithm}`}
                />

                {consensusStab && (
                  <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
                    {Object.entries(consensusStab).map(([strategyName, cs]) => (
                      <div key={strategyName} className="rounded-lg border border-slate-200 bg-white p-4 shadow-sm">
                        <h3 className="text-sm font-semibold text-slate-900">
                          Consensus Clustering Comparable Stability — {strategyName.replace(/_/g, ' ')}
                        </h3>
                        <p className="mt-1 text-xs text-slate-600">
                          Comparable bootstrap resampling ARI ({cs.n_comparisons} pairwise comparisons) reported separately from Consensus CDF AUC.
                        </p>
                        <div className="mt-2.5 grid grid-cols-3 gap-2 text-xs tabular-nums">
                          <div className="rounded bg-slate-50 p-2">
                            <span className="block text-slate-500">Mean Stability ARI</span>
                            <span className="font-semibold text-slate-900">{formatNumber(cs.mean_stability_ari)}</span>
                          </div>
                          <div className="rounded bg-slate-50 p-2">
                            <span className="block text-slate-500">Range (Min–Max)</span>
                            <span className="font-medium text-slate-800">{formatNumber(cs.min_stability_ari)}–{formatNumber(cs.max_stability_ari)}</span>
                          </div>
                          <div className="rounded bg-slate-50 p-2">
                            <span className="block text-slate-500">Internal CDF AUC</span>
                            <span className="font-semibold text-slate-900">{formatNumber(cs.cdf_auc)}</span>
                          </div>
                        </div>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            ) : (
              <NotStoredBanner
                title="Algorithm Comparison & Consensus Stability Not Stored"
                detail="Multi-algorithm comparisons (Hierarchical, Spectral, Consensus) and Consensus CDF AUC / bootstrap stability are Not stored for Equal-variance early fusion (sensitivity) and are not recomputed."
              />
            )}
          </section>

          {/* k-Selection Results (k=2..8) */}
          <section aria-label="Cluster Count Selection Audit" className="space-y-4 rounded-lg border border-slate-200 bg-white p-4 shadow-sm">
            <div>
              <h2 className="text-base font-semibold text-slate-900">
                Subgroup Count (k = 2..8) Selection Audit
              </h2>
              {selAudit?.selection_criteria_explanation && (
                <p className="mt-1 text-xs leading-relaxed text-slate-700">
                  {selAudit.selection_criteria_explanation}
                </p>
              )}
              {selAudit?.methodological_limitation_disclosure && (
                <p className="mt-2 rounded border border-slate-200 bg-slate-50 p-2.5 text-xs text-slate-700">
                  {selAudit.methodological_limitation_disclosure}
                </p>
              )}
            </div>

            {kSweepRows ? (
              <>
                <div className="h-64 w-full">
                  <ResponsiveContainer width="100%" height={256}>
                    <LineChart data={kSweepRows} margin={{ top: 10, right: 16, left: 0, bottom: 8 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                      <XAxis dataKey="k" tick={{ fontSize: 12, fill: '#334155' }} />
                      <YAxis domain={[0, 1]} tick={{ fontSize: 12, fill: '#334155' }} />
                      <Tooltip formatter={(v) => formatNumber(v, 4)} />
                      <Legend verticalAlign="top" height={30} wrapperStyle={{ fontSize: '12px' }} />
                      <Line type="monotone" dataKey="silhouette_score" name="Silhouette" stroke="#0f172a" strokeWidth={2} isAnimationActive={false} />
                      <Line type="monotone" dataKey="stability_ari" name="Bootstrap Stability ARI" stroke="#475569" strokeWidth={2} isAnimationActive={false} />
                      <Line type="monotone" dataKey="pam50_ari" name="PAM50-like ARI (Exploratory)" stroke="#94a3b8" strokeDasharray="4 4" strokeWidth={2} isAnimationActive={false} />
                    </LineChart>
                  </ResponsiveContainer>
                </div>

                <DataTable
                  caption="Early Fusion K-Means evaluation across k=2..8"
                  columns={[
                    { key: 'k', header: 'k', align: 'right' },
                    { key: 'silhouette_score', header: 'Silhouette', align: 'right', render: (r) => formatNumber(r.silhouette_score) },
                    { key: 'davies_bouldin', header: 'Davies–Bouldin', align: 'right', render: (r) => formatNumber(r.davies_bouldin) },
                    { key: 'calinski_harabasz', header: 'CH Index', align: 'right', render: (r) => formatNumber(r.calinski_harabasz, 2) },
                    { key: 'stability_ari', header: 'Stability ARI', align: 'right', render: (r) => formatNumber(r.stability_ari) },
                    { key: 'pam50_ari', header: 'PAM50-like ARI', align: 'right', render: (r) => formatNumber(r.pam50_ari) },
                    { key: 'pam50_nmi', header: 'PAM50-like NMI', align: 'right', render: (r) => formatNumber(r.pam50_nmi) },
                    { key: 'cluster_sizes_str', header: 'Subgroup Sizes' },
                  ]}
                  rows={kSweepRows}
                  rowKey={(r) => r.k}
                />
              </>
            ) : (
              <NotStoredBanner
                title="k=2..8 Sweep Not Stored for Equal-Variance"
                detail="Parameter sweeps across k=2..8 were executed only for the primary CNV-weighted partition and are Not stored for equal-variance sensitivity."
              />
            )}
          </section>

          {/* Early-Fusion Sensitivity & Hungarian Alignment */}
          {hungarian && (
            <section aria-label="Early-Fusion Sensitivity and Hungarian Overlap" className="space-y-4 rounded-lg border border-slate-200 bg-white p-4 shadow-sm">
              <div>
                <h2 className="text-base font-semibold text-slate-900">
                  Early-Fusion Weighting Sensitivity &amp; Hungarian Alignment
                </h2>
                <p className="mt-1 text-xs text-slate-600">
                  Optimal 1-to-1 permutation alignment matched{' '}
                  <span className="font-semibold text-slate-900 tabular-nums">
                    {formatInteger(hungarian.matched_patients)} / 612 patients ({formatPercentage(hungarian.agreement_pct)})
                  </span>{' '}
                  with partition concordance <span className="font-semibold tabular-nums">ARI = {formatNumber(hungarian.ari)}</span> between CNV-weighted baseline and Equal-variance sensitivity.
                </p>
              </div>

              {svm?.early_fusion_weighting_audit?.imbalance_finding && (
                <p className="rounded border border-slate-200 bg-slate-50 p-2.5 text-xs text-slate-700">
                  {svm.early_fusion_weighting_audit.imbalance_finding}
                </p>
              )}

              <DataTable
                caption="Hungarian-aligned cross-tabulation between CNV-weighted and equal-variance partitions"
                columns={[
                  { key: 'cnvSubgroup', header: 'CNV-Weighted \\ Equal-Var Aligned' },
                  { key: 'eq1', header: 'EqVar Subgroup 1', align: 'right' },
                  { key: 'eq2', header: 'EqVar Subgroup 2', align: 'right' },
                  { key: 'eq3', header: 'EqVar Subgroup 3', align: 'right' },
                  { key: 'eq4', header: 'EqVar Subgroup 4', align: 'right' },
                  { key: 'rowTotal', header: 'Row Total', align: 'right' },
                ]}
                rows={overlapRows}
                rowKey={(r) => r.cnvSubgroup}
              />
            </section>
          )}

          {/* Exploratory PAM50-like Provenance */}
          {pam50 && (
            <section aria-label="Exploratory PAM50-like Comparator Provenance" className="space-y-3 rounded-lg border border-slate-200 bg-white p-4 shadow-sm">
              <h2 className="text-base font-semibold text-slate-900">
                Exploratory PAM50-like Comparator Provenance (RNA-Derived Only)
              </h2>
              <p className="rounded border border-slate-300 bg-slate-100 p-3 text-xs leading-relaxed text-slate-800">
                {pam50.important_notice}
              </p>
              <div className="grid grid-cols-1 gap-3 text-xs text-slate-700 md:grid-cols-2">
                <div>
                  <span className="font-semibold text-slate-900">Official Clinical TSV Presence:</span>{' '}
                  {pam50.provenance?.present_in_clinical_tsv ? 'Present' : 'Absent (confirmed absent from GDC clinical.tsv)'}
                </div>
                <div>
                  <span className="font-semibold text-slate-900">Implementation:</span>{' '}
                  {pam50.provenance?.computed_by_module}
                </div>
                <div>
                  <span className="font-semibold text-slate-900">Centroid Source:</span>{' '}
                  {pam50.provenance?.signature}
                </div>
                <div>
                  <span className="font-semibold text-slate-900">Method:</span>{' '}
                  {pam50.provenance?.normalization_and_assignment}
                </div>
              </div>
              {pam50DistRows.length > 0 && (
                <DataTable
                  caption="Exploratory PAM50-like RNA comparator cohort distribution"
                  columns={[
                    { key: 'subtype', header: 'Exploratory PAM50-like Label' },
                    { key: 'count', header: 'Patients', align: 'right', render: (r) => formatInteger(r.count) },
                    { key: 'share', header: 'Cohort Share', align: 'right', render: (r) => formatPercentage(r.share) },
                  ]}
                  rows={pam50DistRows}
                  rowKey={(r) => r.subtype}
                />
              )}
            </section>
          )}

          {/* Precomputed Validation Figures */}
          {!isEqualVariance ? (
            <section aria-label="Validation Benchmark Figures" className="grid grid-cols-1 gap-6 lg:grid-cols-2">
              <FigureViewer
                fileId="fig_single_vs_multiomics_comparison"
                title="Single-Omics vs. Multi-Omics Benchmark (k=4)"
                caption="Precomputed Phase 3 validation figure comparing single-omics PCA subspaces and multi-omics early fusion."
              />
              <FigureViewer
                fileId="fig_clustering_metrics_comparison"
                title="Clustering Metrics Comparison Across k = 2..8"
                caption="CNV-weighted early fusion geometric separation and stability sweep across k=2..8."
              />
            </section>
          ) : (
            <FigureViewer
              fileId="fig_fusion_sensitivity_km_comparison"
              title="Equal-Variance Sensitivity Comparison Figure"
              caption="Stored sensitivity comparison against CNV-weighted early fusion."
            />
          )}
        </>
      ) : null}

      <LimitationsPanel
        loading={state.loading}
        limitations={val?.limitations}
        sourceNote="/api/validation/summary"
      />
    </div>
  )
}
