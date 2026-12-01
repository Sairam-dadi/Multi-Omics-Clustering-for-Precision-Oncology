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
import { fetchClusterSummary, fetchSurvivalSummary } from '../api/endpoints.js'
import { usePartition } from '../context/PartitionContext.jsx'
import PageHeader from '../components/layout/PageHeader.jsx'
import StatCard from '../components/common/StatCard.jsx'
import DataTable from '../components/common/DataTable.jsx'
import LimitationsPanel from '../components/common/LimitationsPanel.jsx'
import NotStoredBanner from '../components/common/NotStoredBanner.jsx'
import {
  formatEstimateWithCI,
  formatInteger,
  formatNumber,
  formatPercentage,
  formatPValue,
  formatRMST,
} from '../utils/formatters.js'

const SUBGROUP_BAR_COLORS = ['#334155', '#475569', '#64748b', '#94a3b8']

export default function DashboardPage() {
  const {
    partition,
    resolvePartitionLabel,
    registerPartitionLabel,
    metadata,
    health,
    bootError,
  } = usePartition()

  const [state, setState] = useState({
    loading: true,
    clusterData: null,
    survivalData: null,
    error: null,
  })

  useEffect(() => {
    const controller = new AbortController()
    let active = true

    async function loadDashboard() {
      setState({ loading: true, clusterData: null, survivalData: null, error: null })
      try {
        const [cRes, sRes] = await Promise.all([
          fetchClusterSummary(partition, { signal: controller.signal }),
          fetchSurvivalSummary(partition, { signal: controller.signal }),
        ])
        if (!active) return

        if (cRes.ok) {
          registerPartitionLabel(cRes.data.partition, cRes.data.partition_label)
        }
        if (sRes.ok) {
          registerPartitionLabel(sRes.data.partition, sRes.data.partition_label)
        }

        setState({
          loading: false,
          clusterData: cRes.ok ? cRes.data : null,
          survivalData: sRes.ok ? sRes.data : null,
          error: !cRes.ok ? cRes.detail : !sRes.ok ? sRes.detail : null,
        })
      } catch (err) {
        if (!active || err?.name === 'AbortError') return
        setState({
          loading: false,
          clusterData: null,
          survivalData: null,
          error: err?.detail || err?.message || 'Unable to load dashboard summary.',
        })
      }
    }

    loadDashboard()
    return () => {
      active = false
      controller.abort()
    }
  }, [partition, registerPartitionLabel])

  const activeLabel = resolvePartitionLabel(
    partition,
    state.clusterData || state.survivalData,
  )
  const cohortSizes = metadata?.cohort_sizes
  const overallSurv = state.survivalData?.overall_cohort
  const rmst = formatRMST(overallSurv?.rmst_5year)
  const logrank = state.survivalData?.logrank_testing?.overall_multivariate_test

  const mergedLimitations = (() => {
    const combined = [
      ...(Array.isArray(state.clusterData?.limitations) ? state.clusterData.limitations : []),
      ...(Array.isArray(state.survivalData?.limitations) ? state.survivalData.limitations : []),
    ]
    return combined.length > 0 ? Array.from(new Set(combined)) : null
  })()

  const subgroupChartData = (state.clusterData?.cluster_sizes || []).map((item) => ({
    name: item.cluster_id.replace('Cluster', 'Molecular Subgroup'),
    size: item.size,
    percentage: item.percentage,
  }))

  const milestoneRows = overallSurv?.milestone_survival
    ? ['1_year', '3_year', '5_year']
        .filter((k) => overallSurv.milestone_survival[k])
        .map((k) => {
          const m = overallSurv.milestone_survival[k]
          return {
            milestone: k.replace('_', '-'),
            days: m.days,
            probability: formatEstimateWithCI(
              m.survival_probability,
              m.ci_95_lower,
              m.ci_95_upper,
              4,
            ),
            n_at_risk: m.n_at_risk,
          }
        })
    : []

  return (
    <div className="space-y-6">
      <PageHeader
        title="Multi-Omics Clustering for Precision Oncology"
        description="Official Academic Title: Integrative Analysis of Multi-Omics Data for Cancer Heterogeneity and Clinical Outcome Prediction. All findings below are exploratory research outputs derived from precomputed backend analyses."
        partition={partition}
        partitionLabel={activeLabel}
        showPartition
      />

      {(bootError || state.error) && (
        <NotStoredBanner
          title="Backend Data Notice"
          detail={bootError || state.error}
        />
      )}

      {/* Exploratory Study Identity & Cohort Overview */}
      <section aria-label="Study and Cohort Overview" className="space-y-3">
        <div className="rounded-lg border border-slate-200 bg-white p-4 shadow-sm">
          <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
            <div>
              <p className="text-xs font-medium uppercase tracking-wide text-slate-500">
                Dataset
              </p>
              <p className="mt-1 text-sm font-semibold text-slate-900">
                {metadata?.dataset_name || 'TCGA-BRCA'}
              </p>
            </div>
            <div>
              <p className="text-xs font-medium uppercase tracking-wide text-slate-500">
                Omics Layers Integrated
              </p>
              <p className="mt-1 text-sm font-medium text-slate-800">
                {Array.isArray(metadata?.omics_modalities)
                  ? metadata.omics_modalities.join(' · ')
                  : 'Loading...'}
              </p>
            </div>
            <div>
              <p className="text-xs font-medium uppercase tracking-wide text-slate-500">
                Backend Status
              </p>
              <p className="mt-1 text-sm font-medium text-slate-800">
                {health?.status ? `${health.status} (v${health.app_version})` : 'Checking...'}
              </p>
            </div>
          </div>
        </div>

        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
          <StatCard
            label="Primary 4-Omics Cohort"
            value={formatInteger(cohortSizes?.four_omics_primary)}
            sublabel="RNA + miRNA + Methylation + CNV"
            footnote="Primary cohort used for clustering and downstream analyses."
          />
          <StatCard
            label="3-Omics Cohort (Metadata Only)"
            value={formatInteger(cohortSizes?.three_omics_comparison)}
            sublabel="RNA + miRNA + CNV intersection"
            footnote="Cohort metadata count only; not a separate survival/clustering cohort here."
          />
          <StatCard
            label="Survival Cohort Evaluable"
            value={formatInteger(cohortSizes?.survival_evaluable)}
            sublabel={`${formatInteger(cohortSizes?.observed_death_events)} observed death events`}
            footnote={`${formatInteger(cohortSizes?.survival_missing_excluded)} missing OS excluded; ${formatInteger(cohortSizes?.zero_day_records_preserved)} zero-day records preserved.`}
          />
          <StatCard
            label="Molecular Subgroups (k)"
            value={state.clusterData ? formatInteger(state.clusterData.k) : 'Loading...'}
            sublabel={activeLabel}
            footnote="Exploratory k=4 reference configuration."
          />
        </div>
      </section>

      {/* Headline Clustering & Survival Metrics */}
      <section aria-label="Headline Clustering and Survival Metrics" className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <div className="rounded-lg border border-slate-200 bg-white p-4 shadow-sm">
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="text-base font-semibold text-slate-900">
                Molecular Subgroup Distribution
              </h2>
              <p className="text-xs text-slate-500">{activeLabel}</p>
            </div>
            {state.clusterData?.metrics && (
              <div className="text-right text-xs text-slate-600 tabular-nums">
                <span>Silhouette: {formatNumber(state.clusterData.metrics.silhouette_score)}</span>
                <span className="mx-1.5">·</span>
                <span>Stability ARI: {formatNumber(state.clusterData.metrics.bootstrap_stability_ari)}</span>
              </div>
            )}
          </div>

          {state.loading ? (
            <div className="flex h-64 items-center justify-center text-sm text-slate-500">
              Loading molecular subgroup counts...
            </div>
          ) : subgroupChartData.length > 0 ? (
            <div className="h-64 w-full">
              <ResponsiveContainer width="100%" height={256}>
                <BarChart data={subgroupChartData} margin={{ top: 10, right: 16, left: 0, bottom: 8 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                  <XAxis dataKey="name" tick={{ fontSize: 12, fill: '#334155' }} />
                  <YAxis tick={{ fontSize: 12, fill: '#334155' }} />
                  <Tooltip
                    formatter={(val, _name, item) => [
                      `${val} patients (${formatPercentage(item?.payload?.percentage)})`,
                      'Subgroup Size',
                    ]}
                  />
                  <Bar dataKey="size" radius={[4, 4, 0, 0]}>
                    {subgroupChartData.map((entry, idx) => (
                      <Cell key={entry.name} fill={SUBGROUP_BAR_COLORS[idx % SUBGROUP_BAR_COLORS.length]} />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          ) : (
            <div className="flex h-64 items-center justify-center text-sm text-slate-500">
              Molecular subgroup counts unavailable.
            </div>
          )}

          {state.clusterData?.metrics && (
            <div className="mt-3 grid grid-cols-2 gap-2 border-t border-slate-100 pt-3 text-xs text-slate-600 sm:grid-cols-3">
              <div>
                <span className="text-slate-500">Davies–Bouldin:</span>{' '}
                <span className="font-medium tabular-nums">
                  {formatNumber(state.clusterData.metrics.davies_bouldin)}
                </span>
              </div>
              <div>
                <span className="text-slate-500">Calinski–Harabasz:</span>{' '}
                <span className="font-medium tabular-nums">
                  {formatNumber(state.clusterData.metrics.calinski_harabasz, 2)}
                </span>
              </div>
              <div>
                <span className="text-slate-500">PAM50-like ARI (exploratory):</span>{' '}
                <span className="font-medium tabular-nums">
                  {formatNumber(state.clusterData.metrics.exploratory_pam50_ari)}
                </span>
              </div>
            </div>
          )}
        </div>

        <div className="space-y-4 rounded-lg border border-slate-200 bg-white p-4 shadow-sm">
          <div>
            <h2 className="text-base font-semibold text-slate-900">
              Overall Survival Summary (Exploratory)
            </h2>
            <p className="text-xs text-slate-500">{activeLabel}</p>
          </div>

          {state.loading ? (
            <div className="flex h-48 items-center justify-center text-sm text-slate-500">
              Loading survival summary...
            </div>
          ) : state.survivalData ? (
            <>
              <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
                <div className="rounded-md border border-slate-200 bg-slate-50 p-3">
                  <p className="text-xs font-medium text-slate-500">
                    Cohort 5-Year RMST ({rmst.horizonFormatted})
                  </p>
                  <p className="mt-1 text-sm font-semibold tabular-nums text-slate-900">
                    {rmst.summaryText}
                  </p>
                </div>
                <div className="rounded-md border border-slate-200 bg-slate-50 p-3">
                  <p className="text-xs font-medium text-slate-500">
                    Multivariate Log-Rank Test (df={logrank?.degrees_of_freedom ?? '—'})
                  </p>
                  <p className="mt-1 text-sm font-semibold tabular-nums text-slate-900">
                    χ² = {formatNumber(logrank?.test_statistic_chi2)} (raw p ={' '}
                    {formatPValue(logrank?.p_value)})
                  </p>
                  <p className="mt-0.5 text-xs text-slate-600">
                    {logrank?.is_significant ? 'p < 0.05' : 'Not statistically significant (p >= 0.05)'}
                  </p>
                </div>
              </div>

              <DataTable
                caption="Overall cohort survival milestone probabilities"
                columns={[
                  { key: 'milestone', header: 'Milestone' },
                  { key: 'probability', header: 'Survival Probability [95% CI]' },
                  { key: 'n_at_risk', header: 'At Risk', align: 'right', render: (r) => formatInteger(r.n_at_risk) },
                ]}
                rows={milestoneRows}
                rowKey={(r) => r.milestone}
              />

              <p className="text-xs leading-relaxed text-slate-600">
                {state.survivalData.survival_significance_note}
              </p>
            </>
          ) : (
            <div className="text-sm text-slate-500">Survival summary unavailable.</div>
          )}
        </div>
      </section>

      <LimitationsPanel
        loading={state.loading}
        limitations={mergedLimitations}
        sourceNote="/api/clusters/summary & /api/survival/summary"
      />
    </div>
  )
}
