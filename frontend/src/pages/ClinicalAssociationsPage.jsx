import { useEffect, useMemo, useState } from 'react'
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import { fetchClinicalAssociations } from '../api/endpoints.js'
import { usePartition } from '../context/PartitionContext.jsx'
import PageHeader from '../components/layout/PageHeader.jsx'
import StatCard from '../components/common/StatCard.jsx'
import DataTable from '../components/common/DataTable.jsx'
import FigureViewer from '../components/common/FigureViewer.jsx'
import LimitationsPanel from '../components/common/LimitationsPanel.jsx'
import NotStoredBanner from '../components/common/NotStoredBanner.jsx'
import {
  formatInteger,
  formatNumber,
  formatPercentage,
  formatPValue,
  formatStatisticalComparison,
  normalizeMultipleTestingFamily,
} from '../utils/formatters.js'

const STACK_COLORS = ['#1e293b', '#475569', '#94a3b8', '#cbd5e1', '#e2e8f0']

function buildContingencyRows(assocObj) {
  if (!assocObj?.contingency_table) return []
  const clusters = ['Cluster_1', 'Cluster_2', 'Cluster_3', 'Cluster_4']
  const pctTable = assocObj.percentages_within_cluster || {}
  return Object.entries(assocObj.contingency_table).map(([category, counts]) => {
    const row = { category, total: assocObj.category_totals?.[category] ?? null }
    clusters.forEach((cKey) => {
      const n = counts?.[cKey]
      const pct = pctTable?.[category]?.[cKey]
      row[cKey] =
        n !== undefined && pct !== undefined
          ? `${n} (${Number(pct).toFixed(1)}%)`
          : n !== undefined
            ? String(n)
            : 'Not stored'
    })
    return row
  })
}

function buildClusterStackedPctData(assocObj) {
  if (!assocObj?.percentages_within_cluster) return { chartData: [], categories: [] }
  const clusters = ['Cluster_1', 'Cluster_2', 'Cluster_3', 'Cluster_4']
  const categories = Object.keys(assocObj.percentages_within_cluster)
  const chartData = clusters.map((cKey) => {
    const row = { subgroup: cKey.replace('Cluster_', 'Subgroup ') }
    categories.forEach((cat) => {
      row[cat] = assocObj.percentages_within_cluster[cat]?.[cKey] ?? 0
    })
    return row
  })
  return { chartData, categories }
}

function CategoricalAssociationCard({ title, assocObj, fallbackFdr = null }) {
  if (!assocObj) {
    return (
      <NotStoredBanner
        title={`${title} Not Stored`}
        detail={`${title} was not computed or stored for the active partition.`}
      />
    )
  }

  const rawP = assocObj.p_value
  const fdrP = assocObj.fdr_adjusted_p_value !== undefined ? assocObj.fdr_adjusted_p_value : fallbackFdr
  const stats = formatStatisticalComparison(rawP, fdrP)
  const rows = buildContingencyRows(assocObj)
  const { chartData, categories } = buildClusterStackedPctData(assocObj)

  return (
    <section className="space-y-4 rounded-lg border border-slate-200 bg-white p-4 shadow-sm">
      <div className="flex flex-wrap items-start justify-between gap-2">
        <div>
          <h2 className="text-base font-semibold text-slate-900">{title}</h2>
          <p className="mt-0.5 text-xs text-slate-600">
            Test: {assocObj.test_used} | Analyzed N = {formatInteger(assocObj.analyzed_patients)} of{' '}
            {formatInteger(assocObj.total_patients)} ({formatInteger(assocObj.excluded_patients_missing_or_unknown)} excluded)
          </p>
        </div>
        <span className="rounded border border-slate-200 bg-slate-50 px-2.5 py-1 text-xs font-medium text-slate-700">
          {assocObj.effect_size_interpretation || 'Effect Size'} (V = {formatNumber(assocObj.cramers_v, 4)})
        </span>
      </div>

      <div className="grid grid-cols-2 gap-3 sm:grid-cols-5">
        <div className="rounded border border-slate-100 bg-slate-50 p-2.5">
          <p className="text-[11px] uppercase text-slate-500">Chi-Square (df={assocObj.degrees_of_freedom})</p>
          <p className="mt-0.5 text-sm font-semibold tabular-nums text-slate-900">
            {formatNumber(assocObj.chi2_statistic, 4)}
          </p>
        </div>
        <div className="rounded border border-slate-100 bg-slate-50 p-2.5">
          <p className="text-[11px] uppercase text-slate-500">Raw p-value</p>
          <p className="mt-0.5 text-sm font-semibold tabular-nums text-slate-900">{stats.rawFormatted}</p>
        </div>
        <div className="rounded border border-slate-100 bg-slate-50 p-2.5">
          <p className="text-[11px] uppercase text-slate-500">BH-FDR Adjusted p</p>
          <p className="mt-0.5 text-sm font-semibold tabular-nums text-slate-900">
            {fdrP !== null && fdrP !== undefined ? stats.fdrFormatted : 'Not in family'}
          </p>
        </div>
        <div className="rounded border border-slate-100 bg-slate-50 p-2.5">
          <p className="text-[11px] uppercase text-slate-500">Cramér&apos;s V</p>
          <p className="mt-0.5 text-sm font-semibold tabular-nums text-slate-900">{formatNumber(assocObj.cramers_v, 4)}</p>
        </div>
        <div className="rounded border border-slate-100 bg-slate-50 p-2.5">
          <p className="text-[11px] uppercase text-slate-500">Cochran Check</p>
          <p className="mt-0.5 text-xs font-medium text-slate-800">
            {assocObj.cochran_assumption_passed ? 'Passed' : 'Sparse cells present'} (
            {formatPercentage(assocObj.cells_with_expected_under_5_pct, 1)} &lt; 5)
          </p>
        </div>
      </div>

      {assocObj.monte_carlo_permutation_p_value_5000 !== undefined && (
        <p className="text-xs text-slate-600">
          Monte Carlo permutation p-value (5,000 resamples):{' '}
          <span className="font-medium tabular-nums">
            {formatPValue(assocObj.monte_carlo_permutation_p_value_5000)}
          </span>
        </p>
      )}

      {chartData.length > 0 && categories.length > 0 && (
        <div className="h-64 w-full">
          <ResponsiveContainer width="100%" height={256}>
            <BarChart data={chartData} margin={{ top: 10, right: 16, left: 0, bottom: 8 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
              <XAxis dataKey="subgroup" tick={{ fontSize: 12, fill: '#334155' }} />
              <YAxis domain={[0, 100]} unit="%" tick={{ fontSize: 12, fill: '#334155' }} />
              <Tooltip formatter={(val) => `${Number(val).toFixed(2)}%`} />
              <Legend wrapperStyle={{ fontSize: '12px' }} />
              {categories.map((cat, idx) => (
                <Bar
                  key={cat}
                  dataKey={cat}
                  stackId="pct"
                  fill={STACK_COLORS[idx % STACK_COLORS.length]}
                  isAnimationActive={false}
                />
              ))}
            </BarChart>
          </ResponsiveContainer>
        </div>
      )}

      <DataTable
        caption={`${title} contingency distribution`}
        columns={[
          { key: 'category', header: 'Category' },
          { key: 'Cluster_1', header: 'Molecular Subgroup 1' },
          { key: 'Cluster_2', header: 'Molecular Subgroup 2' },
          { key: 'Cluster_3', header: 'Molecular Subgroup 3' },
          { key: 'Cluster_4', header: 'Molecular Subgroup 4' },
          { key: 'total', header: 'Total', align: 'right', render: (r) => formatInteger(r.total) },
        ]}
        rows={rows}
        rowKey={(r) => r.category}
      />
    </section>
  )
}

export default function ClinicalAssociationsPage() {
  const { partition, resolvePartitionLabel, registerPartitionLabel } = usePartition()
  const [state, setState] = useState({ loading: true, data: null, error: null })

  useEffect(() => {
    const controller = new AbortController()
    let active = true

    async function loadClinical() {
      setState({ loading: true, data: null, error: null })
      try {
        const res = await fetchClinicalAssociations(partition, { signal: controller.signal })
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
          error: err?.detail || err?.message || 'Unable to load clinical associations.',
        })
      }
    }

    loadClinical()
    return () => {
      active = false
      controller.abort()
    }
  }, [partition, registerPartitionLabel])

  const clin = state.data
  const activeLabel = resolvePartitionLabel(partition, clin)

  const familyRows = useMemo(() => {
    const normalized = normalizeMultipleTestingFamily(clin?.multiple_testing_family)
    return normalized.map((item) => {
      const comp = formatStatisticalComparison(item.rawP, item.fdrP)
      return {
        testName: item.testName,
        rawP: comp.rawFormatted,
        fdrP: comp.fdrFormatted,
        threshold: comp.fdrThresholdNote,
      }
    })
  }, [clin])

  // Extract equal-variance FDR values from normalized family if not nested on individual sub-objects
  const fdrLookup = useMemo(() => {
    const map = {}
    normalizeMultipleTestingFamily(clin?.multiple_testing_family).forEach((item) => {
      map[item.testName.toLowerCase()] = item.fdrP
    })
    return map
  }, [clin])

  const ageObj = clin?.age_at_diagnosis
  const ageKw = ageObj?.nonparametric_kruskal_wallis
  const ageAnova = ageObj?.parametric_anova
  const ageFdr =
    ageKw?.fdr_adjusted_p_value !== undefined
      ? ageKw.fdr_adjusted_p_value
      : fdrLookup['age kruskal wallis']
  const ageComp = formatStatisticalComparison(ageKw?.p_value, ageFdr)

  const ageGroupRows = useMemo(() => {
    if (!ageObj?.group_statistics) return []
    return Object.entries(ageObj.group_statistics).map(([k, stats]) => ({
      subgroup: k.replace('Cluster_', 'Molecular Subgroup '),
      ...stats,
    }))
  }, [ageObj])

  return (
    <div className="space-y-6">
      <PageHeader
        title="Clinical Associations"
        description="Associations between discovered molecular subgroups and AJCC pathologic stage, histological classification, and age at diagnosis with raw and Benjamini-Hochberg FDR-adjusted p-values."
        partition={partition}
        partitionLabel={activeLabel}
        showPartition
      />

      {state.error && <NotStoredBanner title="Clinical Associations Notice" detail={state.error} />}

      {clin && (
        <>
          {/* 4-Test Multiple Testing Family */}
          <section aria-label="Multiple Testing Family Summary" className="space-y-3">
            <div>
              <h2 className="text-base font-semibold text-slate-900">
                Primary 4-Test Hypothesis Family ({clin.fdr_method})
              </h2>
              <p className="text-xs text-slate-600">
                Statistical significance (p-value) is reported alongside practical effect magnitude (Cramér&apos;s V or ε²). Effect size alone does not establish statistical significance, and p-values do not establish clinical importance.
              </p>
            </div>
            <DataTable
              caption="Raw and BH-FDR adjusted p-values across primary hypothesis family"
              columns={[
                { key: 'testName', header: 'Hypothesis Test' },
                { key: 'rawP', header: 'Raw p-value', align: 'right' },
                { key: 'fdrP', header: 'BH-FDR Adjusted p-value', align: 'right' },
                { key: 'threshold', header: 'Neutral FDR Reference' },
              ]}
              rows={familyRows}
              rowKey={(r) => r.testName}
            />
          </section>

          {/* Main Stage I-III + Full Stage */}
          <CategoricalAssociationCard
            title="AJCC Pathologic Stage (Main Stages I–III)"
            assocObj={clin.ajcc_stage_main_I_III}
            fallbackFdr={fdrLookup['ajcc stage main']}
          />

          <CategoricalAssociationCard
            title="AJCC Pathologic Stage (Full Uncollapsed Categories)"
            assocObj={clin.ajcc_stage_full}
          />

          {/* Collapsed Histology + Full Histology */}
          <CategoricalAssociationCard
            title="Histological Classification (Collapsed: Ductal / Lobular / Other)"
            assocObj={clin.histology_collapsed}
            fallbackFdr={fdrLookup['histology collapsed']}
          />

          <CategoricalAssociationCard
            title="Primary Histological Diagnosis (Full Uncollapsed Sub-table)"
            assocObj={clin.histology_full}
          />

          {/* Age at Diagnosis */}
          {ageObj && (
            <section aria-label="Age at Diagnosis Association" className="space-y-4 rounded-lg border border-slate-200 bg-white p-4 shadow-sm">
              <div className="flex flex-wrap items-start justify-between gap-2">
                <div>
                  <h2 className="text-base font-semibold text-slate-900">
                    {ageObj.variable_label || 'Age at Diagnosis (Years)'}
                  </h2>
                  <p className="mt-0.5 text-xs text-slate-600">
                    Recommended Test: {ageObj.recommended_test} | Analyzed N = {formatInteger(ageObj.analyzed_patients)} ({formatInteger(ageObj.missing_patients)} missing)
                  </p>
                </div>
                <span className="rounded border border-slate-200 bg-slate-50 px-2.5 py-1 text-xs font-medium text-slate-700 tabular-nums">
                  Epsilon² = {formatNumber(ageKw?.epsilon_squared, 4)}
                </span>
              </div>

              <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
                <StatCard
                  label="Kruskal–Wallis H"
                  value={formatNumber(ageKw?.h_statistic, 4)}
                  sublabel={`raw p = ${ageComp.rawFormatted} | FDR p = ${ageComp.fdrFormatted}`}
                />
                <StatCard
                  label="Nonparametric Effect Size (ε²)"
                  value={formatNumber(ageKw?.epsilon_squared, 4)}
                  sublabel={ageComp.fdrThresholdNote}
                />
                <StatCard
                  label="One-Way ANOVA F (Sensitivity)"
                  value={formatNumber(ageAnova?.f_statistic, 4)}
                  sublabel={`raw p = ${formatPValue(ageAnova?.p_value)} | η² = ${formatNumber(ageAnova?.eta_squared, 4)}`}
                />
                <StatCard
                  label="Variance Homogeneity (Levene)"
                  value={`p = ${formatPValue(ageObj.assumption_checks?.homoscedasticity_levene_p)}`}
                  sublabel={ageObj.assumption_checks?.normality_shapiro_passed ? 'Normality passed' : 'Shapiro non-normal'}
                />
              </div>

              {ageGroupRows.length > 0 && (
                <>
                  <div className="h-64 w-full">
                    <ResponsiveContainer width="100%" height={256}>
                      <BarChart data={ageGroupRows} margin={{ top: 10, right: 16, left: 0, bottom: 8 }}>
                        <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                        <XAxis dataKey="subgroup" tick={{ fontSize: 11, fill: '#334155' }} />
                        <YAxis domain={[0, 80]} unit=" yr" tick={{ fontSize: 12, fill: '#334155' }} />
                        <Tooltip formatter={(val) => `${Number(val).toFixed(2)} yrs`} />
                        <Legend wrapperStyle={{ fontSize: '12px' }} />
                        <Bar dataKey="mean" name="Mean Age (yrs)" fill="#334155" radius={[4, 4, 0, 0]} isAnimationActive={false} />
                        <Bar dataKey="median" name="Median Age (yrs)" fill="#94a3b8" radius={[4, 4, 0, 0]} isAnimationActive={false} />
                      </BarChart>
                    </ResponsiveContainer>
                  </div>

                  <DataTable
                    caption="Age at diagnosis summary statistics per molecular subgroup"
                    columns={[
                      { key: 'subgroup', header: 'Molecular Subgroup' },
                      { key: 'n', header: 'n', align: 'right', render: (r) => formatInteger(r.n) },
                      { key: 'mean', header: 'Mean', align: 'right', render: (r) => formatNumber(r.mean, 2) },
                      { key: 'std', header: 'SD', align: 'right', render: (r) => formatNumber(r.std, 2) },
                      { key: 'median', header: 'Median', align: 'right', render: (r) => formatNumber(r.median, 1) },
                      { key: 'iqr', header: 'IQR', align: 'right', render: (r) => formatNumber(r.iqr, 2) },
                      { key: 'min', header: 'Min', align: 'right', render: (r) => formatNumber(r.min, 1) },
                      { key: 'max', header: 'Max', align: 'right', render: (r) => formatNumber(r.max, 1) },
                    ]}
                    rows={ageGroupRows}
                    rowKey={(r) => r.subgroup}
                  />
                </>
              )}

              {ageObj.interpretation_note && (
                <p className="rounded border border-slate-200 bg-slate-50 p-3 text-xs leading-relaxed text-slate-700">
                  {ageObj.interpretation_note}
                </p>
              )}
            </section>
          )}

          {/* Precomputed PNG figures belong to cnv_weighted baseline only */}
          {partition === 'cnv_weighted' ? (
            <section aria-label="Clinical Distribution Figures" className="grid grid-cols-1 gap-6 lg:grid-cols-3">
              <FigureViewer
                fileId="fig_clinical_stage_by_cluster"
                title="AJCC Stage by Molecular Subgroup"
                caption={
                  clin.ajcc_stage_main_I_III?.analyzed_patients != null &&
                  clin.ajcc_stage_main_I_III?.cramers_v != null
                    ? `CNV-weighted baseline stage distribution (N=${formatInteger(clin.ajcc_stage_main_I_III.analyzed_patients)}, Cramér's V=${formatNumber(clin.ajcc_stage_main_I_III.cramers_v, 4)}).`
                    : 'CNV-weighted baseline stage distribution (summary metrics unavailable).'
                }
              />
              <FigureViewer
                fileId="fig_clinical_histology_by_cluster"
                title="Histology by Molecular Subgroup"
                caption={
                  clin.histology_collapsed?.analyzed_patients != null &&
                  clin.histology_collapsed?.cramers_v != null
                    ? `CNV-weighted baseline 3-class histology distribution (N=${formatInteger(clin.histology_collapsed.analyzed_patients)}, Cramér's V=${formatNumber(clin.histology_collapsed.cramers_v, 4)}).`
                    : 'CNV-weighted baseline 3-class histology distribution (summary metrics unavailable).'
                }
              />
              <FigureViewer
                fileId="fig_clinical_age_by_cluster"
                title="Age at Diagnosis by Molecular Subgroup"
                caption={
                  ageObj?.analyzed_patients != null && ageKw?.p_value != null
                    ? `CNV-weighted baseline age distribution (N=${formatInteger(ageObj.analyzed_patients)}, Kruskal-Wallis raw p=${formatPValue(ageKw.p_value)}).`
                    : 'CNV-weighted baseline age distribution (summary metrics unavailable).'
                }
              />
            </section>
          ) : (
            <NotStoredBanner
              title="Equal-Variance Clinical PNG Figures Not Stored"
              detail="Precomputed clinical distribution PNGs correspond to the CNV-weighted partition and are withheld here so CNV-weighted visuals are not shown under equal-variance selection."
            />
          )}
        </>
      )}

      <LimitationsPanel
        loading={state.loading}
        limitations={clin?.limitations}
        sourceNote="/api/clinical/associations"
      />
    </div>
  )
}
