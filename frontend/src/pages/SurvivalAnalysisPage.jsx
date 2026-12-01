import { useEffect, useMemo, useState } from 'react'
import {
  Area,
  CartesianGrid,
  ComposedChart,
  Legend,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import { fetchSurvivalCox, fetchSurvivalSummary } from '../api/endpoints.js'
import { usePartition } from '../context/PartitionContext.jsx'
import PageHeader from '../components/layout/PageHeader.jsx'
import StatCard from '../components/common/StatCard.jsx'
import DataTable from '../components/common/DataTable.jsx'
import FigureViewer from '../components/common/FigureViewer.jsx'
import LimitationsPanel from '../components/common/LimitationsPanel.jsx'
import NotStoredBanner from '../components/common/NotStoredBanner.jsx'
import {
  formatCI,
  formatEstimateWithCI,
  formatInteger,
  formatNumber,
  formatPercentage,
  formatPValue,
  formatRMST,
  formatStatisticalComparison,
} from '../utils/formatters.js'

const KM_SERIES_META = [
  { key: 'overall_cohort', dataKey: 'overall', label: 'Overall Cohort', color: '#0f172a', dash: undefined },
  { key: 'Cluster_1', dataKey: 'sub1', label: 'Molecular Subgroup 1', color: '#334155', dash: '5 3' },
  { key: 'Cluster_2', dataKey: 'sub2', label: 'Molecular Subgroup 2', color: '#475569', dash: '2 2' },
  { key: 'Cluster_3', dataKey: 'sub3', label: 'Molecular Subgroup 3', color: '#64748b', dash: '8 3 2 3' },
  { key: 'Cluster_4', dataKey: 'sub4', label: 'Molecular Subgroup 4', color: '#94a3b8', dash: undefined },
]

/**
 * Align precomputed step-function KM curves (`curve_data`) onto the union of their
 * observed `timeline_days`, holding each step value constant until that curve's exact
 * `n_risk >= threshold` cutoff (never interpolating or inventing points).
 */
function buildTruncatedKmMultiSeries(survivalData, minAtRisk = 10) {
  if (!survivalData?.overall_cohort?.curve_data) return []

  const extractValid = (curveObj) => {
    const cd = curveObj?.curve_data
    if (!cd?.timeline_days || !cd?.survival_probability || !cd?.at_risk) return []
    const pts = []
    for (let i = 0; i < cd.timeline_days.length; i++) {
      if (cd.at_risk[i] >= minAtRisk) {
        pts.push({
          day: Number(cd.timeline_days[i]),
          prob: Number(cd.survival_probability[i]),
          atRisk: Number(cd.at_risk[i]),
        })
      }
    }
    return pts
  }

  const seriesMap = {
    overall: extractValid(survivalData.overall_cohort),
    sub1: extractValid(survivalData.cluster_results?.Cluster_1),
    sub2: extractValid(survivalData.cluster_results?.Cluster_2),
    sub3: extractValid(survivalData.cluster_results?.Cluster_3),
    sub4: extractValid(survivalData.cluster_results?.Cluster_4),
  }

  const allDaysSet = new Set()
  Object.values(seriesMap).forEach((pts) => {
    pts.forEach((p) => allDaysSet.add(p.day))
  })
  const sortedDays = Array.from(allDaysSet).sort((a, b) => a - b)
  if (sortedDays.length === 0) return []

  const cursors = { overall: 0, sub1: 0, sub2: 0, sub3: 0, sub4: 0 }
  const maxDay = Object.fromEntries(
    Object.entries(seriesMap).map(([k, pts]) => [k, pts.length > 0 ? pts[pts.length - 1].day : -1]),
  )

  return sortedDays.map((day) => {
    const row = { day }
    for (const key of Object.keys(seriesMap)) {
      const pts = seriesMap[key]
      if (pts.length === 0 || day > maxDay[key]) {
        row[key] = null
        continue
      }
      while (cursors[key] + 1 < pts.length && pts[cursors[key] + 1].day <= day) {
        cursors[key] += 1
      }
      row[key] = pts[cursors[key]].prob
    }
    return row
  })
}

function buildSingleCurveWithCI(curveObj, minAtRisk = 10) {
  const cd = curveObj?.curve_data
  if (!cd?.timeline_days || !cd?.survival_probability) return []
  const rows = []
  for (let i = 0; i < cd.timeline_days.length; i++) {
    const risk = cd.at_risk ? Number(cd.at_risk[i]) : null
    if (risk !== null && risk < minAtRisk) continue
    const lo = cd.ci_lower ? Number(cd.ci_lower[i]) : null
    const hi = cd.ci_upper ? Number(cd.ci_upper[i]) : null
    rows.push({
      day: Number(cd.timeline_days[i]),
      prob: Number(cd.survival_probability[i]),
      ciLower: lo,
      ciUpper: hi,
      ciRange: lo !== null && hi !== null ? [lo, hi] : null,
      atRisk: risk,
    })
  }
  return rows
}

function CoxModelSection({ title, model, emptyMessage }) {
  if (!model || !model.covariates) {
    return <NotStoredBanner title={`${title} Unavailable`} detail={emptyMessage} />
  }

  const covRows = Object.entries(model.covariates).map(([covName, cov]) => ({
    covariate: covName.replace('Cluster_', 'Molecular_Subgroup_'),
    coef: cov.coef,
    hazard_ratio: cov.hazard_ratio,
    ci: formatCI(cov.hr_ci_95_lower, cov.hr_ci_95_upper, 4),
    z: cov.z,
    p_value: cov.p_value,
    ph_stat: cov.ph_test_statistic,
    ph_p: cov.ph_test_p_value,
    ph_violated: cov.ph_assumption_violated,
  }))

  const phSummary = model.ph_global_summary || {}

  return (
    <div className="space-y-4 rounded-lg border border-slate-200 bg-white p-4 shadow-sm">
      <div className="flex flex-wrap items-start justify-between gap-2">
        <div>
          <h3 className="text-base font-semibold text-slate-900">{title}</h3>
          <p className="mt-0.5 text-xs text-slate-600">
            Reference categories: {model.reference_categories?.molecular_subgroup?.replace('Cluster', 'Molecular Subgroup') || 'Subgroup 1'} &amp; {model.reference_categories?.ajcc_stage || 'Stage I'} | Penalizer: {formatNumber(model.penalizer, 2)}
          </p>
        </div>
        <span className="rounded border border-slate-200 bg-slate-50 px-2.5 py-1 text-xs font-medium text-slate-700 tabular-nums">
          C-index: {formatNumber(model.concordance_index, 4)}
        </span>
      </div>

      <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-6">
        <div className="rounded border border-slate-100 bg-slate-50 p-2.5">
          <p className="text-[11px] uppercase text-slate-500">Cohort N</p>
          <p className="mt-0.5 text-sm font-semibold tabular-nums text-slate-900">{formatInteger(model.n_patients)}</p>
        </div>
        <div className="rounded border border-slate-100 bg-slate-50 p-2.5">
          <p className="text-[11px] uppercase text-slate-500">Death Events</p>
          <p className="mt-0.5 text-sm font-semibold tabular-nums text-slate-900">
            {formatInteger(model.n_events)} ({formatPercentage(model.event_rate_pct)})
          </p>
        </div>
        <div className="rounded border border-slate-100 bg-slate-50 p-2.5">
          <p className="text-[11px] uppercase text-slate-500">Coefficients</p>
          <p className="mt-0.5 text-sm font-semibold tabular-nums text-slate-900">{formatInteger(model.n_fitted_coefficients)}</p>
        </div>
        <div className="rounded border border-slate-100 bg-slate-50 p-2.5">
          <p className="text-[11px] uppercase text-slate-500">EPV</p>
          <p className="mt-0.5 text-sm font-semibold tabular-nums text-slate-900">{formatNumber(model.events_per_variable_epv, 2)}</p>
        </div>
        <div className="rounded border border-slate-100 bg-slate-50 p-2.5">
          <p className="text-[11px] uppercase text-slate-500">Partial Log-Lik</p>
          <p className="mt-0.5 text-sm font-semibold tabular-nums text-slate-900">{formatNumber(model.log_likelihood_partial, 2)}</p>
        </div>
        <div className="rounded border border-slate-100 bg-slate-50 p-2.5">
          <p className="text-[11px] uppercase text-slate-500">LRT (df={model.log_likelihood_ratio_df ?? '—'})</p>
          <p className="mt-0.5 text-sm font-semibold tabular-nums text-slate-900">
            {formatNumber(model.log_likelihood_ratio_stat, 2)} (p={formatPValue(model.log_likelihood_ratio_p)})
          </p>
        </div>
      </div>

      {model.epv_and_power_note && (
        <p className="rounded border border-slate-200 bg-slate-50 p-2.5 text-xs text-slate-700">
          {model.epv_and_power_note}
        </p>
      )}

      {phSummary.ph_caution_note && (
        <div className="rounded border border-slate-300 bg-slate-100 p-2.5 text-xs text-slate-800">
          <span className="font-semibold">PH Diagnostic ({phSummary.time_transform || 'rank'} time-transform):</span>{' '}
          {phSummary.ph_caution_note}
        </div>
      )}

      <DataTable
        caption={`${title} covariate hazard ratios and PH diagnostics`}
        columns={[
          { key: 'covariate', header: 'Covariate' },
          { key: 'coef', header: 'Coef', align: 'right', render: (r) => formatNumber(r.coef, 4) },
          { key: 'hazard_ratio', header: 'Hazard Ratio', align: 'right', render: (r) => formatNumber(r.hazard_ratio, 4) },
          { key: 'ci', header: '95% CI' },
          { key: 'z', header: 'z', align: 'right', render: (r) => formatNumber(r.z, 4) },
          { key: 'p_value', header: 'Raw p-value', align: 'right', render: (r) => formatPValue(r.p_value) },
          { key: 'ph_stat', header: 'PH Stat', align: 'right', render: (r) => formatNumber(r.ph_stat, 4) },
          { key: 'ph_p', header: 'PH p-value', align: 'right', render: (r) => formatPValue(r.ph_p) },
          {
            key: 'ph_violated',
            header: 'PH Status',
            render: (r) => (r.ph_violated ? 'Violated (PH p < 0.05)' : 'Satisfied (PH p >= 0.05)'),
          },
        ]}
        rows={covRows}
        rowKey={(r) => r.covariate}
      />
    </div>
  )
}

export default function SurvivalAnalysisPage() {
  const { partition, resolvePartitionLabel, registerPartitionLabel } = usePartition()

  const [survState, setSurvState] = useState({ loading: true, data: null, error: null })
  const [coxState, setCoxState] = useState({ loading: true, data: null, error: null })
  const [selectedCurve, setSelectedCurve] = useState('all')

  useEffect(() => {
    const controller = new AbortController()
    let active = true

    async function loadSurvival() {
      setSurvState({ loading: true, data: null, error: null })
      setCoxState({ loading: true, data: null, error: null })
      try {
        const [sRes, cRes] = await Promise.all([
          fetchSurvivalSummary(partition, { signal: controller.signal }),
          fetchSurvivalCox(partition, { signal: controller.signal }),
        ])
        if (!active) return

        if (sRes.ok) {
          registerPartitionLabel(sRes.data.partition, sRes.data.partition_label)
          setSurvState({ loading: false, data: sRes.data, error: null })
        } else {
          setSurvState({ loading: false, data: null, error: sRes.detail })
        }

        if (cRes.ok) {
          registerPartitionLabel(cRes.data.partition, cRes.data.partition_label)
          setCoxState({ loading: false, data: cRes.data, error: null })
        } else {
          setCoxState({ loading: false, data: null, error: cRes.detail })
        }
      } catch (err) {
        if (!active || err?.name === 'AbortError') return
        const msg = err?.detail || err?.message || 'Unable to load survival analysis outputs.'
        setSurvState({ loading: false, data: null, error: msg })
        setCoxState({ loading: false, data: null, error: msg })
      }
    }

    loadSurvival()
    return () => {
      active = false
      controller.abort()
    }
  }, [partition, registerPartitionLabel])

  const surv = survState.data
  const cox = coxState.data
  const activeLabel = resolvePartitionLabel(partition, surv || cox)
  const riskThreshold = surv?.min_at_risk_truncation_threshold ?? 10

  const kmMultiData = useMemo(
    () => buildTruncatedKmMultiSeries(surv, riskThreshold),
    [surv, riskThreshold],
  )

  const selectedCurveObj = useMemo(() => {
    if (!surv || selectedCurve === 'all') return null
    if (selectedCurve === 'overall_cohort') return surv.overall_cohort
    return surv.cluster_results?.[selectedCurve] || null
  }, [surv, selectedCurve])

  const singleCurveData = useMemo(
    () => buildSingleCurveWithCI(selectedCurveObj, riskThreshold),
    [selectedCurveObj, riskThreshold],
  )

  const summaryRows = useMemo(() => {
    if (!surv) return []
    const buildRow = (displayName, obj) => {
      if (!obj) return null
      const m1 = obj.milestone_survival?.['1_year']
      const m3 = obj.milestone_survival?.['3_year']
      const m5 = obj.milestone_survival?.['5_year']
      const rmst = formatRMST(obj.rmst_5year)
      const trunc = obj.truncation_at_risk_lt_10
      return {
        group: displayName,
        n_events: `${formatInteger(obj.n_patients)} (${formatInteger(obj.n_events)})`,
        surv_1yr: m1 ? formatEstimateWithCI(m1.survival_probability, m1.ci_95_lower, m1.ci_95_upper, 4) : 'Not stored',
        surv_3yr: m3 ? formatEstimateWithCI(m3.survival_probability, m3.ci_95_lower, m3.ci_95_upper, 4) : 'Not stored',
        surv_5yr: m5 ? formatEstimateWithCI(m5.survival_probability, m5.ci_95_lower, m5.ci_95_upper, 4) : 'Not stored',
        rmst_text: rmst.summaryText,
        truncation: trunc
          ? `${formatNumber(trunc.last_evaluable_days, 1)} d (${formatNumber(trunc.last_evaluable_years, 2)} yrs)`
          : 'Not stored',
        median: obj.median_survival_primary_display || 'Not stored',
      }
    }

    const rows = []
    Object.entries(surv.cluster_results || {}).forEach(([k, obj]) => {
      rows.push(buildRow(k.replace('Cluster_', 'Molecular Subgroup '), obj))
    })
    const ovRow = buildRow('Overall Cohort', surv.overall_cohort)
    if (ovRow) rows.push(ovRow)
    return rows.filter(Boolean)
  }, [surv])

  const riskTableRows = useMemo(() => {
    if (!surv) return []
    const milestones = ['0_yr', '1_yr', '2_yr', '3_yr', '4_yr', '5_yr', '7.5_yr', '10_yr']
    const makeRow = (name, obj) => {
      const rt = obj?.at_risk_table || {}
      const out = { group: name }
      milestones.forEach((m) => {
        out[m] = rt[m] !== undefined ? rt[m] : null
      })
      return out
    }
    const rows = Object.entries(surv.cluster_results || {}).map(([k, obj]) =>
      makeRow(k.replace('Cluster_', 'Molecular Subgroup '), obj),
    )
    if (surv.overall_cohort) {
      rows.push(makeRow('Overall Cohort', surv.overall_cohort))
    }
    return rows
  }, [surv])

  const pairwiseRows = useMemo(() => {
    const pairs = surv?.logrank_testing?.pairwise_tests || []
    return pairs.map((p) => {
      const stats = formatStatisticalComparison(p.raw_p_value, p.fdr_adjusted_p_value)
      return {
        pair: `${p.cluster_A.replace('Cluster', 'Subgroup')} vs ${p.cluster_B.replace('Cluster', 'Subgroup')}`,
        sample_events: `${p.n_A} (${p.events_A}) vs ${p.n_B} (${p.events_B})`,
        chi2: formatNumber(p.test_statistic_chi2, 4),
        raw_p: stats.rawFormatted,
        fdr_p: stats.fdrFormatted,
        status: stats.fdrThresholdNote,
      }
    })
  }, [surv])

  const mergedLimitations = useMemo(() => {
    const list = [
      ...(Array.isArray(surv?.limitations) ? surv.limitations : []),
      ...(Array.isArray(cox?.limitations) ? cox.limitations : []),
    ]
    return list.length > 0 ? Array.from(new Set(list)) : null
  }, [surv, cox])

  const logrankOverall = surv?.logrank_testing?.overall_multivariate_test
  const overallRmst = formatRMST(surv?.overall_cohort?.rmst_5year)

  return (
    <div className="space-y-6">
      <PageHeader
        title="Survival Analysis & Cox Regression"
        description="Kaplan–Meier overall survival curves (truncated where n_risk < 10), 5-year Greenwood RMST, log-rank comparisons, and exploratory multivariable Cox proportional hazards models."
        partition={partition}
        partitionLabel={activeLabel}
        showPartition
      />

      {(survState.error || coxState.error) && (
        <NotStoredBanner title="Survival Data Notice" detail={survState.error || coxState.error} />
      )}

      {surv && (
        <>
          {/* Section A: Cohort Survival Overview */}
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-5">
            <StatCard
              label="Survival Evaluable Cohort"
              value={formatInteger(surv.n_included_analysis)}
              sublabel={`${formatInteger(surv.overall_cohort?.n_events)} death events (${formatPercentage(surv.overall_cohort?.event_rate_pct)})`}
              footnote={`${formatInteger(surv.n_excluded_missing)} missing OS excluded; ${formatInteger(surv.zero_days_patients_count)} zero-day records preserved.`}
            />
            <StatCard
              label="Overall 5-Year RMST"
              value={overallRmst.daysFormatted}
              sublabel={`SE: ${overallRmst.seFormatted} | ${overallRmst.ciFormatted}`}
              footnote={`Truncation horizon tau = ${formatNumber(surv.rmst_horizon_days, 2)} days (${formatNumber(surv.rmst_horizon_years, 1)} yrs)`}
            />
            <StatCard
              label="Multivariate Log-Rank"
              value={`χ² = ${formatNumber(logrankOverall?.test_statistic_chi2, 4)}`}
              sublabel={`raw p = ${formatPValue(logrankOverall?.p_value)} (df=${logrankOverall?.degrees_of_freedom ?? 3})`}
              footnote={logrankOverall?.is_significant ? 'p < 0.05' : 'Not statistically significant (p >= 0.05)'}
            />
            <StatCard
              label="KM Curve Truncation Rule"
              value={`n_risk >= ${riskThreshold}`}
              sublabel={`Overall last evaluable: ${formatNumber(surv.overall_cohort?.truncation_at_risk_lt_10?.last_evaluable_days, 0)} d`}
              footnote={`${formatNumber(surv.overall_cohort?.truncation_at_risk_lt_10?.last_evaluable_years, 2)} years`}
            />
            <StatCard
              label="Zero-Day (+0.1 d) Sensitivity"
              value={
                surv.zero_day_sensitivity_available
                  ? `χ² = ${formatNumber(surv.zero_day_sensitivity_logrank?.overall_multivariate_test?.test_statistic_chi2, 4)}`
                  : 'Not stored'
              }
              sublabel={
                surv.zero_day_sensitivity_available
                  ? `raw p = ${formatPValue(surv.zero_day_sensitivity_logrank?.overall_multivariate_test?.p_value)}`
                  : 'Not stored for equal_variance'
              }
            />
          </div>

          <div className="rounded-lg border border-slate-200 bg-white p-3.5 text-xs leading-relaxed text-slate-700 shadow-sm">
            {surv.survival_significance_note} Molecular subgroup differences in overall survival are exploratory and are not statistically significant.
          </div>

          {/* Section B: Kaplan-Meier Step Curves from actual API curve_data */}
          <section aria-label="Kaplan-Meier Survival Curves" className="space-y-4 rounded-lg border border-slate-200 bg-white p-4 shadow-sm">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div>
                <h2 className="text-base font-semibold text-slate-900">
                  Kaplan–Meier Overall Survival Curves (API Step Data, Truncated at n_risk &gt;= {riskThreshold})
                </h2>
                <p className="text-xs text-slate-500">
                  Plotted directly from backend <code className="rounded bg-slate-100 px-1 py-0.5">curve_data</code> points without reconstructing or interpolating intermediate points.
                </p>
              </div>
              <div className="flex items-center gap-2 text-xs">
                <label htmlFor="km-curve-mode" className="font-medium text-slate-600">
                  View:
                </label>
                <select
                  id="km-curve-mode"
                  value={selectedCurve}
                  onChange={(e) => setSelectedCurve(e.target.value)}
                  className="rounded border border-slate-300 bg-white px-2.5 py-1 text-slate-700"
                >
                  <option value="all">All Curves (Overall + 4 Subgroups)</option>
                  <option value="overall_cohort">Overall Cohort + 95% CI</option>
                  <option value="Cluster_1">Molecular Subgroup 1 + 95% CI</option>
                  <option value="Cluster_2">Molecular Subgroup 2 + 95% CI</option>
                  <option value="Cluster_3">Molecular Subgroup 3 + 95% CI</option>
                  <option value="Cluster_4">Molecular Subgroup 4 + 95% CI</option>
                </select>
              </div>
            </div>

            {selectedCurve === 'all' ? (
              kmMultiData.length > 0 ? (
                <div className="h-80 w-full">
                  <ResponsiveContainer width="100%" height={320}>
                    <LineChart data={kmMultiData} margin={{ top: 10, right: 20, left: 4, bottom: 20 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                      <XAxis
                        dataKey="day"
                        type="number"
                        domain={[0, 'dataMax']}
                        tick={{ fontSize: 11, fill: '#334155' }}
                        label={{ value: 'Follow-up Time (Days)', position: 'insideBottom', offset: -10, fontSize: 12, fill: '#475569' }}
                      />
                      <YAxis
                        domain={[0, 1]}
                        tickFormatter={(v) => Number(v).toFixed(2)}
                        tick={{ fontSize: 11, fill: '#334155' }}
                        label={{ value: 'Survival Probability', angle: -90, position: 'insideLeft', fontSize: 12, fill: '#475569' }}
                      />
                      <Tooltip
                        labelFormatter={(d) => `Day ${Number(d).toFixed(0)} (${(Number(d) / 365.25).toFixed(2)} yrs)`}
                        formatter={(val) => (val !== null ? Number(val).toFixed(4) : 'Truncated (n_risk < 10)')}
                      />
                      <Legend verticalAlign="top" height={32} wrapperStyle={{ fontSize: '12px' }} />
                      <ReferenceLine
                        x={surv.rmst_horizon_days}
                        stroke="#cbd5e1"
                        strokeDasharray="4 4"
                        label={{ value: 'tau = 5 yrs', position: 'top', fontSize: 10, fill: '#64748b' }}
                      />
                      {KM_SERIES_META.map((s) => (
                        <Line
                          key={s.key}
                          type="stepAfter"
                          dataKey={s.dataKey}
                          name={s.label}
                          stroke={s.color}
                          strokeWidth={s.key === 'overall_cohort' ? 2.4 : 1.8}
                          strokeDasharray={s.dash}
                          dot={false}
                          connectNulls={false}
                          isAnimationActive={false}
                        />
                      ))}
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              ) : (
                <NotStoredBanner title="KM Curve Points Unavailable" detail="Backend did not return curve_data points." />
              )
            ) : singleCurveData.length > 0 ? (
              <div className="space-y-2">
                {selectedCurveObj?.truncation_at_risk_lt_10 && (
                  <p className="text-xs text-slate-600">
                    Last evaluable point with <code className="rounded bg-slate-100 px-1">n_risk &gt;= {riskThreshold}</code>:{' '}
                    <span className="font-semibold tabular-nums">
                      {formatNumber(selectedCurveObj.truncation_at_risk_lt_10.last_evaluable_days, 1)} days (
                      {formatNumber(selectedCurveObj.truncation_at_risk_lt_10.last_evaluable_years, 2)} years)
                    </span>
                  </p>
                )}
                <div className="h-80 w-full">
                  <ResponsiveContainer width="100%" height={320}>
                    <ComposedChart data={singleCurveData} margin={{ top: 10, right: 20, left: 4, bottom: 20 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                      <XAxis
                        dataKey="day"
                        type="number"
                        domain={[0, 'dataMax']}
                        tick={{ fontSize: 11, fill: '#334155' }}
                        label={{ value: 'Follow-up Time (Days)', position: 'insideBottom', offset: -10, fontSize: 12, fill: '#475569' }}
                      />
                      <YAxis domain={[0, 1]} tickFormatter={(v) => Number(v).toFixed(2)} tick={{ fontSize: 11, fill: '#334155' }} />
                      <Tooltip
                        labelFormatter={(d) => `Day ${Number(d).toFixed(0)} (${(Number(d) / 365.25).toFixed(2)} yrs)`}
                        formatter={(val, name) => {
                          if (Array.isArray(val)) return [`[${val[0].toFixed(4)} – ${val[1].toFixed(4)}]`, '95% CI']
                          return [Number(val).toFixed(4), name]
                        }}
                      />
                      <Legend verticalAlign="top" height={32} wrapperStyle={{ fontSize: '12px' }} />
                      <Area
                        type="stepAfter"
                        dataKey="ciRange"
                        name="95% Confidence Interval"
                        fill="#cbd5e1"
                        stroke="none"
                        fillOpacity={0.35}
                        isAnimationActive={false}
                      />
                      <Line
                        type="stepAfter"
                        dataKey="prob"
                        name="KM Survival Probability"
                        stroke="#0f172a"
                        strokeWidth={2.2}
                        dot={false}
                        isAnimationActive={false}
                      />
                    </ComposedChart>
                  </ResponsiveContainer>
                </div>
              </div>
            ) : (
              <NotStoredBanner title="Selected Curve Unavailable" detail="No curve_data returned for the selected subgroup." />
            )}

            {/* Milestone & RMST Table */}
            <DataTable
              caption="Kaplan-Meier milestone probabilities, 5-year RMST, and n_risk >= 10 truncation"
              columns={[
                { key: 'group', header: 'Cohort / Subgroup' },
                { key: 'n_events', header: 'n (Events)', align: 'right' },
                { key: 'surv_1yr', header: '1-Yr Surv [95% CI]' },
                { key: 'surv_3yr', header: '3-Yr Surv [95% CI]' },
                { key: 'surv_5yr', header: '5-Yr Surv [95% CI]' },
                { key: 'rmst_text', header: '5-Yr RMST (SE) [95% CI]' },
                { key: 'truncation', header: `Truncation (n_risk >= ${riskThreshold})` },
                { key: 'median', header: 'Median Status' },
              ]}
              rows={summaryRows}
              rowKey={(r) => r.group}
            />

            {/* Landmark Risk Table */}
            <div>
              <h3 className="mb-2 text-sm font-semibold text-slate-900">
                Number at Risk by Follow-Up Landmark
              </h3>
              <DataTable
                caption="Patients remaining at risk across landmark years"
                columns={[
                  { key: 'group', header: 'Cohort / Subgroup' },
                  { key: '0_yr', header: '0 yr', align: 'right' },
                  { key: '1_yr', header: '1 yr', align: 'right' },
                  { key: '2_yr', header: '2 yr', align: 'right' },
                  { key: '3_yr', header: '3 yr', align: 'right' },
                  { key: '4_yr', header: '4 yr', align: 'right' },
                  { key: '5_yr', header: '5 yr', align: 'right' },
                  { key: '7.5_yr', header: '7.5 yr', align: 'right' },
                  { key: '10_yr', header: '10 yr', align: 'right' },
                ]}
                rows={riskTableRows}
                rowKey={(r) => r.group}
              />
            </div>

            {/* Pairwise Log-Rank Table */}
            <div>
              <h3 className="mb-2 text-sm font-semibold text-slate-900">
                Pairwise Log-Rank Comparisons ({surv.logrank_testing?.fdr_method || 'BH-FDR'})
              </h3>
              <DataTable
                caption="Pairwise log-rank tests with raw and BH-FDR p-values"
                columns={[
                  { key: 'pair', header: 'Pairwise Comparison' },
                  { key: 'sample_events', header: 'n (Events)' },
                  { key: 'chi2', header: 'χ² Statistic', align: 'right' },
                  { key: 'raw_p', header: 'Raw p-value', align: 'right' },
                  { key: 'fdr_p', header: 'BH-FDR p-value', align: 'right' },
                  { key: 'status', header: 'Threshold Status' },
                ]}
                rows={pairwiseRows}
                rowKey={(r) => r.pair}
              />
            </div>
          </section>
        </>
      )}

      {/* Section D: Exploratory Multivariable Cox Models */}
      {cox && (
        <section aria-label="Exploratory Cox Proportional Hazards Regression" className="space-y-4">
          <div className="rounded-lg border border-slate-200 bg-white p-4 shadow-sm">
            <h2 className="text-base font-semibold text-slate-900">
              Exploratory Multivariable Cox Proportional Hazards Analysis
            </h2>
            <p className="mt-1 text-xs leading-relaxed text-slate-600">{cox.analysis_status}</p>
            <p className="mt-1.5 text-xs text-slate-600">{cox.c_index_provenance_note}</p>
            <div className="mt-2 rounded border border-slate-300 bg-slate-100 p-2.5 text-xs text-slate-800">
              {cox.ph_diagnostic_warning}
            </div>
          </div>

          <CoxModelSection
            title="1. Primary Stages I–III Cox Model"
            model={cox.primary_model_stages_I_to_III}
            emptyMessage="Primary Stages I–III Cox model is not stored for this partition."
          />

          <CoxModelSection
            title="2. Sensitivity Model (Stage IV + 0/X + Unknown Merged as Stage_Other_Unknown)"
            model={cox.sensitivity_model_other_unknown_merged}
            emptyMessage="Merged Other/Unknown Cox sensitivity model is not stored for this partition."
          />

          <div className="space-y-3 rounded-lg border border-slate-200 bg-white p-4 shadow-sm">
            <h3 className="text-sm font-semibold text-slate-900">
              Mutually Exclusive Sequential Exclusion Flow ({formatInteger(cox.total_cohort_patients)} Cohort Patients, {formatInteger(cox.total_cohort_deaths)} Deaths)
            </h3>
            {cox.exclusion_accounting?.stage_0x_and_iv_design_note && (
              <p className="text-xs leading-relaxed text-slate-600">
                {cox.exclusion_accounting.stage_0x_and_iv_design_note}
              </p>
            )}
            <DataTable
              caption="Mutually exclusive sequential exclusion flow for Cox modeling"
              columns={[
                { key: 'step', header: 'Sequential Step' },
                { key: 'patients_excluded', header: 'Patients Excluded', align: 'right', render: (r) => formatInteger(r.patients_excluded) },
                { key: 'deaths_lost', header: 'Deaths Lost', align: 'right', render: (r) => formatInteger(r.deaths_lost) },
                { key: 'patients_remaining', header: 'Remaining N', align: 'right', render: (r) => formatInteger(r.patients_remaining) },
                { key: 'deaths_remaining', header: 'Remaining Deaths', align: 'right', render: (r) => formatInteger(r.deaths_remaining) },
              ]}
              rows={cox.sequential_exclusion_flow || []}
              rowKey={(r) => r.step}
            />
          </div>
        </section>
      )}

      {/* Precomputed KM Figures */}
      {partition === 'cnv_weighted' ? (
        <section aria-label="Precomputed Survival Figures" className="grid grid-cols-1 gap-6 lg:grid-cols-2">
          <FigureViewer
            fileId="fig_km_survival_k4_early_fusion"
            title="Precomputed Kaplan–Meier Plot (CNV-Weighted Early Fusion)"
            caption="Stored Phase 3 figure showing n_risk >= 10 curves and risk table."
          />
          <FigureViewer
            fileId="fig_km_survival_k4_sensitivity"
            title="Zero-Day (+0.1 Day) Sensitivity KM Comparison"
            caption="Stored sensitivity figure confirming stability across the 7 preserved zero-day records."
          />
        </section>
      ) : (
        <FigureViewer
          fileId="fig_fusion_sensitivity_km_comparison"
          title="CNV-Weighted vs. Hungarian-Aligned Equal-Variance KM Comparison"
          caption="Stored side-by-side comparison figure across both weighting schemes."
        />
      )}

      <LimitationsPanel
        loading={survState.loading || coxState.loading}
        limitations={mergedLimitations}
        sourceNote="/api/survival/summary & /api/survival/cox"
      />
    </div>
  )
}
