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
import { AlertTriangle } from 'lucide-react'
import { fetchMarkersSummary } from '../api/endpoints.js'
import { usePartition } from '../context/PartitionContext.jsx'
import PageHeader from '../components/layout/PageHeader.jsx'
import DataTable from '../components/common/DataTable.jsx'
import LimitationsPanel from '../components/common/LimitationsPanel.jsx'
import NotStoredBanner from '../components/common/NotStoredBanner.jsx'
import { formatInteger, formatNumber, formatPValue } from '../utils/formatters.js'

const MODALITIES = ['RNA', 'miRNA', 'Methylation']
const SUBGROUPS = ['Cluster_1', 'Cluster_2', 'Cluster_3', 'Cluster_4']

/**
 * Derive annotated feature count strictly from live API metadata/strings without hardcoding.
 * Returns null if the API payload does not specify annotation status cleanly.
 */
function resolveAnnotatedCount(modData, summaryText) {
  if (!modData || modData.n_features_tested === undefined || modData.n_features_tested === null) {
    return null
  }
  if (typeof modData.n_features_annotated === 'number') {
    return modData.n_features_annotated
  }
  const combined = `${summaryText || ''} ${modData.annotation_provenance || ''}`
  const explicitZeroOrCount = combined.match(/(\d[\d,]*)\s+(?:mapped|annotated)\b/i)
  if (explicitZeroOrCount) {
    const parsed = Number(explicitZeroOrCount[1].replace(/,/g, ''))
    return Number.isNaN(parsed) ? null : parsed
  }
  if (/\bunannotated\b|\bunmatched\b/i.test(combined)) {
    return 0
  }
  if (/\bannotated\b/i.test(combined)) {
    return Number(modData.n_features_tested)
  }
  return null
}

export default function CandidateMarkersPage() {
  const { partition, setPartition, resolvePartitionLabel, registerPartitionLabel, metadata } =
    usePartition()

  const [state, setState] = useState({
    loading: true,
    notStored: false,
    notStoredDetail: null,
    data: null,
    error: null,
  })

  const [selectedModality, setSelectedModality] = useState('RNA')
  const [selectedSubgroup, setSelectedSubgroup] = useState('Cluster_1')

  useEffect(() => {
    const controller = new AbortController()
    let active = true

    async function loadMarkers() {
      setState({ loading: true, notStored: false, notStoredDetail: null, data: null, error: null })
      try {
        const res = await fetchMarkersSummary(partition, { signal: controller.signal })
        if (!active) return
        if (res.notStored) {
          setState({
            loading: false,
            notStored: true,
            notStoredDetail: res.detail,
            data: null,
            error: null,
          })
        } else if (res.ok) {
          registerPartitionLabel(res.data.partition, res.data.partition_label)
          setState({
            loading: false,
            notStored: false,
            notStoredDetail: null,
            data: res.data,
            error: null,
          })
        }
      } catch (err) {
        if (!active || err?.name === 'AbortError') return
        setState({
          loading: false,
          notStored: false,
          notStoredDetail: null,
          data: null,
          error: err?.detail || err?.message || 'Unable to load candidate markers.',
        })
      }
    }

    loadMarkers()
    return () => {
      active = false
      controller.abort()
    }
  }, [partition, registerPartitionLabel])

  const markers = state.data
  const activeLabel = resolvePartitionLabel(partition, markers)

  const thresholdRows = useMemo(() => {
    if (!markers?.modalities) return []
    const rows = []
    MODALITIES.forEach((mod) => {
      const mObj = markers.modalities[mod]
      if (!mObj?.subgroups) return
      SUBGROUPS.forEach((sgKey) => {
        const sg = mObj.subgroups[sgKey]
        if (!sg) return
        rows.push({
          id: `${mod}_${sgKey}`,
          modality: mod,
          subgroup: sgKey.replace('Cluster_', 'Molecular Subgroup '),
          n_tested: sg.n_features_tested,
          n_in_rest: `${sg.n_in_subgroup} vs ${sg.n_rest}`,
          ge_0_5: sg.n_abs_rank_biserial_ge_0_5,
          ge_0_3: sg.n_abs_rank_biserial_ge_0_3,
        })
      })
    })
    return rows
  }, [markers])

  const thresholdChartData = useMemo(() => {
    if (!markers?.modalities?.[selectedModality]?.subgroups) return []
    const sgs = markers.modalities[selectedModality].subgroups
    return SUBGROUPS.filter((k) => sgs[k]).map((k) => ({
      subgroup: k.replace('Cluster_', 'Subgroup '),
      ge05: sgs[k].n_abs_rank_biserial_ge_0_5,
      ge03: sgs[k].n_abs_rank_biserial_ge_0_3,
    }))
  }, [markers, selectedModality])

  const activeModObj = markers?.modalities?.[selectedModality]
  const activeSgObj = activeModObj?.subgroups?.[selectedSubgroup]
  const topMarkerRows = (activeSgObj?.top_markers || []).map((item) => ({
    ...item,
    subgroup_label: (item.subgroup_display || selectedSubgroup).replace('Cluster', 'Molecular Subgroup'),
  }))

  const combinedLimitations = useMemo(() => {
    if (!markers) return null
    const list = [
      ...(Array.isArray(markers.limitations) ? markers.limitations : []),
      ...(Array.isArray(markers.statistical_method?.limitations)
        ? markers.statistical_method.limitations
        : []),
    ]
    return list.length > 0 ? Array.from(new Set(list)) : null
  }, [markers])

  return (
    <div className="space-y-6">
      <PageHeader
        title="Exploratory Candidate Markers"
        description="Post-clustering one-vs-rest Mann-Whitney U feature rankings across variance-filtered RNA, miRNA, and Methylation subsets. Descriptive context only — not independent biomarker discovery."
        partition={partition}
        partitionLabel={activeLabel}
        showPartition
      />

      {state.loading ? (
        <div className="rounded-lg border border-slate-200 bg-white p-6 text-center text-sm text-slate-500 shadow-sm">
          Loading exploratory candidate markers...
        </div>
      ) : state.notStored ? (
        <NotStoredBanner
          title="Equal-Variance Candidate Markers Not Stored (HTTP 404)"
          detail={state.notStoredDetail}
          onSwitchToPrimary={() => setPartition('cnv_weighted')}
          primaryLabel={metadata?.primary_partition_label}
        />
      ) : state.error ? (
        <NotStoredBanner title="Error Loading Candidate Markers" detail={state.error} />
      ) : markers ? (
        <>
          {/* Circularity & Methodology Disclosure */}
          <section aria-label="Circularity and Methodological Warning" className="rounded-lg border border-slate-300 bg-slate-100 p-4 text-slate-800">
            <div className="flex items-start gap-3">
              <AlertTriangle className="mt-0.5 h-5 w-5 shrink-0 text-slate-700" aria-hidden="true" />
              <div className="space-y-1.5 text-sm">
                <p className="font-semibold text-slate-900">
                  {markers.analysis_status || 'Exploratory Post-Clustering Descriptive Context'}
                </p>
                <p className="leading-relaxed text-slate-700">{markers.circularity_warning}</p>
                <p className="text-xs text-slate-600">
                  Test: {markers.statistical_method?.hypothesis_test} | Multiplicity:{' '}
                  {markers.statistical_method?.multiplicity_correction} |{' '}
                  {markers.statistical_method?.z_score_invariance_note}
                </p>
              </div>
            </div>
          </section>

          {/* Annotation Coverage Cards */}
          <section aria-label="Annotation Coverage Summary" className="grid grid-cols-1 gap-4 md:grid-cols-3">
            {MODALITIES.map((mod) => {
              const modData = markers.modalities?.[mod]
              const summaryTxt = markers.statistical_method?.annotation_summary?.[mod]
              const testedCount = modData?.n_features_tested
              const annotatedCount = resolveAnnotatedCount(modData, summaryTxt)
              const ratioText =
                annotatedCount !== null && testedCount !== undefined && testedCount !== null
                  ? `${annotatedCount}/${testedCount} annotated`
                  : 'Annotation count unavailable'

              return (
                <div key={mod} className="rounded-lg border border-slate-200 bg-white p-4 shadow-sm">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <h2 className="text-sm font-semibold text-slate-900">{mod} Annotation Coverage</h2>
                    <span className="rounded border border-slate-200 bg-slate-50 px-2 py-0.5 text-xs font-medium text-slate-800 tabular-nums">
                      {mod}: {ratioText}
                    </span>
                  </div>
                  <div className="mt-2.5 grid grid-cols-2 gap-2 rounded border border-slate-100 bg-slate-50 p-2 text-xs">
                    <div>
                      <span className="block text-[11px] uppercase text-slate-500">Selected / Tested</span>
                      <span className="font-semibold tabular-nums text-slate-900">
                        {formatInteger(testedCount)} features
                      </span>
                    </div>
                    <div>
                      <span className="block text-[11px] uppercase text-slate-500">Successfully Annotated</span>
                      <span className="font-semibold tabular-nums text-slate-900">
                        {annotatedCount !== null ? `${formatInteger(annotatedCount)} mapped` : 'Unavailable'}
                      </span>
                    </div>
                  </div>
                  <p className="mt-2 text-xs leading-relaxed text-slate-700">
                    {summaryTxt || modData?.annotation_provenance || 'Not stored'}
                  </p>
                  {summaryTxt && modData?.annotation_provenance && (
                    <p className="mt-1.5 border-t border-slate-100 pt-1.5 text-[11px] text-slate-500">
                      {modData.annotation_provenance}
                    </p>
                  )}
                </div>
              )
            })}
          </section>

          {/* Effect-Size Threshold Counts Table */}
          <section aria-label="Effect-Size Threshold Counts" className="space-y-4">
            <div>
              <h2 className="text-base font-semibold text-slate-900">
                Feature Counts Meeting Rank-Biserial Effect-Size Thresholds
              </h2>
              <p className="text-xs text-slate-600">
                Exact counts of variance-filtered features meeting{' '}
                {(markers.statistical_method?.effect_size_thresholds_reported || ['|rank_biserial_corr| >= 0.50', '|rank_biserial_corr| >= 0.30']).join(' and ')} per one-vs-rest molecular subgroup contrast.
              </p>
            </div>

            <DataTable
              caption="Counts of candidate markers meeting rank-biserial correlation thresholds"
              columns={[
                { key: 'modality', header: 'Modality' },
                { key: 'subgroup', header: 'Molecular Subgroup (One vs Rest)' },
                { key: 'n_in_rest', header: 'Subgroup vs Rest n' },
                { key: 'n_tested', header: 'Features Tested', align: 'right', render: (r) => formatInteger(r.n_tested) },
                { key: 'ge_0_5', header: '|r_rb| >= 0.50', align: 'right', render: (r) => formatInteger(r.ge_0_5) },
                { key: 'ge_0_3', header: '|r_rb| >= 0.30', align: 'right', render: (r) => formatInteger(r.ge_0_3) },
              ]}
              rows={thresholdRows}
              rowKey={(r) => r.id}
            />
          </section>

          {/* Interactive Modality & Subgroup Inspector */}
          <section aria-label="Top Exploratory Features" className="space-y-4 rounded-lg border border-slate-200 bg-white p-4 shadow-sm">
            <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
              <div>
                <h2 className="text-base font-semibold text-slate-900">
                  Top {formatInteger(markers.top_n_per_subgroup)} Exploratory Candidate Features
                </h2>
                <p className="text-xs text-slate-500">
                  Select omics modality and molecular subgroup to inspect ranked descriptive features.
                </p>
              </div>
              <div className="flex flex-wrap items-center gap-2">
                <div className="flex rounded-md border border-slate-300 bg-slate-50 p-0.5" role="group" aria-label="Modality Selector">
                  {MODALITIES.map((mod) => (
                    <button
                      key={mod}
                      type="button"
                      onClick={() => setSelectedModality(mod)}
                      className={`rounded px-2.5 py-1 text-xs font-medium transition ${
                        selectedModality === mod
                          ? 'bg-slate-900 text-white'
                          : 'text-slate-700 hover:bg-slate-200/70'
                      }`}
                    >
                      {mod}
                    </button>
                  ))}
                </div>
                <select
                  aria-label="Molecular Subgroup Selector"
                  value={selectedSubgroup}
                  onChange={(e) => setSelectedSubgroup(e.target.value)}
                  className="rounded border border-slate-300 bg-white px-2.5 py-1.5 text-xs text-slate-700"
                >
                  {SUBGROUPS.map((sg) => (
                    <option key={sg} value={sg}>
                      {sg.replace('Cluster_', 'Molecular Subgroup ')}
                    </option>
                  ))}
                </select>
              </div>
            </div>

            {thresholdChartData.length > 0 && (
              <div className="h-64 w-full">
                <ResponsiveContainer width="100%" height={256}>
                  <BarChart data={thresholdChartData} margin={{ top: 10, right: 16, left: 0, bottom: 8 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                    <XAxis dataKey="subgroup" tick={{ fontSize: 12, fill: '#334155' }} />
                    <YAxis tick={{ fontSize: 12, fill: '#334155' }} />
                    <Tooltip />
                    <Legend wrapperStyle={{ fontSize: '12px' }} />
                    <Bar dataKey="ge05" name="|r_rb| >= 0.50 Count" fill="#1e293b" radius={[4, 4, 0, 0]} isAnimationActive={false} />
                    <Bar dataKey="ge03" name="|r_rb| >= 0.30 Count" fill="#94a3b8" radius={[4, 4, 0, 0]} isAnimationActive={false} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            )}

            <DataTable
              caption={`${selectedModality} top ${markers.top_n_per_subgroup} exploratory candidate markers for ${selectedSubgroup}`}
              columns={[
                { key: 'rank', header: 'Rank', align: 'right' },
                { key: 'feature_id', header: 'Feature ID' },
                { key: 'subgroup_label', header: 'Molecular Subgroup' },
                { key: 'direction', header: 'Direction' },
                { key: 'rank_biserial_corr', header: 'r_rb', align: 'right', render: (r) => formatNumber(r.rank_biserial_corr, 4) },
                { key: 'standardized_mean_diff_z', header: 'Mean Diff (z)', align: 'right', render: (r) => formatNumber(r.standardized_mean_diff_z, 4) },
                { key: 'median_diff_z', header: 'Median Diff (z)', align: 'right', render: (r) => formatNumber(r.median_diff_z, 4) },
                { key: 'raw_p_value', header: 'Raw p-value', align: 'right', render: (r) => formatPValue(r.raw_p_value) },
                { key: 'fdr_adjusted_p_value', header: 'Descriptive FDR p', align: 'right', render: (r) => formatPValue(r.fdr_adjusted_p_value) },
                { key: 'marker_status', header: 'Status' },
              ]}
              rows={topMarkerRows}
              rowKey={(r) => `${r.modality}_${r.subgroup_index}_${r.rank}_${r.feature_id}`}
            />
          </section>
        </>
      ) : null}

      <LimitationsPanel
        loading={state.loading}
        limitations={combinedLimitations}
        sourceNote={markers ? '/api/markers/summary' : null}
      />
    </div>
  )
}
