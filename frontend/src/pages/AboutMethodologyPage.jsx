import { useEffect, useMemo, useState } from 'react'
import { AlertTriangle } from 'lucide-react'
import {
  fetchClinicalAssociations,
  fetchClusterSummary,
  fetchMarkersSummary,
  fetchSurvivalCox,
  fetchSurvivalSummary,
  fetchValidationSummary,
} from '../api/endpoints.js'
import { usePartition } from '../context/PartitionContext.jsx'
import { PERSISTENT_FOOTER_TEXT } from '../components/layout/AppShell.jsx'
import PageHeader from '../components/layout/PageHeader.jsx'
import StatCard from '../components/common/StatCard.jsx'
import DataTable from '../components/common/DataTable.jsx'
import LimitationsPanel from '../components/common/LimitationsPanel.jsx'
import {
  formatInteger,
  formatNumber,
  formatPValue,
  formatRMST,
  formatStatisticalComparison,
  normalizeMultipleTestingFamily,
} from '../utils/formatters.js'

const PIPELINE_STEPS = [
  'Data Acquisition & Cohort Harmonization: Matched TCGA-BRCA primary solid tumor samples across four omics platforms and clinical/follow-up archives, strictly isolating the 612 four-omics cohort and 741 three-omics metadata cohort.',
  'Memory-Aware Preprocessing: Variance-based feature selection (including two-pass streaming variance selection over 485,577 methylation probes on an 8 GB RAM budget) and cohort z-score standardization.',
  'Modality-Specific PCA: Independent dimensionality reduction within RNA (30 PCs), miRNA (30 PCs), DNA methylation (30 PCs), and CNV (12 PCs).',
  'Early-Fusion Integration (with SNF Benchmark): Weighted concatenation across modality PCs followed by 25-component Joint PCA under 1/sqrt(d_m) baseline and equal-variance sensitivity weighting, benchmarked against Similarity Network Fusion.',
  'K-Means Clustering: Partitioning into k=4 exploratory molecular subgroups (with k=2..8 parameter sweeps and Ward/Spectral/Consensus algorithm comparisons in the primary partition).',
  'Cluster Stability Assessment: Bootstrap resampling pairwise Adjusted Rand Index (ARI) and separated Consensus Clustering CDF AUC diagnostics.',
  'Clinical Association Analysis: Chi-square tests with Cramér’s V for AJCC main stage and collapsed histology, Kruskal–Wallis H-test for age at diagnosis, and 4-test family Benjamini-Hochberg FDR adjustment.',
  'Kaplan–Meier Survival Analysis: Overall survival estimation preserving the 7 zero-day records (excluding 1 missing OS duration), curves truncated where n_risk < 10, and analytical Greenwood 5-year RMST (tau = 1826.25 days).',
  'Cox Proportional Hazards Modeling: Exploratory multivariable Stages I–III and merged Stage Other/Unknown models reporting EPV, Harrell C-index, likelihood-ratio tests, sequential exclusion flow, and Schoenfeld rank PH diagnostics.',
  'Exploratory Candidate Marker Analysis: Post-clustering descriptive one-vs-rest Mann-Whitney U comparisons and rank-biserial effect-size counts on variance-selected subsets (subject to selection circularity).',
]

export default function AboutMethodologyPage() {
  const { partition, resolvePartitionLabel, registerPartitionLabel, metadata, health, bootError } = usePartition()

  const [state, setState] = useState({
    loading: true,
    cluster: null,
    survival: null,
    cox: null,
    clinical: null,
    markersRes: null,
    validation: null,
    notStoredSections: {},
    requestErrors: [],
    errorByKey: {},
  })

  useEffect(() => {
    const controller = new AbortController()
    let active = true

    async function loadAllSummary() {
      setState({
        loading: true,
        cluster: null,
        survival: null,
        cox: null,
        clinical: null,
        markersRes: null,
        validation: null,
        notStoredSections: {},
        requestErrors: [],
        errorByKey: {},
      })

      const opts = { signal: controller.signal }
      const specs = [
        { key: 'cluster', label: 'Clustering summary', fn: () => fetchClusterSummary(partition, opts) },
        { key: 'survival', label: 'Survival summary', fn: () => fetchSurvivalSummary(partition, opts) },
        { key: 'cox', label: 'Cox models', fn: () => fetchSurvivalCox(partition, opts) },
        { key: 'clinical', label: 'Clinical associations', fn: () => fetchClinicalAssociations(partition, opts) },
        { key: 'markers', label: 'Candidate markers', fn: () => fetchMarkersSummary(partition, opts) },
        { key: 'validation', label: 'Validation summary', fn: () => fetchValidationSummary(partition, opts) },
      ]
      const settled = await Promise.allSettled(specs.map((s) => s.fn()))

      if (!active) return

      const dataMap = {}
      const notStoredSections = {}
      const requestErrors = []
      const errorByKey = {}

      settled.forEach((result, idx) => {
        const { key, label } = specs[idx]
        if (result.status === 'fulfilled') {
          const val = result.value
          if (val?.ok) {
            dataMap[key] = val.data
          } else if (val?.notStored) {
            notStoredSections[key] = val.detail || 'Not stored for active partition (HTTP 404).'
          }
          if (key === 'markers') {
            dataMap.markersRes = val
          }
        } else if (result.reason?.name !== 'AbortError') {
          const msg = result.reason?.detail || result.reason?.message || 'Unable to reach backend API.'
          errorByKey[key] = msg
          requestErrors.push({ key, label, message: msg })
        }
      })

      if (dataMap.cluster) registerPartitionLabel(dataMap.cluster.partition, dataMap.cluster.partition_label)
      if (dataMap.validation) registerPartitionLabel(dataMap.validation.partition, dataMap.validation.partition_label)

      setState({
        loading: false,
        cluster: dataMap.cluster || null,
        survival: dataMap.survival || null,
        cox: dataMap.cox || null,
        clinical: dataMap.clinical || null,
        markersRes: dataMap.markersRes || null,
        validation: dataMap.validation || null,
        notStoredSections,
        requestErrors,
        errorByKey,
      })
    }

    loadAllSummary()
    return () => {
      active = false
      controller.abort()
    }
  }, [partition, registerPartitionLabel])

  const activeLabel = resolvePartitionLabel(partition, state.cluster || state.validation)
  const cohortSizes = metadata?.cohort_sizes
  const logrank = state.survival?.logrank_testing?.overall_multivariate_test
  const rmst = formatRMST(state.survival?.overall_cohort?.rmst_5year)
  const pmCox = state.cox?.primary_model_stages_I_to_III
  const mergedCox = state.cox?.sensitivity_model_other_unknown_merged

  const fdrMap = useMemo(() => {
    const map = {}
    normalizeMultipleTestingFamily(state.clinical?.multiple_testing_family).forEach((item) => {
      map[item.testName.toLowerCase()] = item.fdrP
    })
    return map
  }, [state.clinical])

  const stageAssoc = state.clinical?.ajcc_stage_main_I_III
  const histAssoc = state.clinical?.histology_collapsed
  const ageKw = state.clinical?.age_at_diagnosis?.nonparametric_kruskal_wallis

  const stageComp = formatStatisticalComparison(
    stageAssoc?.p_value,
    stageAssoc?.fdr_adjusted_p_value ?? fdrMap['ajcc stage main'],
  )
  const histComp = formatStatisticalComparison(
    histAssoc?.p_value,
    histAssoc?.fdr_adjusted_p_value ?? fdrMap['histology collapsed'],
  )
  const ageComp = formatStatisticalComparison(
    ageKw?.p_value,
    ageKw?.fdr_adjusted_p_value ?? fdrMap['age kruskal wallis'],
  )

  const verifiedLimitations = useMemo(() => {
    const items = [
      ...(Array.isArray(state.validation?.limitations) ? state.validation.limitations : []),
      ...(Array.isArray(state.survival?.limitations) ? state.survival.limitations : []),
    ]
    return items.length > 0 ? Array.from(new Set(items)) : null
  }, [state.validation, state.survival])

  const limSourceNote =
    state.validation?.limitations && state.survival?.limitations
      ? '/api/validation/summary & /api/survival/summary'
      : state.validation?.limitations
        ? '/api/validation/summary'
        : state.survival?.limitations
          ? '/api/survival/summary'
          : null

  return (
    <div className="space-y-6">
      <PageHeader
        title="About & Methodology"
        description="Academic background, dataset scope, implemented multi-omics pipeline, verified findings for the active partition, and responsible research framing."
        partition={partition}
        partitionLabel={activeLabel}
        showPartition
      />

      {(bootError || state.requestErrors.length > 0) && (
        <div
          role="alert"
          className="rounded-lg border border-amber-300 bg-amber-50 p-4 text-sm text-amber-950 shadow-sm"
        >
          <div className="flex items-start gap-2.5">
            <AlertTriangle className="mt-0.5 h-5 w-5 shrink-0 text-amber-700" aria-hidden="true" />
            <div className="space-y-1">
              <p className="font-semibold">Backend API / Network Request Warning</p>
              <p className="text-xs leading-relaxed text-amber-900">
                One or more API requests failed rather than returning an intentional HTTP 404 &ldquo;Not stored&rdquo; status. Sections whose requests succeeded remain visible below; failed items are not replaced with placeholder metrics.
              </p>
              <ul className="list-disc pl-5 text-xs text-amber-900">
                {bootError && <li>API health &amp; metadata: {bootError}</li>}
                {state.requestErrors.map((errItem) => (
                  <li key={errItem.key}>
                    {errItem.label}: {errItem.message}
                  </li>
                ))}
              </ul>
            </div>
          </div>
        </div>
      )}

      {/* A. Project Overview */}
      <section aria-label="Project Overview" className="space-y-3 rounded-lg border border-slate-200 bg-white p-5 shadow-sm">
        <h2 className="text-base font-semibold text-slate-900">A. Project Overview</h2>
        <div className="grid grid-cols-1 gap-3 text-sm text-slate-700 md:grid-cols-2">
          <div>
            <p className="text-xs font-medium uppercase tracking-wide text-slate-500">Official Academic Title</p>
            <p className="mt-1 font-semibold text-slate-900">
              Integrative Analysis of Multi-Omics Data for Cancer Heterogeneity and Clinical Outcome Prediction
            </p>
          </div>
          <div>
            <p className="text-xs font-medium uppercase tracking-wide text-slate-500">Application Name</p>
            <p className="mt-1 font-semibold text-slate-900">Multi-Omics Clustering for Precision Oncology</p>
          </div>
        </div>
        <p className="text-sm leading-relaxed text-slate-700">
          This study investigates molecular heterogeneity exclusively within breast invasive carcinoma using publicly available{' '}
          <span className="font-medium text-slate-900">{metadata?.dataset_name || 'TCGA-BRCA'}</span> multi-omics profiles. No multi-cancer cohorts or external clinical validation cohorts are included.
        </p>
      </section>

      {/* B. Research Objectives */}
      <section aria-label="Research Objectives" className="space-y-2.5 rounded-lg border border-slate-200 bg-white p-5 shadow-sm">
        <h2 className="text-base font-semibold text-slate-900">B. Research Objectives</h2>
        <ul className="list-disc space-y-1.5 pl-5 text-sm text-slate-700">
          <li>Integrate four complementary molecular omics modalities (RNA expression, miRNA expression, DNA methylation, and somatic CNV) on a matched primary tumor cohort.</li>
          <li>Identify exploratory k=4 molecular subgroups and assess algorithmic stability alongside internal geometry.</li>
          <li>Compare baseline sqrt-dimension early fusion weighting against equal-variance early fusion sensitivity and Similarity Network Fusion (SNF).</li>
          <li>Evaluate subgroup associations with baseline AJCC pathologic stage, histological classification, and age at diagnosis with Benjamini-Hochberg FDR control.</li>
          <li>Assess overall survival differences via Kaplan–Meier estimation, 5-year Greenwood RMST, log-rank tests, and exploratory multivariable Cox proportional hazards regression.</li>
          <li>Characterize descriptive post-clustering molecular features while explicitly disclosing selection circularity and offline annotation coverage limits.</li>
        </ul>
      </section>

      {/* C. Data Modalities & Cohort Sizes */}
      <section aria-label="Data Modalities" className="space-y-4">
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
          <StatCard label="4-Omics Primary Cohort" value={formatInteger(cohortSizes?.four_omics_primary)} sublabel="Clustering, clinical & Cox base cohort" />
          <StatCard label="3-Omics Metadata Cohort" value={formatInteger(cohortSizes?.three_omics_comparison)} sublabel="Cohort intersection count only" />
          <StatCard label="Survival Evaluable Cohort" value={formatInteger(cohortSizes?.survival_evaluable)} sublabel={`${formatInteger(cohortSizes?.observed_death_events)} death events; ${formatInteger(cohortSizes?.zero_day_records_preserved)} zero-day preserved`} />
          <StatCard label="Backend API Health" value={health?.status || 'Checking...'} sublabel={health?.app_version ? `Version ${health.app_version}` : null} />
        </div>

        <DataTable
          caption="Four TCGA-BRCA omics modalities integrated"
          columns={[
            { key: 'modality', header: 'Omics Modality' },
            { key: 'raw_features', header: 'Raw Feature Count', align: 'right', render: (r) => formatInteger(r.raw_features) },
            { key: 'selected_features', header: 'Selected High-Variance Features', align: 'right', render: (r) => formatInteger(r.selected_features) },
            { key: 'preprocessing_notes', header: 'Preprocessing Notes' },
          ]}
          rows={metadata?.selected_features || []}
          rowKey={(r) => r.modality}
        />
      </section>

      {/* D. Implemented Pipeline Methodology */}
      <section aria-label="Methodology Pipeline" className="space-y-3 rounded-lg border border-slate-200 bg-white p-5 shadow-sm">
        <h2 className="text-base font-semibold text-slate-900">D. Implemented Pipeline Methodology</h2>
        <ol className="list-decimal space-y-2 pl-5 text-sm leading-relaxed text-slate-700">
          {PIPELINE_STEPS.map((step, i) => (
            <li key={i}>{step}</li>
          ))}
        </ol>
      </section>

      {/* E. Main Research Findings (Active Partition Live Summary) */}
      <section aria-label="Main Research Findings" className="space-y-4 rounded-lg border border-slate-200 bg-white p-5 shadow-sm">
        <div>
          <h2 className="text-base font-semibold text-slate-900">
            E. Main Research Findings — Active Partition: {activeLabel}
          </h2>
          <p className="mt-1 text-xs text-slate-600">
            All metrics below are loaded live from the backend API for the active partition. Inferential hypothesis tests (log-rank, chi-square, Kruskal–Wallis, Cox models) are distinguished from descriptive exploratory comparisons (PAM50-like comparator, post-clustering candidate marker ranks).
          </p>
        </div>

        {state.loading ? (
          <p className="text-sm text-slate-500">Loading live findings summary...</p>
        ) : (
          <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
            <div className="rounded border border-slate-200 bg-slate-50 p-3.5 text-xs space-y-1.5 text-slate-700">
              <h3 className="text-sm font-semibold text-slate-900">Clustering Configuration &amp; Internal Metrics</h3>
              {state.errorByKey.cluster ? (
                <p className="font-medium text-amber-800">
                  Request failed (API/network error): {state.errorByKey.cluster}
                </p>
              ) : state.notStoredSections.cluster ? (
                <p className="text-slate-600">{state.notStoredSections.cluster}</p>
              ) : (
                <>
                  <p><span className="font-medium">Method:</span> {state.cluster?.clustering_method || 'Not stored'}</p>
                  <p>
                    <span className="font-medium">Molecular Subgroup Sizes (N={formatInteger(state.cluster?.total_patients)}):</span>{' '}
                    {(state.cluster?.cluster_sizes || []).map((c) => `${c.cluster_id.replace('Cluster', 'Subgroup')}: ${c.size}`).join(' | ') || 'Not stored'}
                  </p>
                  <p className="tabular-nums">
                    <span className="font-medium">Silhouette:</span> {formatNumber(state.cluster?.metrics?.silhouette_score)} |{' '}
                    <span className="font-medium">Stability ARI:</span> {formatNumber(state.cluster?.metrics?.bootstrap_stability_ari)} |{' '}
                    <span className="font-medium">PAM50-like ARI (descriptive):</span> {formatNumber(state.cluster?.metrics?.exploratory_pam50_ari)}
                  </p>
                </>
              )}
            </div>

            <div className="rounded border border-slate-200 bg-slate-50 p-3.5 text-xs space-y-1.5 text-slate-700">
              <h3 className="text-sm font-semibold text-slate-900">Overall Survival &amp; Log-Rank (Inferential)</h3>
              {state.errorByKey.survival ? (
                <p className="font-medium text-amber-800">
                  Request failed (API/network error): {state.errorByKey.survival}
                </p>
              ) : state.notStoredSections.survival ? (
                <p className="text-slate-600">{state.notStoredSections.survival}</p>
              ) : (
                <>
                  <p className="tabular-nums"><span className="font-medium">Cohort 5-Yr RMST:</span> {rmst.summaryText}</p>
                  <p className="tabular-nums">
                    <span className="font-medium">Multivariate Log-Rank:</span> χ² = {formatNumber(logrank?.test_statistic_chi2, 4)}, raw p = {formatPValue(logrank?.p_value)} (df={logrank?.degrees_of_freedom ?? '—'})
                  </p>
                  <p>
                    <span className="font-medium">Interpretation:</span>{' '}
                    {logrank ? (
                      logrank.is_significant ? 'p < 0.05' : 'Not statistically significant (p >= 0.05); discovered molecular subgroups do not stratify overall survival in unadjusted testing.'
                    ) : 'Not stored'}
                  </p>
                </>
              )}
            </div>

            <div className="rounded border border-slate-200 bg-slate-50 p-3.5 text-xs space-y-1.5 text-slate-700">
              <h3 className="text-sm font-semibold text-slate-900">Clinical Associations (Inferential, 4-Test BH-FDR)</h3>
              {state.errorByKey.clinical ? (
                <p className="font-medium text-amber-800">
                  Request failed (API/network error): {state.errorByKey.clinical}
                </p>
              ) : state.notStoredSections.clinical ? (
                <p className="text-slate-600">{state.notStoredSections.clinical}</p>
              ) : (
                <>
                  <p className="tabular-nums">
                    <span className="font-medium">AJCC Stage I–III:</span> N={formatInteger(stageAssoc?.analyzed_patients)}, V={formatNumber(stageAssoc?.cramers_v, 4)}, raw p={stageComp.rawFormatted}, FDR p={stageComp.fdrFormatted}
                  </p>
                  <p className="tabular-nums">
                    <span className="font-medium">Histology (3-Class):</span> N={formatInteger(histAssoc?.analyzed_patients)}, V={formatNumber(histAssoc?.cramers_v, 4)}, raw p={histComp.rawFormatted}, FDR p={histComp.fdrFormatted}
                  </p>
                  <p className="tabular-nums">
                    <span className="font-medium">Age (Kruskal–Wallis):</span> raw p={ageComp.rawFormatted}, FDR p={ageComp.fdrFormatted}, ε²={formatNumber(ageKw?.epsilon_squared, 4)}
                  </p>
                </>
              )}
            </div>

            <div className="rounded border border-slate-200 bg-slate-50 p-3.5 text-xs space-y-1.5 text-slate-700">
              <h3 className="text-sm font-semibold text-slate-900">Exploratory Cox &amp; Marker Scope</h3>
              {state.errorByKey.cox ? (
                <p className="font-medium text-amber-800">
                  Cox models request failed (API/network error): {state.errorByKey.cox}
                </p>
              ) : state.notStoredSections.cox ? (
                <p className="text-slate-600">{state.notStoredSections.cox}</p>
              ) : (
                <>
                  <p className="tabular-nums">
                    <span className="font-medium">Primary Stages I–III Cox:</span> N={formatInteger(pmCox?.n_patients)}, {formatInteger(pmCox?.n_events)} events, EPV={formatNumber(pmCox?.events_per_variable_epv, 2)}, C-index={formatNumber(pmCox?.concordance_index, 4)}
                  </p>
                  <p className="tabular-nums">
                    <span className="font-medium">Merged Other/Unknown Cox:</span> N={formatInteger(mergedCox?.n_patients)}, {formatInteger(mergedCox?.n_events)} events, EPV={formatNumber(mergedCox?.events_per_variable_epv, 2)}, C-index={formatNumber(mergedCox?.concordance_index, 4)}
                  </p>
                </>
              )}
              <p>
                <span className="font-medium">Candidate Markers:</span>{' '}
                {state.errorByKey.markers ? (
                  <span className="font-medium text-amber-800">
                    Request failed (API/network error): {state.errorByKey.markers}
                  </span>
                ) : state.markersRes?.notStored ? (
                  'Not stored for equal_variance sensitivity (HTTP 404).'
                ) : state.markersRes?.ok ? (
                  Object.entries(state.markersRes.data.statistical_method?.annotation_summary || {})
                    .map(([mod, txt]) => `${mod}: ${txt}`)
                    .join(' ')
                ) : (
                  'Not stored'
                )}
              </p>
            </div>
          </div>
        )}
      </section>

      {/* F. Backend-Retrieved Research Limitations */}
      <section aria-label="Research Limitations Section" className="space-y-2">
        <h2 className="text-base font-semibold text-slate-900">F. Verified Research Limitations</h2>
        <LimitationsPanel
          loading={state.loading}
          limitations={verifiedLimitations}
          sourceNote={limSourceNote}
        />
      </section>

      {/* G. Responsible Research Statement */}
      <section aria-label="Responsible Research Statement" className="rounded-lg border border-slate-300 bg-slate-100 p-5 text-sm text-slate-800">
        <h2 className="text-base font-semibold text-slate-900">G. Responsible Research Statement</h2>
        <p className="mt-2 font-medium text-slate-900">{PERSISTENT_FOOTER_TEXT}</p>
        <p className="mt-1.5 text-xs leading-relaxed text-slate-700">
          This platform presents retrospective, exploratory bioinformatics analyses conducted strictly on TCGA-BRCA research data for academic and educational demonstration. Discovered molecular subgroups and post-clustering molecular associations have not undergone external validation and must not be used for patient diagnosis, prognosis, or therapeutic decision-making.
        </p>
      </section>
    </div>
  )
}
