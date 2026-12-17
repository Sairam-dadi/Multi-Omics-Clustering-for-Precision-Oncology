import { useEffect, useMemo, useState } from 'react'
import { AlertTriangle, Info, RotateCcw, SlidersHorizontal, Sparkles } from 'lucide-react'
import {
  fetchPatientPredictorMetadata,
  submitPatientPredictorPrediction,
} from '../api/endpoints.js'
import PageHeader from '../components/layout/PageHeader.jsx'
import StatCard from '../components/common/StatCard.jsx'
import DataTable from '../components/common/DataTable.jsx'
import LimitationsPanel from '../components/common/LimitationsPanel.jsx'
import { formatInteger, formatNumber, formatPercentage } from '../utils/formatters.js'

const STRICT_FLOAT_REGEX = /^[+-]?(\d+(\.\d*)?|\.\d+)([eE][+-]?\d+)?$/

const FALLBACK_INPUT_SPECS = [
  { key: 'rna', label: 'RNA Value', modality: 'RNA', placeholder: '0.0' },
  { key: 'mirna', label: 'miRNA Value', modality: 'miRNA', placeholder: '0.0' },
  { key: 'methylation', label: 'Methylation Value', modality: 'Methylation', placeholder: '0.0' },
  { key: 'cnv', label: 'CNV Value', modality: 'CNV', placeholder: '0.0' },
]

const EMPTY_VALUES = { rna: '', mirna: '', methylation: '', cnv: '' }

function confidenceBadgeClasses(level) {
  if (level === 'High Confidence') {
    return 'border-slate-400 bg-slate-100 text-slate-900'
  }
  if (level === 'Moderate Confidence') {
    return 'border-amber-300 bg-amber-50 text-amber-900'
  }
  return 'border-amber-400 bg-amber-100 text-amber-950'
}

export default function PatientPredictorPage() {
  const [metaState, setMetaState] = useState({ loading: true, data: null, error: null })
  const [values, setValues] = useState(EMPTY_VALUES)
  const [activePresetId, setActivePresetId] = useState(null)
  const [fieldErrors, setFieldErrors] = useState({})
  const [submitState, setSubmitState] = useState({ loading: false, result: null, error: null })

  useEffect(() => {
    const controller = new AbortController()
    let active = true

    async function loadPredictorMeta() {
      setMetaState({ loading: true, data: null, error: null })
      try {
        const res = await fetchPatientPredictorMetadata({ signal: controller.signal })
        if (!active) return
        if (res.ok) {
          setMetaState({ loading: false, data: res.data, error: null })
        }
      } catch (err) {
        if (!active || err?.name === 'AbortError') return
        setMetaState({
          loading: false,
          data: null,
          error: err?.detail || err?.message || 'Unable to load experimental predictor metadata.',
        })
      }
    }

    loadPredictorMeta()
    return () => {
      active = false
      controller.abort()
    }
  }, [])

  const inputSpecs = useMemo(() => {
    if (Array.isArray(metaState.data?.inputs) && metaState.data.inputs.length === 4) {
      return metaState.data.inputs
    }
    return FALLBACK_INPUT_SPECS
  }, [metaState.data])

  const demoPresets = useMemo(() => {
    if (Array.isArray(metaState.data?.demo_presets)) {
      return metaState.data.demo_presets
    }
    return []
  }, [metaState.data])

  const benchmarkRows = useMemo(() => {
    const meta = metaState.data
    if (!meta) return []
    const rows = []

    const majCv = meta.majority_baseline?.cv5_oof_full_cohort
    const majTest = meta.majority_baseline?.held_out_test_20pct
    if (majCv) {
      rows.push({
        strategy: 'Majority Baseline (Always Group 2)',
        featureFormat: 'No omics inputs',
        cvAcc: formatPercentage(majCv.accuracy * 100, 2),
        cvBal: formatPercentage(majCv.balanced_accuracy * 100, 2),
        cvF1: formatNumber(majCv.macro_f1, 3),
        g4Recall: formatPercentage((majCv.per_class?.['Group 4']?.recall ?? 0) * 100, 1),
        testAcc: majTest ? formatPercentage(majTest.accuracy * 100, 2) : 'Not stored',
      })
    }

    const med = meta.aggregate_benchmarks?.median_z || {}
    Object.entries(med).forEach(([clfName, res]) => {
      const cv = res?.cv5_oof_full_cohort
      const te = res?.held_out_test_20pct
      if (!cv) return
      const label =
        clfName === 'RandomForest_Balanced'
          ? 'Experimental Random Forest 4-Scalar Surrogate (Active)'
          : clfName.replaceAll('_', ' ')
      rows.push({
        strategy: label,
        featureFormat: '4 Modality Median Z-Scores',
        cvAcc: formatPercentage(cv.accuracy * 100, 2),
        cvBal: formatPercentage(cv.balanced_accuracy * 100, 2),
        cvF1: formatNumber(cv.macro_f1, 3),
        g4Recall: formatPercentage((cv.per_class?.['Group 4']?.recall ?? 0) * 100, 1),
        testAcc: te ? formatPercentage(te.accuracy * 100, 2) : 'Not stored',
      })
    })

    const pc1 = meta.pc1_theoretical_upper_bound
    if (pc1?.cv5_oof_full_cohort) {
      rows.push({
        strategy: 'SVC RBF Balanced (PC1 Projection)',
        featureFormat: '4 Modality PC1 Scores (Needs 7,500 features)',
        cvAcc: formatPercentage(pc1.cv5_oof_full_cohort.accuracy * 100, 2),
        cvBal: formatPercentage(pc1.cv5_oof_full_cohort.balanced_accuracy * 100, 2),
        cvF1: formatNumber(pc1.cv5_oof_full_cohort.macro_f1, 3),
        g4Recall: formatPercentage((pc1.cv5_oof_full_cohort.per_class?.['Group 4']?.recall ?? 0) * 100, 1),
        testAcc: pc1.held_out_test_20pct
          ? formatPercentage(pc1.held_out_test_20pct.accuracy * 100, 2)
          : 'Not stored',
      })
    }

    return rows
  }, [metaState.data])

  function validateAllInputs() {
    const errors = {}
    const parsed = {}

    for (const spec of inputSpecs) {
      const raw = String(values[spec.key] ?? '').trim()
      if (!raw) {
        errors[spec.key] = `${spec.label} is required.`
        continue
      }
      if (!STRICT_FLOAT_REGEX.test(raw)) {
        errors[spec.key] = `${spec.label} must be a valid finite number (text, NaN, and Infinity are rejected).`
        continue
      }
      const num = Number(raw)
      if (!Number.isFinite(num)) {
        errors[spec.key] = `${spec.label} must be a finite number.`
        continue
      }
      if (
        typeof spec.permitted_min === 'number' &&
        typeof spec.permitted_max === 'number' &&
        (num < spec.permitted_min || num > spec.permitted_max)
      ) {
        errors[spec.key] = `${spec.label} (${num}) is outside the permitted TCGA-BRCA cohort range [${spec.permitted_min}, ${spec.permitted_max}].`
        continue
      }
      parsed[spec.key] = num
    }

    return { errors, parsed }
  }

  function handleChange(key, nextVal) {
    setActivePresetId(null)
    setValues((prev) => ({ ...prev, [key]: nextVal }))
    setFieldErrors((prev) => {
      if (!prev[key]) return prev
      const copy = { ...prev }
      delete copy[key]
      return copy
    })
  }

  function handleApplyPreset(preset) {
    if (!preset?.values) return
    setValues({
      rna: String(preset.values.rna ?? ''),
      mirna: String(preset.values.mirna ?? ''),
      methylation: String(preset.values.methylation ?? ''),
      cnv: String(preset.values.cnv ?? ''),
    })
    setActivePresetId(preset.id)
    setFieldErrors({})
    setSubmitState({ loading: false, result: null, error: null })
  }

  function handleReset() {
    setValues(EMPTY_VALUES)
    setActivePresetId(null)
    setFieldErrors({})
    setSubmitState({ loading: false, result: null, error: null })
  }

  async function handleSubmit(event) {
    event.preventDefault()
    const { errors, parsed } = validateAllInputs()
    if (Object.keys(errors).length > 0) {
      setFieldErrors(errors)
      setSubmitState({ loading: false, result: null, error: null })
      return
    }

    setFieldErrors({})
    setSubmitState({ loading: true, result: null, error: null })
    try {
      const res = await submitPatientPredictorPrediction(parsed)
      if (res.ok) {
        setSubmitState({ loading: false, result: res.data, error: null })
      }
    } catch (err) {
      if (err?.fieldErrors) {
        setFieldErrors(err.fieldErrors)
      }
      setSubmitState({
        loading: false,
        result: null,
        error: err?.detail || err?.message || 'Unable to reach prediction service.',
      })
    }
  }

  const meta = metaState.data
  const rfCv = meta?.surrogate_model?.validation_metrics?.cv5_oof_full_cohort
  const rfConf = meta?.surrogate_model?.validation_metrics?.confidence_calibration
  const g1Recall = rfCv?.per_class?.['Group 1']?.recall
  const g2Recall = rfCv?.per_class?.['Group 2']?.recall
  const g3Recall = rfCv?.per_class?.['Group 3']?.recall
  const g4Recall = rfCv?.per_class?.['Group 4']?.recall
  const activePreset = demoPresets.find((p) => p.id === activePresetId) || null
  const result = submitState.result

  return (
    <div className="space-y-6">
      <PageHeader
        title="Patient Molecular Group Predictor"
        description="Experimental four-scalar surrogate classifier approximating exploratory TCGA-BRCA molecular subgroups (Group 1–4) from four cohort-standardized modality medians."
        partition={meta?.target_partition || 'cnv_weighted'}
        partitionLabel={meta?.target_partition_label || null}
        showPartition={Boolean(meta?.target_partition_label)}
      />

      {metaState.error && (
        <div role="alert" className="rounded-lg border border-amber-300 bg-amber-50 p-4 text-sm text-amber-950 shadow-sm">
          <div className="flex items-start gap-2.5">
            <AlertTriangle className="mt-0.5 h-5 w-5 shrink-0 text-amber-700" aria-hidden="true" />
            <div>
              <p className="font-semibold">Experimental Predictor Metadata Unavailable</p>
              <p className="mt-1 text-xs">{metaState.error}</p>
            </div>
          </div>
        </div>
      )}

      {/* Scientific Status & Model Transparency Banner */}
      <section
        aria-label="Experimental Surrogate Model Status"
        className="rounded-lg border border-slate-300 bg-white p-5 shadow-sm"
      >
        <div className="flex items-start gap-3">
          <Info className="mt-0.5 h-5 w-5 shrink-0 text-slate-700" aria-hidden="true" />
          <div className="space-y-2 text-sm text-slate-700">
            <div className="flex flex-wrap items-center gap-2">
              <h2 className="text-base font-semibold text-slate-900">
                Active Model: {meta?.surrogate_model?.model_name || 'Experimental Random Forest 4-Scalar Surrogate'}
              </h2>
              <span className="rounded border border-amber-300 bg-amber-50 px-2.5 py-0.5 text-xs font-semibold text-amber-900">
                {meta?.prediction_enabled
                  ? 'Experimental 4-Scalar Surrogate Active (Exploratory Approximation)'
                  : 'Group Assignment Disabled'}
              </span>
            </div>

            {metaState.loading ? (
              <p className="text-xs text-slate-500">Loading surrogate validation metrics...</p>
            ) : meta ? (
              <>
                <p className="text-sm leading-relaxed text-slate-700">{meta.decision_summary}</p>
                <ul className="list-disc space-y-1 pl-5 text-xs leading-relaxed text-slate-600">
                  {(meta.scientific_findings || []).map((item, idx) => (
                    <li key={idx}>{item}</li>
                  ))}
                </ul>
              </>
            ) : (
              <p className="text-xs text-slate-600">
                Audited surrogate parameters could not be retrieved from backend metadata.
              </p>
            )}
          </div>
        </div>
      </section>

      {/* Summary Validation KPI Row */}
      {meta?.cohort_summary && (
        <section aria-label="Surrogate Cross-Validation Performance" className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
          <StatCard
            label="5-Fold CV Accuracy"
            value={rfCv ? formatPercentage(rfCv.accuracy * 100, 2) : 'Not stored'}
            sublabel={
              rfCv
                ? `Balanced Acc ${formatPercentage(rfCv.balanced_accuracy * 100, 2)} | Majority ${formatPercentage((meta.majority_baseline?.cv5_oof_full_cohort?.accuracy ?? 0) * 100, 2)}`
                : 'Evaluated on N=612 cohort'
            }
          />
          <StatCard
            label="5-Fold Balanced Accuracy"
            value={rfCv ? formatPercentage(rfCv.balanced_accuracy * 100, 2) : 'Not stored'}
            sublabel={
              rfCv
                ? `Macro-F1 ${formatNumber(rfCv.macro_f1, 3)} | Cohort N=${formatInteger(meta.cohort_summary.n_samples)}`
                : ''
            }
          />
          <StatCard
            label="High-Confidence CV Accuracy"
            value={
              rfConf?.high_confidence_oof_accuracy != null
                ? formatPercentage(rfConf.high_confidence_oof_accuracy * 100, 2)
                : 'Not stored'
            }
            sublabel={
              rfConf?.high_confidence_oof_coverage != null
                ? `Covers ${formatPercentage(rfConf.high_confidence_oof_coverage * 100, 1)} of samples (P >= 55%, margin >= 15%)`
                : 'OOF confidence benchmark'
            }
          />
          <StatCard
            label="Group-Wise CV Recall"
            value={g4Recall != null ? `G4: ${formatPercentage(g4Recall * 100, 1)}` : 'Not stored'}
            sublabel={
              g1Recall != null
                ? `G1 ${formatPercentage(g1Recall * 100, 1)} | G2 ${formatPercentage(g2Recall * 100, 1)} | G3 ${formatPercentage(g3Recall * 100, 1)}`
                : 'Group 4 overlaps with Group 2'
            }
          />
        </section>
      )}

      {/* Four-Input Form + Verified Cohort Presets */}
      <section aria-label="Four-Scalar Predictor Form" className="rounded-lg border border-slate-200 bg-white p-5 shadow-sm">
        <div className="mb-3 flex items-center gap-2">
          <SlidersHorizontal className="h-4 w-4 text-slate-600" aria-hidden="true" />
          <h2 className="text-base font-semibold text-slate-900">Four-Modality Input Form</h2>
        </div>

        <p className="mb-4 text-xs leading-relaxed text-slate-600">
          Enter exactly four numerical values representing <span className="font-semibold text-slate-800">cohort-standardized patient median z-scores</span> across the selected feature panels (N=612 TCGA-BRCA cohort). Negative values are permitted down to each modality&apos;s observed lower cohort bound. Four scalars approximate — and do not replicate — the original 7,500-feature clustering model.
        </p>

        {/* Four Demonstration Presets */}
        {demoPresets.length > 0 && (
          <div className="mb-5 rounded-md border border-slate-200 bg-slate-50 p-3.5">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-1.5 text-xs font-semibold text-slate-800">
                <Sparkles className="h-3.5 w-3.5 text-slate-600" aria-hidden="true" />
                <span>Verified Cohort Demonstration Examples (Not Real-Time Clinical Measurements)</span>
              </div>
              {activePreset && (
                <span className="text-[11px] font-medium text-slate-600">
                  Loaded: {activePreset.label} ({activePreset.original_cluster_label})
                </span>
              )}
            </div>
            <p className="mt-1 text-[11px] text-slate-600">
              Each quick-fill button populates de-identified TCGA-BRCA cohort median_z values verified against the exported Random Forest surrogate:
            </p>
            <div className="mt-2.5 flex flex-wrap gap-2">
              {demoPresets.map((preset) => {
                const isSelected = activePresetId === preset.id
                return (
                  <button
                    key={preset.id}
                    type="button"
                    onClick={() => handleApplyPreset(preset)}
                    className={`rounded-md border px-3 py-1.5 text-xs font-medium transition ${
                      isSelected
                        ? 'border-slate-900 bg-slate-900 text-white'
                        : 'border-slate-300 bg-white text-slate-800 hover:bg-slate-100'
                    }`}
                  >
                    {preset.label}
                  </button>
                )
              })}
            </div>
          </div>
        )}

        <form onSubmit={handleSubmit} noValidate className="space-y-5">
          <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
            {inputSpecs.map((spec) => {
              const errMsg = fieldErrors[spec.key]
              const hasRange =
                typeof spec.permitted_min === 'number' && typeof spec.permitted_max === 'number'
              return (
                <div key={spec.key} className="rounded-md border border-slate-200 bg-slate-50/70 p-3.5">
                  <label
                    htmlFor={`predictor-input-${spec.key}`}
                    className="block text-sm font-semibold text-slate-900"
                  >
                    {spec.label}
                  </label>
                  <p className="mt-0.5 text-[11px] text-slate-600">
                    {spec.unit || 'Cohort z-score units'}
                    {spec.selected_features_in_original_model
                      ? ` (${formatInteger(spec.selected_features_in_original_model)} features)`
                      : ''}
                  </p>

                  <input
                    id={`predictor-input-${spec.key}`}
                    name={spec.key}
                    type="text"
                    inputMode="decimal"
                    value={values[spec.key]}
                    onChange={(e) => handleChange(spec.key, e.target.value)}
                    placeholder={spec.placeholder ? `e.g., ${spec.placeholder}` : 'Enter number'}
                    aria-invalid={Boolean(errMsg)}
                    aria-describedby={`predictor-help-${spec.key}${errMsg ? ` predictor-err-${spec.key}` : ''}`}
                    className={`mt-2 block w-full rounded-md border bg-white px-3 py-2 text-sm tabular-nums text-slate-900 shadow-sm focus:outline-none focus:ring-2 ${
                      errMsg
                        ? 'border-rose-500 focus:ring-rose-500'
                        : 'border-slate-300 focus:border-slate-900 focus:ring-slate-900'
                    }`}
                  />

                  {hasRange && (
                    <p id={`predictor-help-${spec.key}`} className="mt-1.5 text-[11px] text-slate-600">
                      Permitted TCGA-BRCA cohort range:{' '}
                      <span className="font-medium tabular-nums text-slate-800">
                        [{spec.permitted_min}, {spec.permitted_max}]
                      </span>{' '}
                      | Median: <span className="tabular-nums">{spec.cohort_median}</span>
                      {spec.scale_explanation ? ` — ${spec.scale_explanation}` : ''}
                    </p>
                  )}

                  {errMsg && (
                    <p
                      id={`predictor-err-${spec.key}`}
                      role="alert"
                      className="mt-1.5 text-xs font-medium text-rose-700"
                    >
                      {errMsg}
                    </p>
                  )}
                </div>
              )
            })}
          </div>

          <div className="flex flex-wrap items-center gap-3">
            <button
              type="submit"
              disabled={submitState.loading}
              className="rounded-md bg-slate-900 px-4 py-2 text-sm font-medium text-white shadow-sm transition hover:bg-slate-800 disabled:opacity-60"
            >
              {submitState.loading ? 'Evaluating Surrogate Model...' : 'Predict Molecular Group'}
            </button>
            <button
              type="button"
              onClick={handleReset}
              className="inline-flex items-center gap-1.5 rounded-md border border-slate-300 bg-white px-4 py-2 text-sm font-medium text-slate-700 shadow-sm transition hover:bg-slate-100"
            >
              <RotateCcw className="h-4 w-4" aria-hidden="true" />
              <span>Reset</span>
            </button>
          </div>
        </form>

        {submitState.error && (
          <div role="alert" className="mt-4 rounded-md border border-rose-300 bg-rose-50 p-3.5 text-xs text-rose-900">
            <p className="font-semibold">Validation / Service Notice</p>
            <p className="mt-1">{submitState.error}</p>
          </div>
        )}
      </section>

      {/* Prediction Output */}
      {result && (
        <section
          aria-label="Prediction Outcome"
          role="status"
          className="space-y-4 rounded-lg border border-slate-300 bg-white p-5 shadow-sm"
        >
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-200 pb-3">
            <div>
              <p className="text-xs font-medium uppercase tracking-wide text-slate-500">
                Experimental Surrogate Output
              </p>
              <h2 className="text-lg font-semibold text-slate-900">
                {result.prediction_available && result.assigned_group
                  ? `Predicted Molecular Group: ${result.assigned_group}`
                  : 'No Molecular Group Assigned'}
                {result.original_cluster_label ? ` (${result.original_cluster_label} in Primary Partition)` : ''}
              </h2>
            </div>

            {result.confidence_level && (
              <span
                className={`rounded border px-3 py-1 text-xs font-semibold ${confidenceBadgeClasses(result.confidence_level)}`}
              >
                {result.confidence_level}
              </span>
            )}
          </div>

          {result.low_confidence_warning && result.ambiguity_warning && (
            <div
              role="alert"
              className="flex items-start gap-2.5 rounded-md border border-amber-300 bg-amber-50 p-3.5 text-xs text-amber-950"
            >
              <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-700" aria-hidden="true" />
              <div>
                <p className="font-semibold">Ambiguity / Low-Confidence Caution</p>
                <p className="mt-0.5 leading-relaxed">{result.ambiguity_warning}</p>
              </div>
            </div>
          )}

          {/* Top Metrics Grid */}
          {result.prediction_available && (
            <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
              <div className="rounded border border-slate-200 bg-slate-50 p-3">
                <p className="text-[11px] font-medium text-slate-500">Top Vote Share</p>
                <p className="mt-0.5 text-lg font-semibold tabular-nums text-slate-900">
                  {result.top_probability_pct != null ? `${formatNumber(result.top_probability_pct, 2)}%` : 'N/A'}
                </p>
                <p className="text-[11px] text-slate-600">{result.assigned_group}</p>
              </div>
              <div className="rounded border border-slate-200 bg-slate-50 p-3">
                <p className="text-[11px] font-medium text-slate-500">Top-2 Probability Margin</p>
                <p className="mt-0.5 text-lg font-semibold tabular-nums text-slate-900">
                  {result.probability_margin_pct != null ? `${formatNumber(result.probability_margin_pct, 2)}%` : 'N/A'}
                </p>
                <p className="text-[11px] text-slate-600">
                  Margin over {result.second_best_group || 'runner-up'}
                </p>
              </div>
              <div className="rounded border border-slate-200 bg-slate-50 p-3">
                <p className="text-[11px] font-medium text-slate-500">Surrogate CV Accuracy (All 4 Groups)</p>
                <p className="mt-0.5 text-lg font-semibold tabular-nums text-slate-900">
                  {result.validation_summary?.cv5_accuracy != null
                    ? formatPercentage(result.validation_summary.cv5_accuracy * 100, 2)
                    : '62.58%'}
                </p>
                <p className="text-[11px] text-slate-600">
                  Balanced Acc{' '}
                  {result.validation_summary?.cv5_balanced_accuracy != null
                    ? formatPercentage(result.validation_summary.cv5_balanced_accuracy * 100, 2)
                    : '63.46%'}
                </p>
              </div>
            </div>
          )}

          {/* Four-Group Probability Bars */}
          {Array.isArray(result.group_probabilities) && result.group_probabilities.length > 0 && (
            <div className="space-y-2.5 rounded-md border border-slate-200 bg-slate-50/70 p-4">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <h3 className="text-xs font-semibold uppercase tracking-wide text-slate-800">
                  Class Probability Distribution Across All Four Groups (Sums to 100%)
                </h3>
                <span className="text-[11px] text-slate-500">Tree-vote proportion in 4-scalar space</span>
              </div>
              <div className="space-y-2">
                {result.group_probabilities.map((item) => {
                  const isPredicted = item.group === result.assigned_group
                  return (
                    <div key={item.group} className="space-y-1">
                      <div className="flex items-center justify-between text-xs">
                        <span className={isPredicted ? 'font-semibold text-slate-900' : 'text-slate-700'}>
                          {item.group} ({item.original_cluster_label})
                          {isPredicted ? ' — Predicted' : ''}
                        </span>
                        <span className="font-medium tabular-nums text-slate-900">
                          {formatNumber(item.percentage, 2)}%
                        </span>
                      </div>
                      <div className="h-2.5 w-full overflow-hidden rounded-full bg-slate-200">
                        <div
                          className={`h-full rounded-full ${isPredicted ? 'bg-slate-800' : 'bg-slate-400'}`}
                          style={{ width: `${Math.min(100, Math.max(0, item.percentage))}%` }}
                        />
                      </div>
                    </div>
                  )
                })}
              </div>
            </div>
          )}

          <p className="text-sm leading-relaxed text-slate-800">{result.message}</p>
          <p className="text-xs leading-relaxed text-slate-600">{result.explanation}</p>
          {result.confidence_note && (
            <p className="rounded border border-slate-200 bg-slate-50 px-3 py-2 text-xs text-slate-700">
              <span className="font-semibold">Confidence Interpretation:</span> {result.confidence_note}
            </p>
          )}

          <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
            <div className="rounded border border-slate-200 bg-slate-50 p-3.5 text-xs space-y-1.5">
              <p className="font-semibold text-slate-900">Validated Submitted Values</p>
              <p className="tabular-nums text-slate-700">
                RNA Value: <span className="font-medium">{result.submitted_values?.rna}</span> |{' '}
                miRNA Value: <span className="font-medium">{result.submitted_values?.mirna}</span>
              </p>
              <p className="tabular-nums text-slate-700">
                Methylation Value: <span className="font-medium">{result.submitted_values?.methylation}</span> |{' '}
                CNV Value: <span className="font-medium">{result.submitted_values?.cnv}</span>
              </p>
            </div>

            <div className="rounded border border-slate-200 bg-slate-50 p-3.5 text-xs space-y-1.5">
              <p className="font-semibold text-slate-900">Model &amp; Inference Provenance</p>
              <p className="text-slate-700">
                <span className="font-medium">Model:</span> {result.model_name}
              </p>
              <p className="text-slate-700">
                <span className="font-medium">Method:</span> {result.prediction_method}
              </p>
            </div>
          </div>
        </section>
      )}

      {/* Empirical Benchmarks */}
      {benchmarkRows.length > 0 && (
        <section aria-label="Four-Scalar Surrogate Validation Benchmarks" className="space-y-3">
          <div>
            <h2 className="text-base font-semibold text-slate-900">
              Empirical Evaluation Against Original Molecular Subgroups (N=612, 5-Fold Stratified CV &amp; 20% Test Split)
            </h2>
            <p className="text-xs text-slate-600">
              All scalers and models were evaluated strictly out-of-fold / on held-out test samples. Even the best balanced four-scalar model has 43.1% Group 4 recall because global medians cannot capture all 7,500 features.
            </p>
          </div>
          <DataTable
            caption="Cross-validated and held-out test metrics comparing four-scalar surrogates against the majority baseline"
            columns={[
              { key: 'strategy', header: 'Model' },
              { key: 'featureFormat', header: '4-Input Representation' },
              { key: 'cvAcc', header: 'CV Accuracy', align: 'right' },
              { key: 'cvBal', header: 'CV Balanced Acc', align: 'right' },
              { key: 'cvF1', header: 'CV Macro-F1', align: 'right' },
              { key: 'g4Recall', header: 'Group 4 Recall (CV)', align: 'right' },
              { key: 'testAcc', header: 'Test Accuracy', align: 'right' },
            ]}
            rows={benchmarkRows}
            rowKey={(r) => `${r.strategy}-${r.featureFormat}`}
          />
        </section>
      )}

      <LimitationsPanel
        loading={metaState.loading}
        limitations={result?.limitations || meta?.limitations}
        sourceNote="/api/patient-predictor/metadata"
      />
    </div>
  )
}
