import { useEffect, useMemo, useState } from 'react'
import { AlertTriangle, Info, RotateCcw, SlidersHorizontal } from 'lucide-react'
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

export default function PatientPredictorPage() {
  const [metaState, setMetaState] = useState({ loading: true, data: null, error: null })
  const [values, setValues] = useState(EMPTY_VALUES)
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
        cvAcc: formatPercentage(majCv.accuracy * 100, 1),
        cvBal: formatPercentage(majCv.balanced_accuracy * 100, 1),
        cvF1: formatNumber(majCv.macro_f1, 3),
        g4Recall: formatPercentage((majCv.per_class?.['Group 4']?.recall ?? 0) * 100, 1),
        testAcc: majTest ? formatPercentage(majTest.accuracy * 100, 1) : 'Not stored',
      })
    }

    const med = meta.aggregate_benchmarks?.median_z || {}
    Object.entries(med).forEach(([clfName, res]) => {
      const cv = res?.cv5_oof_full_cohort
      const te = res?.held_out_test_20pct
      if (!cv) return
      rows.push({
        strategy: clfName.replaceAll('_', ' '),
        featureFormat: '4 Modality Median Z-Scores',
        cvAcc: formatPercentage(cv.accuracy * 100, 1),
        cvBal: formatPercentage(cv.balanced_accuracy * 100, 1),
        cvF1: formatNumber(cv.macro_f1, 3),
        g4Recall: formatPercentage((cv.per_class?.['Group 4']?.recall ?? 0) * 100, 1),
        testAcc: te ? formatPercentage(te.accuracy * 100, 1) : 'Not stored',
      })
    })

    const pc1 = meta.pc1_theoretical_upper_bound
    if (pc1?.cv5_oof_full_cohort) {
      rows.push({
        strategy: 'SVC RBF Balanced (PC1 Projection)',
        featureFormat: '4 Modality PC1 Scores (Needs 7,500 features)',
        cvAcc: formatPercentage(pc1.cv5_oof_full_cohort.accuracy * 100, 1),
        cvBal: formatPercentage(pc1.cv5_oof_full_cohort.balanced_accuracy * 100, 1),
        cvF1: formatNumber(pc1.cv5_oof_full_cohort.macro_f1, 3),
        g4Recall: formatPercentage((pc1.cv5_oof_full_cohort.per_class?.['Group 4']?.recall ?? 0) * 100, 1),
        testAcc: pc1.held_out_test_20pct
          ? formatPercentage(pc1.held_out_test_20pct.accuracy * 100, 1)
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
    setValues((prev) => ({ ...prev, [key]: nextVal }))
    setFieldErrors((prev) => {
      if (!prev[key]) return prev
      const copy = { ...prev }
      delete copy[key]
      return copy
    })
  }

  function handleReset() {
    setValues(EMPTY_VALUES)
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

  return (
    <div className="space-y-6">
      <PageHeader
        title="Patient Molecular Group Predictor"
        description="Experimental feasibility interface evaluating whether four single-value modality summaries (RNA, miRNA, Methylation, CNV) can assign a sample to the four exploratory TCGA-BRCA molecular subgroups."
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

      {/* Scientific Feasibility Gate Notice */}
      <section
        aria-label="Scientific Feasibility Audit Status"
        className="rounded-lg border border-slate-300 bg-white p-5 shadow-sm"
      >
        <div className="flex items-start gap-3">
          <Info className="mt-0.5 h-5 w-5 shrink-0 text-slate-700" aria-hidden="true" />
          <div className="space-y-2 text-sm text-slate-700">
            <div className="flex flex-wrap items-center gap-2">
              <h2 className="text-base font-semibold text-slate-900">
                Experimental Feasibility Status:
              </h2>
              <span className="rounded border border-amber-300 bg-amber-50 px-2.5 py-0.5 text-xs font-semibold text-amber-900">
                {meta?.prediction_enabled
                  ? 'Experimental Surrogate Enabled'
                  : 'Group Assignment Disabled — Insufficient 4-Scalar Validity'}
              </span>
            </div>

            {metaState.loading ? (
              <p className="text-xs text-slate-500">Loading Phase 2 feasibility evaluation...</p>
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
                Audited parameters could not be retrieved from backend metadata. Predictions will not be fabricated.
              </p>
            )}
          </div>
        </div>
      </section>

      {/* Summary KPI Row */}
      {meta?.cohort_summary && (
        <section aria-label="Original Reference Cohort Scope" className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
          <StatCard
            label="Original Cohort Size"
            value={formatInteger(meta.cohort_summary.n_samples)}
            sublabel={`Train ${formatInteger(meta.cohort_summary.train_split_n)} / Test ${formatInteger(meta.cohort_summary.held_out_test_n)}`}
          />
          <StatCard
            label="Original Feature Space"
            value={formatInteger(meta.cohort_summary.original_feature_count)}
            sublabel={`${formatInteger(meta.cohort_summary.original_joint_pca_components)} Joint PCs (K-Means k=4)`}
          />
          <StatCard
            label="Majority Baseline Accuracy"
            value={formatPercentage((meta.majority_baseline?.cv5_oof_full_cohort?.accuracy ?? 0) * 100, 1)}
            sublabel="Predicting Group 2 (n=243)"
          />
          <StatCard
            label="Median-Z Group 4 Recall (CV)"
            value={formatPercentage(
              (meta.aggregate_benchmarks?.median_z?.SVC_RBF_Balanced?.cv5_oof_full_cohort?.per_class?.['Group 4']?.recall ?? 0) * 100,
              1,
            )}
            sublabel="Group 4 cannot be separated reliably"
          />
        </section>
      )}

      {/* Four-Input Form */}
      <section aria-label="Four-Scalar Predictor Form" className="rounded-lg border border-slate-200 bg-white p-5 shadow-sm">
        <div className="mb-4 flex items-center gap-2">
          <SlidersHorizontal className="h-4 w-4 text-slate-600" aria-hidden="true" />
          <h2 className="text-base font-semibold text-slate-900">Four-Modality Input Form</h2>
        </div>

        <p className="mb-4 text-xs leading-relaxed text-slate-600">
          Each input accepts a <span className="font-semibold text-slate-800">cohort-standardized patient median z-score</span> across that modality&apos;s variance-selected feature panel (derived from the N=612 TCGA-BRCA primary cohort). Negative values are valid within each modality&apos;s observed lower cohort bound and rejected below it. Clicking <span className="font-semibold text-slate-800">Predict Molecular Group</span> validates all four fields against backend bounds and confirms whether a defensible assignment exists.
        </p>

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
              {submitState.loading ? 'Evaluating Inputs...' : 'Predict Molecular Group'}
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

      {/* Prediction / Scientific Non-Assignment Output */}
      {submitState.result && (
        <section
          aria-label="Prediction Outcome"
          role="status"
          className="space-y-4 rounded-lg border border-slate-300 bg-white p-5 shadow-sm"
        >
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-200 pb-3">
            <h2 className="text-base font-semibold text-slate-900">
              {submitState.result.prediction_available && submitState.result.assigned_group
                ? `Assigned Molecular Subgroup: ${submitState.result.assigned_group}`
                : 'No Molecular Group Assigned (Disabled After Scientific Validation)'}
            </h2>
            <span className="rounded border border-slate-300 bg-slate-100 px-2.5 py-1 text-xs font-medium text-slate-700">
              {submitState.result.prediction_status}
            </span>
          </div>

          <p className="text-sm leading-relaxed text-slate-800">{submitState.result.message}</p>
          <p className="text-xs leading-relaxed text-slate-600">{submitState.result.explanation}</p>

          <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
            <div className="rounded border border-slate-200 bg-slate-50 p-3.5 text-xs space-y-1.5">
              <p className="font-semibold text-slate-900">Validated Submitted Values</p>
              <p className="tabular-nums text-slate-700">
                RNA Value: <span className="font-medium">{submitState.result.submitted_values?.rna}</span> |{' '}
                miRNA Value: <span className="font-medium">{submitState.result.submitted_values?.mirna}</span>
              </p>
              <p className="tabular-nums text-slate-700">
                Methylation Value: <span className="font-medium">{submitState.result.submitted_values?.methylation}</span> |{' '}
                CNV Value: <span className="font-medium">{submitState.result.submitted_values?.cnv}</span>
              </p>
            </div>

            <div className="rounded border border-slate-200 bg-slate-50 p-3.5 text-xs space-y-1.5">
              <p className="font-semibold text-slate-900">Evaluation Method &amp; Safeguard</p>
              <p className="text-slate-700">
                <span className="font-medium">Model / Gate:</span> {submitState.result.model_name}
              </p>
              <p className="text-slate-700">
                <span className="font-medium">Method:</span> {submitState.result.prediction_method}
              </p>
            </div>
          </div>
        </section>
      )}

      {/* Phase 2 Empirical Evaluation Benchmarks */}
      {benchmarkRows.length > 0 && (
        <section aria-label="Four-Scalar Surrogate Validation Benchmarks" className="space-y-3">
          <div>
            <h2 className="text-base font-semibold text-slate-900">
              Empirical Evaluation Against Original Molecular Subgroups (N=612, 5-Fold Stratified CV &amp; 20% Test Split)
            </h2>
            <p className="text-xs text-slate-600">
              All scalers and PCA projections were fitted strictly within training folds. Even the strongest human-computable four-scalar classifier misclassifies over half of Group 4 samples into Group 2.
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
        limitations={submitState.result?.limitations || meta?.limitations}
        sourceNote="/api/patient-predictor/metadata"
      />
    </div>
  )
}
