import { Link, useLocation } from 'react-router-dom'
import { Compass, Home } from 'lucide-react'
import PageHeader from '../components/layout/PageHeader.jsx'

export default function NotFoundPage() {
  const location = useLocation()

  return (
    <div className="space-y-6">
      <PageHeader
        title="Page Not Found"
        description="The requested route does not exist in the TCGA-BRCA exploratory research workbench."
      />

      <section
        aria-label="Page Not Found Notice"
        className="rounded-lg border border-slate-200 bg-white p-6 shadow-sm"
      >
        <div className="flex items-start gap-3">
          <Compass className="mt-0.5 h-6 w-6 shrink-0 text-slate-600" aria-hidden="true" />
          <div className="space-y-4">
            <div className="space-y-1.5">
              <h2 className="text-base font-semibold text-slate-900">
                404 — Route Not Found
              </h2>
              <p className="text-sm leading-relaxed text-slate-600">
                No analysis view is registered for <code className="rounded bg-slate-100 px-1.5 py-0.5 text-xs text-slate-800">{location.pathname}</code>. Use the sidebar navigation or return to the main Dashboard to continue exploring precomputed TCGA-BRCA multi-omics results.
              </p>
            </div>

            <Link
              to="/"
              className="inline-flex items-center gap-2 rounded-md bg-slate-900 px-4 py-2 text-xs font-medium text-white shadow-sm transition hover:bg-slate-800"
            >
              <Home className="h-4 w-4" aria-hidden="true" />
              <span>Return to Dashboard</span>
            </Link>
          </div>
        </div>
      </section>
    </div>
  )
}
