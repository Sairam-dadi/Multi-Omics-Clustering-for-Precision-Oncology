import { useState } from 'react'
import { NavLink } from 'react-router-dom'
import {
  Activity,
  BarChart3,
  CheckCircle2,
  Database,
  FileDown,
  FlaskConical,
  GitBranch,
  Info,
  LayoutDashboard,
  Menu,
  RotateCcw,
  SlidersHorizontal,
  X,
} from 'lucide-react'
import { usePartition } from '../../context/PartitionContext.jsx'

const NAV_ITEMS = [
  { to: '/', label: 'Dashboard', icon: LayoutDashboard },
  { to: '/multi-omics', label: 'Multi-Omics Overview', icon: Database },
  { to: '/clustering', label: 'Clustering Analysis', icon: GitBranch },
  { to: '/survival', label: 'Survival Analysis', icon: Activity },
  { to: '/clinical', label: 'Clinical Associations', icon: BarChart3 },
  { to: '/markers', label: 'Candidate Markers', icon: FlaskConical },
  { to: '/validation', label: 'Validation', icon: CheckCircle2 },
  { to: '/reports', label: 'Reports & Downloads', icon: FileDown },
  { to: '/about', label: 'About & Methodology', icon: Info },
  { to: '/patient-predictor', label: 'Patient Predictor', icon: SlidersHorizontal },
]

export const PERSISTENT_FOOTER_TEXT =
  'Exploratory research on TCGA-BRCA. Not a diagnostic or clinical decision-support tool.'

function SidebarNav({ onNavigate = null }) {
  return (
    <nav aria-label="Primary Navigation" className="flex-1 space-y-1 px-3 py-4">
      {NAV_ITEMS.map(({ to, label, icon: Icon }) => (
        <NavLink
          key={to}
          to={to}
          end={to === '/'}
          onClick={onNavigate || undefined}
          className={({ isActive }) =>
            `flex items-center gap-2.5 rounded-md px-3 py-2 text-sm font-medium transition ${
              isActive
                ? 'bg-slate-900 text-white'
                : 'text-slate-700 hover:bg-slate-100 hover:text-slate-900'
            }`
          }
        >
          <Icon className="h-4 w-4 shrink-0" aria-hidden="true" />
          <span>{label}</span>
        </NavLink>
      ))}
    </nav>
  )
}

export default function AppShell({ children }) {
  const [mobileOpen, setMobileOpen] = useState(false)
  const { partition, setPartition, backendLabels, health, bootLoading, bootSlow, bootError, retryBoot } =
    usePartition()

  const backendStatusText = bootError
    ? 'API unreachable'
    : bootLoading && bootSlow
      ? 'Waking API (~30–60s)...'
      : health?.status === 'healthy'
        ? 'API healthy'
        : health?.status || 'Checking API...'

  return (
    <div className="flex min-h-screen bg-slate-50 text-slate-900">
      {/* Desktop Sidebar */}
      <aside className="hidden w-64 shrink-0 flex-col border-r border-slate-200 bg-white lg:flex">
        <div className="border-b border-slate-200 px-4 py-4">
          <p className="text-[11px] font-semibold uppercase tracking-wider text-slate-500">
            TCGA-BRCA Workbench
          </p>
          <p className="mt-1 text-sm font-semibold leading-snug text-slate-900">
            Multi-Omics Clustering for Precision Oncology
          </p>
        </div>
        <SidebarNav />
        <div className="border-t border-slate-200 px-4 py-3 text-xs text-slate-500">
          Backend status: <span className="font-medium text-slate-700">{backendStatusText}</span>
        </div>
      </aside>

      {/* Mobile Drawer */}
      {mobileOpen && (
        <div className="fixed inset-0 z-40 flex lg:hidden" role="dialog" aria-modal="true">
          <div
            className="fixed inset-0 bg-slate-900/40"
            onClick={() => setMobileOpen(false)}
          />
          <aside className="relative z-50 flex w-72 max-w-[85vw] flex-col bg-white shadow-xl">
            <div className="flex items-center justify-between border-b border-slate-200 px-4 py-3.5">
              <span className="text-sm font-semibold text-slate-900">Navigation</span>
              <button
                type="button"
                aria-label="Close navigation menu"
                onClick={() => setMobileOpen(false)}
                className="rounded-md p-1.5 text-slate-600 hover:bg-slate-100"
              >
                <X className="h-5 w-5" />
              </button>
            </div>
            <SidebarNav onNavigate={() => setMobileOpen(false)} />
          </aside>
        </div>
      )}

      {/* Main Column */}
      <div className="flex min-w-0 flex-1 flex-col">
        {/* Top Utility & Partition Selector Bar */}
        <header className="sticky top-0 z-20 border-b border-slate-200 bg-white/95 backdrop-blur">
          <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-3 px-4 py-3 sm:px-6">
            <div className="flex items-center gap-2.5">
              <button
                type="button"
                aria-label="Open navigation menu"
                onClick={() => setMobileOpen(true)}
                className="rounded-md border border-slate-300 p-1.5 text-slate-700 hover:bg-slate-100 lg:hidden"
              >
                <Menu className="h-5 w-5" />
              </button>
              <span className="text-xs font-medium text-slate-500 sm:hidden">
                TCGA-BRCA Multi-Omics
              </span>
              <span className="hidden text-xs font-medium text-slate-600 sm:inline">
                Active Partition:
              </span>
            </div>

            <div className="flex flex-wrap items-center gap-2" role="group" aria-label="Partition Selector">
              <button
                type="button"
                aria-pressed={partition === 'cnv_weighted'}
                onClick={() => setPartition('cnv_weighted')}
                className={`rounded-md border px-3 py-1.5 text-xs font-medium transition ${
                  partition === 'cnv_weighted'
                    ? 'border-slate-900 bg-slate-900 text-white'
                    : 'border-slate-300 bg-white text-slate-700 hover:bg-slate-100'
                }`}
              >
                {backendLabels.cnv_weighted || 'cnv_weighted'}
              </button>
              <button
                type="button"
                aria-pressed={partition === 'equal_variance'}
                onClick={() => setPartition('equal_variance')}
                className={`rounded-md border px-3 py-1.5 text-xs font-medium transition ${
                  partition === 'equal_variance'
                    ? 'border-slate-900 bg-slate-900 text-white'
                    : 'border-slate-300 bg-white text-slate-700 hover:bg-slate-100'
                }`}
              >
                {backendLabels.equal_variance || 'equal_variance'}
              </button>
            </div>
          </div>
        </header>

        {/* Page Body */}
        <main className="mx-auto w-full max-w-7xl flex-1 px-4 py-6 sm:px-6">
          {bootLoading && bootSlow && (
            <div
              role="status"
              className="mb-4 rounded-lg border border-slate-300 bg-white px-4 py-3 text-xs text-slate-700 shadow-sm"
            >
              Backend API is starting up. If the hosted backend has just resumed after inactivity, initial loading can take 30–60 seconds.
            </div>
          )}

          {!bootLoading && bootError && (
            <div
              role="status"
              className="mb-4 flex flex-wrap items-center justify-between gap-3 rounded-lg border border-amber-300 bg-amber-50 px-4 py-3 text-xs text-amber-950 shadow-sm"
            >
              <span>
                Unable to reach the backend API yet ({bootError}). If hosted on a sleeping free tier (~30–60s wake time), wait briefly and retry.
              </span>
              <button
                type="button"
                onClick={retryBoot}
                className="inline-flex items-center gap-1.5 rounded-md border border-amber-400 bg-white px-3 py-1.5 font-medium text-amber-950 transition hover:bg-amber-100"
              >
                <RotateCcw className="h-3.5 w-3.5" aria-hidden="true" />
                <span>Retry Connection</span>
              </button>
            </div>
          )}

          {children}
        </main>

        {/* Mandatory Persistent Footer */}
        <footer className="border-t border-slate-200 bg-white px-4 py-3 text-center text-xs text-slate-600 sm:px-6">
          {PERSISTENT_FOOTER_TEXT}
        </footer>
      </div>
    </div>
  )
}
