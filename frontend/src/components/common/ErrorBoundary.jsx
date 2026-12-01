import { Component } from 'react'
import { Link } from 'react-router-dom'
import { AlertTriangle, Home, RotateCcw } from 'lucide-react'

/**
 * Lightweight React ErrorBoundary providing a safe, stack-trace-free fallback UI.
 */
export default class ErrorBoundary extends Component {
  constructor(props) {
    super(props)
    this.state = { hasError: false }
  }

  static getDerivedStateFromError() {
    return { hasError: true }
  }

  componentDidUpdate(prevProps) {
    if (this.state.hasError && prevProps.resetKey !== this.props.resetKey) {
      this.setState({ hasError: false })
    }
  }

  componentDidCatch() {
    // Intentionally suppress stack traces in user-facing UI.
  }

  handleRetry = () => {
    this.setState({ hasError: false })
  }

  render() {
    if (!this.state.hasError) {
      return this.props.children
    }

    const { hasRouter = true } = this.props

    return (
      <section
        role="alert"
        className="mx-auto my-8 max-w-2xl rounded-lg border border-amber-300 bg-amber-50 p-6 shadow-sm"
      >
        <div className="flex items-start gap-3">
          <AlertTriangle className="mt-0.5 h-6 w-6 shrink-0 text-amber-700" aria-hidden="true" />
          <div className="space-y-3">
            <div>
              <h2 className="text-base font-semibold text-slate-900">
                Unable to Display This Section
              </h2>
              <p className="mt-1 text-sm leading-relaxed text-slate-700">
                An unexpected rendering problem prevented this page from loading properly. No underlying data was altered. You can try rendering the view again or return to the Dashboard.
              </p>
            </div>

            <div className="flex flex-wrap items-center gap-3 pt-1">
              <button
                type="button"
                onClick={this.handleRetry}
                className="inline-flex items-center gap-1.5 rounded-md border border-slate-300 bg-white px-3.5 py-2 text-xs font-medium text-slate-800 shadow-sm transition hover:bg-slate-100"
              >
                <RotateCcw className="h-3.5 w-3.5" aria-hidden="true" />
                <span>Try Again</span>
              </button>

              {hasRouter ? (
                <Link
                  to="/"
                  onClick={this.handleRetry}
                  className="inline-flex items-center gap-1.5 rounded-md bg-slate-900 px-3.5 py-2 text-xs font-medium text-white shadow-sm transition hover:bg-slate-800"
                >
                  <Home className="h-3.5 w-3.5" aria-hidden="true" />
                  <span>Return to Dashboard</span>
                </Link>
              ) : (
                <a
                  href="/"
                  className="inline-flex items-center gap-1.5 rounded-md bg-slate-900 px-3.5 py-2 text-xs font-medium text-white shadow-sm transition hover:bg-slate-800"
                >
                  <Home className="h-3.5 w-3.5" aria-hidden="true" />
                  <span>Return to Dashboard</span>
                </a>
              )}
            </div>
          </div>
        </div>
      </section>
    )
  }
}
