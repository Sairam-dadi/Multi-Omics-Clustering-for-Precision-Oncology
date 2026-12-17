import { BrowserRouter, Route, Routes, useLocation } from 'react-router-dom'
import { PartitionProvider, usePartition } from './context/PartitionContext.jsx'
import AppShell from './components/layout/AppShell.jsx'
import ErrorBoundary from './components/common/ErrorBoundary.jsx'
import DashboardPage from './pages/DashboardPage.jsx'
import MultiOmicsOverviewPage from './pages/MultiOmicsOverviewPage.jsx'
import ClusteringAnalysisPage from './pages/ClusteringAnalysisPage.jsx'
import SurvivalAnalysisPage from './pages/SurvivalAnalysisPage.jsx'
import ClinicalAssociationsPage from './pages/ClinicalAssociationsPage.jsx'
import CandidateMarkersPage from './pages/CandidateMarkersPage.jsx'
import ValidationPage from './pages/ValidationPage.jsx'
import ReportsDownloadsPage from './pages/ReportsDownloadsPage.jsx'
import AboutMethodologyPage from './pages/AboutMethodologyPage.jsx'
import PatientPredictorPage from './pages/PatientPredictorPage.jsx'
import NotFoundPage from './pages/NotFoundPage.jsx'

function RoutedPages() {
  const location = useLocation()
  const { retryEpoch } = usePartition()

  return (
    <ErrorBoundary resetKey={`${location.pathname}:${retryEpoch}`}>
      <Routes key={retryEpoch}>
        <Route path="/" element={<DashboardPage />} />
        <Route path="/multi-omics" element={<MultiOmicsOverviewPage />} />
        <Route path="/clustering" element={<ClusteringAnalysisPage />} />
        <Route path="/survival" element={<SurvivalAnalysisPage />} />
        <Route path="/clinical" element={<ClinicalAssociationsPage />} />
        <Route path="/markers" element={<CandidateMarkersPage />} />
        <Route path="/validation" element={<ValidationPage />} />
        <Route path="/reports" element={<ReportsDownloadsPage />} />
        <Route path="/about" element={<AboutMethodologyPage />} />
        <Route path="/patient-predictor" element={<PatientPredictorPage />} />
        <Route path="*" element={<NotFoundPage />} />
      </Routes>
    </ErrorBoundary>
  )
}

export default function App() {
  return (
    <ErrorBoundary hasRouter={false}>
      <BrowserRouter>
        <PartitionProvider>
          <AppShell>
            <RoutedPages />
          </AppShell>
        </PartitionProvider>
      </BrowserRouter>
    </ErrorBoundary>
  )
}
