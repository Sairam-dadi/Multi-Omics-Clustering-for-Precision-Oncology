import { createContext, useCallback, useContext, useEffect, useMemo, useState } from 'react'
import { fetchHealth, fetchMetadata } from '../api/endpoints.js'

const PartitionContext = createContext(null)

export const SUPPORTED_PARTITIONS = ['cnv_weighted', 'equal_variance']

export function PartitionProvider({ children }) {
  const [partition, setPartitionState] = useState('cnv_weighted')
  const [backendLabels, setBackendLabels] = useState({
    cnv_weighted: null,
    equal_variance: null,
  })
  const [metadata, setMetadata] = useState(null)
  const [health, setHealth] = useState(null)
  const [bootError, setBootError] = useState(null)
  const [bootLoading, setBootLoading] = useState(true)
  const [bootSlow, setBootSlow] = useState(false)
  const [bootAttempt, setBootAttempt] = useState(0)
  const [retryEpoch, setRetryEpoch] = useState(0)

  const retryBoot = useCallback(() => {
    setBootAttempt((prev) => prev + 1)
    setRetryEpoch((prev) => prev + 1)
  }, [])

  useEffect(() => {
    const controller = new AbortController()
    let active = true
    const slowTimer = setTimeout(() => {
      if (active) setBootSlow(true)
    }, 4000)

    async function loadBootState() {
      setBootLoading(true)
      setBootError(null)
      setBootSlow(false)
      try {
        const [healthRes, metaRes] = await Promise.all([
          fetchHealth({ signal: controller.signal }),
          fetchMetadata({ signal: controller.signal }),
        ])
        if (!active) return
        if (healthRes.ok) {
          setHealth(healthRes.data)
        }
        if (metaRes.ok) {
          setMetadata(metaRes.data)
          setBackendLabels((prev) => ({
            cnv_weighted: metaRes.data.primary_partition_label || prev.cnv_weighted,
            equal_variance: metaRes.data.sensitivity_partition_label || prev.equal_variance,
          }))
        }
      } catch (err) {
        if (!active || err?.name === 'AbortError') return
        setBootError(err?.detail || err?.message || 'Unable to verify backend metadata.')
      } finally {
        clearTimeout(slowTimer)
        if (active) {
          setBootSlow(false)
          setBootLoading(false)
        }
      }
    }

    loadBootState()
    return () => {
      active = false
      clearTimeout(slowTimer)
      controller.abort()
    }
  }, [bootAttempt])

  const setPartition = useCallback((nextPartition) => {
    if (SUPPORTED_PARTITIONS.includes(nextPartition)) {
      setPartitionState(nextPartition)
    }
  }, [])

  const registerPartitionLabel = useCallback((partitionKey, labelFromResponse) => {
    if (!SUPPORTED_PARTITIONS.includes(partitionKey) || !labelFromResponse) return
    setBackendLabels((prev) => {
      if (prev[partitionKey] === labelFromResponse) return prev
      return { ...prev, [partitionKey]: labelFromResponse }
    })
  }, [])

  const resolvePartitionLabel = useCallback(
    (partitionKey = partition, responsePayload = null) => {
      if (
        responsePayload &&
        responsePayload.partition === partitionKey &&
        typeof responsePayload.partition_label === 'string' &&
        responsePayload.partition_label.length > 0
      ) {
        return responsePayload.partition_label
      }
      return backendLabels[partitionKey] || partitionKey
    },
    [backendLabels, partition],
  )

  const value = useMemo(
    () => ({
      partition,
      setPartition,
      backendLabels,
      activePartitionLabel: resolvePartitionLabel(partition),
      resolvePartitionLabel,
      registerPartitionLabel,
      metadata,
      health,
      bootLoading,
      bootSlow,
      bootError,
      retryBoot,
      retryEpoch,
    }),
    [
      partition,
      setPartition,
      backendLabels,
      resolvePartitionLabel,
      registerPartitionLabel,
      metadata,
      health,
      bootLoading,
      bootSlow,
      bootError,
      retryBoot,
      retryEpoch,
    ],
  )

  return <PartitionContext.Provider value={value}>{children}</PartitionContext.Provider>
}

export function usePartition() {
  const ctx = useContext(PartitionContext)
  if (!ctx) {
    throw new Error('usePartition must be used inside a PartitionProvider')
  }
  return ctx
}
