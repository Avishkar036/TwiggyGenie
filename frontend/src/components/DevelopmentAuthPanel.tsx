import { useEffect, useState } from 'react'
import { ChatApiError } from '../services/chatApi'
import { createDevelopmentToken } from '../services/developmentAuth'

const API_BASE_URL = import.meta.env.VITE_API_BASE_URL ?? 'http://localhost:8000'

export interface DevelopmentIdentity {
  token: string
  expiresAt: number
}

interface DevelopmentAuthPanelProps {
  identity: DevelopmentIdentity | null
  disabled: boolean
  onIdentityChange: (identity: DevelopmentIdentity | null) => void
}

export function DevelopmentAuthPanel({ identity, disabled, onIdentityChange }: DevelopmentAuthPanelProps) {
  const [isLoading, setIsLoading] = useState(false)
  const [message, setMessage] = useState('')
  const [latitude, setLatitude] = useState('')
  const [longitude, setLongitude] = useState('')

  useEffect(() => {
    if (!identity) return
    const timeout = window.setTimeout(() => {
      if (!disabled) {
        onIdentityChange(null)
        setMessage('Development access expired. Create a new identity explicitly.')
      }
    }, Math.max(0, identity.expiresAt - Date.now()))
    return () => window.clearTimeout(timeout)
  }, [identity, disabled, onIdentityChange])

  const createIdentity = async () => {
    if (isLoading || disabled) return
    setIsLoading(true)
    setMessage('')
    try {
      const hasLatitude = latitude.trim() !== ''
      const hasLongitude = longitude.trim() !== ''
      if (hasLatitude !== hasLongitude) {
        setMessage('Enter both delivery coordinates, or leave both blank.')
        return
      }
      const location = hasLatitude ? { latitude: Number(latitude), longitude: Number(longitude) } : undefined
      // Explicitly switching identity invalidates this in-memory live session now.
      onIdentityChange(null)
      const result = await createDevelopmentToken(API_BASE_URL, fetch, location)
      onIdentityChange({ token: result.access_token, expiresAt: Date.now() + result.expires_in * 1000 })
      setMessage(`Temporary development identity ready in memory (${Math.ceil(result.expires_in / 60)} min).`)
    } catch (error) {
      setMessage(error instanceof ChatApiError ? error.message : 'Could not create a development identity.')
    } finally {
      setIsLoading(false)
    }
  }

  const clearIdentity = () => {
    onIdentityChange(null)
    setMessage('Development token cleared from memory.')
  }

  return (
    <details className="dev-auth">
      <summary>Dev access</summary>
      <section className="dev-auth__panel" aria-label="Development authentication">
        <p className="dev-auth__copy">Creates a backend evaluation user and expiring token. This is not a production login; the user record remains in the backend database.</p>
        <p className="dev-auth__copy">Optional: set a delivery point on this temporary profile for order previews. Coordinates are validated by the backend and are not sent to the model.</p>
        <label>Delivery latitude
          <input aria-label="Delivery latitude" inputMode="decimal" type="number" min="-90" max="90" step="any" value={latitude} onChange={(event) => setLatitude(event.target.value)} disabled={disabled || isLoading} />
        </label>
        <label>Delivery longitude
          <input aria-label="Delivery longitude" inputMode="decimal" type="number" min="-180" max="180" step="any" value={longitude} onChange={(event) => setLongitude(event.target.value)} disabled={disabled || isLoading} />
        </label>
        <div className="dev-auth__actions">
          <button type="button" onClick={createIdentity} disabled={isLoading || disabled}>
            {isLoading ? 'Creating…' : identity ? 'Create another dev identity' : 'Create temporary dev identity'}
          </button>
          {identity && <button className="dev-auth__clear" type="button" onClick={clearIdentity} disabled={disabled}>Clear token</button>}
        </div>
        <p className="dev-auth__status" role="status" aria-live="polite">{message}</p>
      </section>
    </details>
  )
}
