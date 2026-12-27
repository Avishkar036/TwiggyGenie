import { useEffect, useState } from 'react'
import { ChatApiError } from '../services/chatApi'
import { saveDemoDeliveryLocation, signInToDemo } from '../services/demoAuth'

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
  const [accessCode, setAccessCode] = useState('')
  const [latitude, setLatitude] = useState('')
  const [longitude, setLongitude] = useState('')

  useEffect(() => {
    if (!identity) return
    const timeout = window.setTimeout(() => {
      if (!disabled) {
        onIdentityChange(null)
        setMessage('Demo session expired. Sign in again with the access code.')
      }
    }, Math.max(0, identity.expiresAt - Date.now()))
    return () => window.clearTimeout(timeout)
  }, [identity, disabled, onIdentityChange])

  const signIn = async () => {
    if (isLoading || disabled) return
    setIsLoading(true)
    setMessage('')
    const submittedCode = accessCode
    setAccessCode('')
    try {
      onIdentityChange(null)
      const result = await signInToDemo(API_BASE_URL, submittedCode)
      onIdentityChange({ token: result.access_token, expiresAt: Date.now() + result.expires_in * 1000 })
      setMessage(`Authenticated demo session ready in memory (${Math.ceil(result.expires_in / 60)} min).`)
    } catch (error) {
      setMessage(error instanceof ChatApiError
        ? error.code === 'http' ? 'Demo access could not be verified or is temporarily unavailable.' : error.message
        : 'Could not sign in to demo access.')
    } finally {
      setIsLoading(false)
    }
  }

  const saveLocation = async () => {
    if (isLoading || disabled || !identity) return
    const lat = Number(latitude)
    const lng = Number(longitude)
    if (!latitude.trim() || !longitude.trim() || !Number.isFinite(lat) || !Number.isFinite(lng) ||
        lat < -90 || lat > 90 || lng < -180 || lng > 180) {
      setMessage('Enter a valid latitude and longitude within their allowed ranges.')
      return
    }
    setIsLoading(true)
    setMessage('')
    try {
      await saveDemoDeliveryLocation(API_BASE_URL, identity.token, lat, lng)
      setMessage('Synthetic delivery location saved to this authenticated demo profile.')
    } catch (error) {
      if (error instanceof ChatApiError && error.code === 'unauthorized') {
        onIdentityChange(null)
        setMessage('Demo session expired. Sign in again with the access code.')
      } else {
        setMessage(error instanceof ChatApiError ? error.message : 'Could not save the delivery location.')
      }
    } finally {
      setIsLoading(false)
    }
  }

  const signOut = () => {
    setAccessCode('')
    setLatitude('')
    setLongitude('')
    onIdentityChange(null)
    setMessage('Demo session cleared from memory.')
  }

  return (
    <details className="dev-auth">
      <summary>Demo access</summary>
      <section className="dev-auth__panel" aria-label="Restricted demo authentication">
        <p className="dev-auth__copy">Offline Demo mode is scripted and needs no sign-in. Live mode requires restricted synthetic demo access; this is not general customer registration.</p>
        {!identity ? (
          <label>Demo access code
            <input aria-label="Demo access code" type="password" autoComplete="off" maxLength={512} value={accessCode} onChange={(event) => setAccessCode(event.target.value)} disabled={disabled || isLoading} />
          </label>
        ) : (
          <div className="dev-auth__location">
            <p className="dev-auth__copy">Optional synthetic delivery location for order previews. Coordinates are saved only on this user's profile and are not sent to the model.</p>
            <label>Delivery latitude
              <input aria-label="Delivery latitude" inputMode="decimal" type="number" min="-90" max="90" step="any" value={latitude} onChange={(event) => setLatitude(event.target.value)} disabled={disabled || isLoading} />
            </label>
            <label>Delivery longitude
              <input aria-label="Delivery longitude" inputMode="decimal" type="number" min="-180" max="180" step="any" value={longitude} onChange={(event) => setLongitude(event.target.value)} disabled={disabled || isLoading} />
            </label>
          </div>
        )}
        <div className="dev-auth__actions">
          {!identity ? (
            <button type="button" onClick={signIn} disabled={isLoading || disabled || !accessCode.trim()}>
              {isLoading ? 'Signing in...' : 'Sign in to demo'}
            </button>
          ) : (
            <>
              <button type="button" onClick={saveLocation} disabled={isLoading || disabled}>
                {isLoading ? 'Saving...' : 'Save delivery location'}
              </button>
              <button className="dev-auth__clear" type="button" onClick={signOut} disabled={disabled || isLoading}>Sign out</button>
            </>
          )}
        </div>
        <p className="dev-auth__status" role="status" aria-live="polite">{message}</p>
      </section>
    </details>
  )
}
