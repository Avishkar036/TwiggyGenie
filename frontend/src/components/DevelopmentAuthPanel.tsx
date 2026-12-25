import { useState } from 'react'
import { ChatApiError } from '../services/chatApi'
import { createDevelopmentToken } from '../services/developmentAuth'

const API_BASE_URL = import.meta.env.VITE_API_BASE_URL ?? 'http://localhost:8000'

export function DevelopmentAuthPanel() {
  const [token, setToken] = useState<string | null>(null)
  const [isLoading, setIsLoading] = useState(false)
  const [message, setMessage] = useState('')

  const createIdentity = async () => {
    if (isLoading) return
    setIsLoading(true)
    setMessage('')
    try {
      const result = await createDevelopmentToken(API_BASE_URL)
      setToken(result.access_token)
      setMessage(`Temporary development identity ready in memory (${Math.ceil(result.expires_in / 60)} min).`)
    } catch (error) {
      setMessage(error instanceof ChatApiError ? error.message : 'Could not create a development identity.')
    } finally {
      setIsLoading(false)
    }
  }

  return (
    <details className="dev-auth">
      <summary>Dev access</summary>
      <section className="dev-auth__panel" aria-label="Development authentication">
        <p className="dev-auth__copy">Creates a backend evaluation user and expiring token. This is not a production login; the user record remains in the backend database.</p>
        <div className="dev-auth__actions">
          <button type="button" onClick={createIdentity} disabled={isLoading}>
            {isLoading ? 'Creating…' : token ? 'Create another dev identity' : 'Create temporary dev identity'}
          </button>
          {token && <button className="dev-auth__clear" type="button" onClick={() => { setToken(null); setMessage('Development token cleared from memory.') }}>Clear token</button>}
        </div>
        <p className="dev-auth__status" role="status" aria-live="polite">{message}</p>
      </section>
    </details>
  )
}
