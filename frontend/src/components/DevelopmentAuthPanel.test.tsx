// @vitest-environment jsdom
import { act, useState } from 'react'
import { createRoot, type Root } from 'react-dom/client'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { DevelopmentAuthPanel, type DevelopmentIdentity } from './DevelopmentAuthPanel'

Object.assign(globalThis, { IS_REACT_ACT_ENVIRONMENT: true })

describe('restricted Demo access panel', () => {
  let container: HTMLDivElement
  let root: Root
  let identityChanges: Array<DevelopmentIdentity | null>

  const PanelHarness = () => {
    const [identity, setIdentity] = useState<DevelopmentIdentity | null>(null)
    return <DevelopmentAuthPanel identity={identity} disabled={false} onIdentityChange={(next) => {
      identityChanges.push(next)
      setIdentity(next)
    }} />
  }
  const render = () => root.render(<PanelHarness />)
  const setInput = (label: string, value: string) => {
    const input = container.querySelector<HTMLInputElement>(`[aria-label="${label}"]`)
    if (!input) throw new Error(`${label} input missing`)
    const setter = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value')?.set
    setter?.call(input, value)
    input.dispatchEvent(new Event('input', { bubbles: true }))
    input.dispatchEvent(new Event('change', { bubbles: true }))
  }
  const click = async (label: string) => act(async () => {
    Array.from(container.querySelectorAll('button')).find((item) => item.textContent?.trim() === label)?.click()
    await Promise.resolve()
    await Promise.resolve()
  })

  beforeEach(() => {
    container = document.createElement('div')
    document.body.append(container)
    root = createRoot(container)
    identityChanges = []
  })
  afterEach(() => {
    act(() => root.unmount())
    container.remove()
    vi.unstubAllGlobals()
    localStorage.clear()
    sessionStorage.clear()
    document.cookie = ''
    vi.restoreAllMocks()
  })

  it('requires explicit code submission and keeps the token in React memory only', async () => {
    const token = 'private-bearer-token'
    const log = vi.spyOn(console, 'log')
    const fetchMock = vi.fn(async () => new Response(JSON.stringify({ access_token: token, token_type: 'bearer', expires_in: 900 }), { status: 200 }))
    vi.stubGlobal('fetch', fetchMock)
    await act(async () => { render() })
    expect(fetchMock).not.toHaveBeenCalled()
    expect(container.textContent).toContain('Offline Demo mode is scripted')
    expect(container.querySelector<HTMLButtonElement>('button')?.disabled).toBe(true)
    setInput('Demo access code', 'private-access-code')
    await click('Sign in to demo')
    expect(fetchMock).toHaveBeenCalledTimes(1)
    expect(identityChanges.at(-1)?.token).toBe(token)
    expect(container.textContent).not.toContain(token)
    expect(container.querySelector('[aria-label="Demo access code"]')).toBeNull()
    expect(localStorage.length).toBe(0)
    expect(sessionStorage.length).toBe(0)
    expect(document.cookie).toBe('')
    expect(log).not.toHaveBeenCalled()
  })

  it('saves a synthetic location with the current bearer and signs out explicitly', async () => {
    const requests: Array<[RequestInfo | URL, RequestInit | undefined]> = []
    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      requests.push([input, init])
      if (String(input).endsWith('/api/auth/demo-login')) {
        return new Response(JSON.stringify({ access_token: 'profile-token', token_type: 'bearer', expires_in: 900 }), { status: 200 })
      }
      return new Response(null, { status: 204 })
    })
    vi.stubGlobal('fetch', fetchMock)
    await act(async () => { render() })
    setInput('Demo access code', 'code')
    await click('Sign in to demo')
    setInput('Delivery latitude', '18.5204')
    setInput('Delivery longitude', '73.8567')
    await click('Save delivery location')
    expect(requests).toHaveLength(2)
    expect(String(requests[1][0])).toContain('/api/profile/delivery-location')
    expect(new Headers(requests[1][1]?.headers).get('Authorization')).toBe('Bearer profile-token')
    expect(requests[1][1]?.body).toBe(JSON.stringify({ delivery_latitude: 18.5204, delivery_longitude: 73.8567 }))
    await click('Sign out')
    expect(identityChanges.at(-1)).toBeNull()
  })

  it('shows a safe generic auth error and does not keep the entered code in the input', async () => {
    vi.stubGlobal('fetch', vi.fn(async () => new Response(JSON.stringify({ detail: 'sensitive internal error' }), { status: 401 })))
    await act(async () => { render() })
    setInput('Demo access code', 'rejected-code')
    await click('Sign in to demo')
    expect(container.textContent).toContain('Demo access could not be verified')
    expect(container.textContent).not.toContain('sensitive internal error')
    expect(container.querySelector<HTMLInputElement>('[aria-label="Demo access code"]')?.value).toBe('')
    expect(container.textContent).not.toContain('rejected-code')
  })
})
