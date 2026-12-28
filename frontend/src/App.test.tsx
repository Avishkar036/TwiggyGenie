// @vitest-environment jsdom
import { act } from 'react'
import { createRoot, type Root } from 'react-dom/client'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import App from './App'

Object.assign(globalThis, { IS_REACT_ACT_ENVIRONMENT: true })

const SESSION = 'c16f60ac-77fa-4bf0-9fbc-e49dc0b77583'
const liveResponse = {
  session_id: SESSION,
  assistant_message: 'A verified assistant reply.',
  conversation_stage: 'DISCOVERY',
  pending_clarification_question: null,
  missing_required_information: [],
  tool_events: [],
}

const emptyLiveCart = {
  cart_id: null, restaurant_name: null, items: [], subtotal: '0.00', validation_warnings: [],
}

describe('chat mode integration', () => {
  let container: HTMLDivElement
  let root: Root
  let fetchMock: ReturnType<typeof vi.fn>

  beforeEach(() => {
    container = document.createElement('div')
    document.body.append(container)
    root = createRoot(container)
    Object.defineProperty(HTMLElement.prototype, 'scrollIntoView', { configurable: true, value: vi.fn() })
    fetchMock = vi.fn(async (input: RequestInfo | URL) => {
      if (String(input).endsWith('/api/auth/demo-login')) {
        return new Response(JSON.stringify({ access_token: 'temporary-dev-token', token_type: 'bearer', expires_in: 1800 }), { status: 200 })
      }
      if (String(input).endsWith('/api/cart/panel')) return new Response(JSON.stringify(emptyLiveCart), { status: 200 })
      return new Response(JSON.stringify(liveResponse), { status: 200 })
    })
    vi.stubGlobal('fetch', fetchMock)
  })

  afterEach(() => {
    act(() => root.unmount())
    container.remove()
    localStorage.clear()
    sessionStorage.clear()
    document.cookie = ''
    vi.unstubAllGlobals()
    vi.useRealTimers()
    vi.restoreAllMocks()
  })

  const mount = async () => act(async () => { root.render(<App />) })
  const button = (name: string) => Array.from(container.querySelectorAll('button')).find((item) => item.textContent?.trim() === name)
  const settle = async () => { await Promise.resolve(); await Promise.resolve(); await Promise.resolve() }
  const click = async (name: string) => act(async () => { button(name)?.click(); await settle() })
  const chooseMode = async (mode: 'Demo' | 'Live') => click(mode)

  const fillCode = () => {
    const input = container.querySelector<HTMLInputElement>('[aria-label="Demo access code"]')
    if (!input) throw new Error('Demo access code input is missing')
    const setter = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value')?.set
    setter?.call(input, 'synthetic-test-code')
    input.dispatchEvent(new Event('input', { bubbles: true }))
    input.dispatchEvent(new Event('change', { bubbles: true }))
  }

  const createIdentity = async () => {
    if (!container.querySelector('details')?.open) {
      await act(async () => { container.querySelector('summary')?.click() })
    }
    await act(async () => { fillCode() })
    const create = Array.from(container.querySelectorAll('button')).find((item) => item.textContent?.includes('Sign in to demo'))
    await act(async () => {
      create?.click()
      await settle()
    })
  }

  const fillMessage = (message: string) => {
    const textarea = container.querySelector('textarea')!
    textarea.value = message
    textarea.dispatchEvent(new Event('input', { bubbles: true }))
    return textarea
  }

  const submit = async (message: string) => {
    await act(async () => {
      fillMessage(message)
      container.querySelector('form')?.dispatchEvent(new Event('submit', { bubbles: true, cancelable: true }))
      await settle()
    })
  }

  const chatCalls = () => fetchMock.mock.calls.filter(([input]) => String(input).endsWith('/api/agent/chat')) as unknown as Array<[RequestInfo | URL, RequestInit]>

  it('keeps Demo as the default and leaves deterministic demo behavior disconnected from the API', async () => {
    vi.useFakeTimers()
    await mount()
    expect(button('Demo')?.getAttribute('aria-pressed')).toBe('true')
    expect(button('Live')?.getAttribute('aria-pressed')).toBe('false')
    expect(container.textContent).toContain('Demo mode uses scripted responses')
    await submit('Find pizza in Pune')
    await act(async () => { vi.advanceTimersByTime(700) })
    expect(container.textContent).toContain('Demo response:')
    expect(container.textContent).toContain('DEMO')
    expect(chatCalls()).toHaveLength(0)
    expect(fetchMock).not.toHaveBeenCalled()
  })

  it('shows distinct empty-chat guidance for Live without inventing restaurant or order results', async () => {
    await mount()
    await chooseMode('Live')
    expect(container.textContent).toContain('Live mode connects to the authenticated backend')
    expect(container.textContent).toContain('Restaurant data may be unavailable')
    expect(container.textContent).toContain('does not place orders')
    expect(container.textContent).not.toContain('replies are scripted demo behavior')
    expect(fetchMock).not.toHaveBeenCalled()
  })

  it('keeps Enter-to-send and Shift+Enter-for-newline keyboard behavior', async () => {
    await mount()
    const textarea = fillMessage('keyboard message')
    await act(async () => {
      textarea.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', shiftKey: true, bubbles: true }))
    })
    expect(container.querySelectorAll('.message--user')).toHaveLength(0)
    await act(async () => {
      textarea.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', bubbles: true }))
      await settle()
    })
    expect(container.querySelectorAll('.message--user')).toHaveLength(1)
    expect(fetchMock).not.toHaveBeenCalled()
  })

  it('requires an explicit in-memory identity, omits session_id first, and sends it on follow-up', async () => {
    await mount()
    await chooseMode('Live')
    expect(container.querySelector('textarea')?.disabled).toBe(true)
    await createIdentity()
    expect(container.querySelector('textarea')?.disabled).toBe(false)
    await submit('Find pizza in Pune')
    await submit('Show vegetarian options')

    const calls = chatCalls()
    expect(calls).toHaveLength(2)
    expect(calls[0][1].body).toBe(JSON.stringify({ message: 'Find pizza in Pune' }))
    expect(calls[1][1].body).toBe(JSON.stringify({ message: 'Show vegetarian options', session_id: SESSION }))
    const keys = calls.map(([, init]) => new Headers(init.headers).get('Idempotency-Key'))
    expect(keys.every((key) => key && /^[0-9a-f-]{36}$/i.test(key))).toBe(true)
    expect(new Set(keys).size).toBe(2)
    expect(new Headers(calls[0][1].headers).get('Authorization')).toBe('Bearer temporary-dev-token')
    expect(container.textContent).toContain('LIVE')
    expect(container.textContent).toContain('A verified assistant reply.')
    expect(document.activeElement).toBe(container.querySelector('textarea'))
  })

  it('refreshes the authenticated Live cart after chat and shows only backend-projected tool events', async () => {
    let cartReads = 0
    fetchMock.mockImplementation(async (input: RequestInfo | URL) => {
      const path = String(input)
      if (path.endsWith('/api/auth/demo-login')) {
        return new Response(JSON.stringify({ access_token: 'temporary-dev-token', token_type: 'bearer', expires_in: 1800 }), { status: 200 })
      }
      if (path.endsWith('/api/cart/panel')) {
        cartReads += 1
        const cart = cartReads < 2 ? emptyLiveCart : {
          cart_id: 'cf8e9162-a43b-4f47-a82b-82a4aa482dd4', restaurant_name: 'Synthetic Sprout',
          items: [{
            id: 'd531b58b-48fb-4af9-8e15-237b9d9de394', dish_id: 'D9002', dish_name: 'Garden Rice Bowl',
            quantity: 2, unit_price: '165.00', line_total: '330.00', veg_type: 'veg', jain_friendly: true,
            allergens: [], spice_level: 1,
          }], subtotal: '330.00', validation_warnings: [],
        }
        return new Response(JSON.stringify(cart), { status: 200 })
      }
      return new Response(JSON.stringify({
        ...liveResponse,
        tool_events: [{ tool_name: 'add_to_cart', state: 'succeeded' }],
      }), { status: 200 })
    })
    await mount()
    await chooseMode('Live')
    await createIdentity()
    await submit('Add two Garden Rice Bowls')
    expect(cartReads).toBeGreaterThanOrEqual(2)
    expect(container.textContent).toContain('Synthetic Sprout')
    expect(container.textContent).toContain('Garden Rice Bowl')
    expect(container.textContent).toContain('₹330.00')
    expect(container.textContent).toContain('Add to cart')
    expect(container.textContent).toContain('succeeded')
    const cartRequest = fetchMock.mock.calls.find(([input]) => String(input).endsWith('/api/cart/panel'))
    expect(new Headers(cartRequest?.[1]?.headers).get('Authorization')).toBe('Bearer temporary-dev-token')
    expect(container.textContent).not.toContain('temporary-dev-token')
    expect(localStorage.length).toBe(0)
  })

  it.each(['network', '503'])('resends an explicit %s retry with the exact payload and renders a replay only once', async (failure) => {
    let chatCount = 0
    fetchMock.mockImplementation(async (input: RequestInfo | URL) => {
      if (String(input).endsWith('/api/auth/demo-login')) {
        return new Response(JSON.stringify({ access_token: 'temporary-dev-token', token_type: 'bearer', expires_in: 1800 }), { status: 200 })
      }
      if (String(input).endsWith('/api/cart/panel')) return new Response(JSON.stringify(emptyLiveCart), { status: 200 })
      chatCount += 1
      if (chatCount === 1 && failure === 'network') throw new TypeError('private network detail')
      return chatCount === 1
        ? new Response(JSON.stringify({ detail: 'private failure detail' }), { status: 503 })
        : new Response(JSON.stringify(liveResponse), { status: 200 })
    })
    await mount()
    await chooseMode('Live')
    await createIdentity()
    await submit('Keep this exact request')
    expect(chatCalls()).toHaveLength(1)
    expect(container.textContent).toContain('explicitly retry this same turn')
    expect(container.textContent).toContain('does not cancel or undo the previous backend turn')
    expect(container.textContent).not.toContain('private failure detail')
    expect(container.textContent).not.toContain('private network detail')
    await click('Retry same turn')
    const calls = chatCalls()
    expect(calls).toHaveLength(2)
    expect(new Headers(calls[0][1].headers).get('Idempotency-Key')).toBe(new Headers(calls[1][1].headers).get('Idempotency-Key'))
    expect(calls[0][1].body).toBe(calls[1][1].body)
    expect(container.querySelectorAll('.message--user')).toHaveLength(1)
    expect(container.querySelectorAll('.message--assistant')).toHaveLength(1)
  })

  it('retries a failed follow-up with its exact session ID, key, and body without an automatic retry', async () => {
    let chatCount = 0
    fetchMock.mockImplementation(async (input: RequestInfo | URL) => {
      if (String(input).endsWith('/api/auth/demo-login')) {
        return new Response(JSON.stringify({ access_token: 'temporary-dev-token', token_type: 'bearer', expires_in: 1800 }), { status: 200 })
      }
      if (String(input).endsWith('/api/cart/panel')) return new Response(JSON.stringify(emptyLiveCart), { status: 200 })
      chatCount += 1
      if (chatCount === 2) return new Response(JSON.stringify({ detail: 'private failure detail' }), { status: 503 })
      return new Response(JSON.stringify(liveResponse), { status: 200 })
    })
    await mount()
    await chooseMode('Live')
    await createIdentity()
    await submit('initial Live turn')
    await submit('follow-up that needs an explicit retry')

    const callsBeforeRetry = chatCalls()
    expect(callsBeforeRetry).toHaveLength(2)
    const originalFollowUpBody = callsBeforeRetry[1][1].body
    expect(originalFollowUpBody).toBe(JSON.stringify({ message: 'follow-up that needs an explicit retry', session_id: SESSION }))
    const originalFollowUpKey = new Headers(callsBeforeRetry[1][1].headers).get('Idempotency-Key')
    expect(originalFollowUpKey).toMatch(/^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i)
    expect(container.querySelectorAll('.message--assistant')).toHaveLength(1)
    expect(container.textContent).not.toContain('private failure detail')

    await click('Retry same turn')
    const callsAfterRetry = chatCalls()
    expect(callsAfterRetry).toHaveLength(3)
    expect(callsAfterRetry[2][1].body).toBe(originalFollowUpBody)
    expect(new Headers(callsAfterRetry[2][1].headers).get('Idempotency-Key')).toBe(originalFollowUpKey)
    expect(container.querySelectorAll('.message--user')).toHaveLength(2)
    expect(container.querySelectorAll('.message--assistant')).toHaveLength(2)
  })

  it('keeps a 409 turn blocked until explicit Start new chat and never retries or silently creates a key', async () => {
    let chatCount = 0
    fetchMock.mockImplementation(async (input: RequestInfo | URL) => {
      if (String(input).endsWith('/api/auth/demo-login')) {
        return new Response(JSON.stringify({ access_token: 'temporary-dev-token', token_type: 'bearer', expires_in: 1800 }), { status: 200 })
      }
      if (String(input).endsWith('/api/cart/panel')) return new Response(JSON.stringify(emptyLiveCart), { status: 200 })
      chatCount += 1
      if (chatCount === 2) return new Response(JSON.stringify({ detail: 'private conflict detail' }), { status: 409 })
      return new Response(JSON.stringify(liveResponse), { status: 200 })
    })
    await mount()
    await chooseMode('Live')
    await createIdentity()
    await submit('first request')
    await submit('turn with an unresolved outcome')
    const callsBeforeRecovery = chatCalls()
    expect(callsBeforeRecovery).toHaveLength(2)
    const unresolvedKey = new Headers(callsBeforeRecovery[1][1].headers).get('Idempotency-Key')
    expect(button('Retry same turn')).toBeUndefined()
    expect(container.textContent).toContain('may be in progress or unresolved')
    expect(container.textContent).toContain('does not cancel or undo the previous backend turn')
    expect(container.textContent).not.toContain('private conflict detail')
    expect(container.querySelector('textarea')?.disabled).toBe(true)
    expect(container.querySelectorAll('.message--assistant')).toHaveLength(1)
    await submit('follow-up must remain blocked')
    expect(chatCalls()).toHaveLength(2)

    await click('Start new chat')
    expect(container.querySelectorAll('.message--user')).toHaveLength(0)
    expect(container.querySelectorAll('.message--assistant')).toHaveLength(0)
    expect(chatCalls()).toHaveLength(2)
    await submit('deliberate new conversation')
    const recoveredCalls = chatCalls()
    expect(recoveredCalls).toHaveLength(3)
    expect(recoveredCalls[2][1].body).toBe(JSON.stringify({ message: 'deliberate new conversation' }))
    const newKey = new Headers(recoveredCalls[2][1].headers).get('Idempotency-Key')
    expect(newKey).not.toBe(unresolvedKey)
  })

  it('blocks mode, New chat, and identity changes while pending and keeps delayed results with their Live identity', async () => {
    let finishFirstRequest: ((response: Response) => void) | undefined
    let chatCount = 0
    fetchMock.mockImplementation(async (input: RequestInfo | URL) => {
      if (String(input).endsWith('/api/auth/demo-login')) {
        return new Response(JSON.stringify({ access_token: 'temporary-dev-token', token_type: 'bearer', expires_in: 1800 }), { status: 200 })
      }
      if (String(input).endsWith('/api/cart/panel')) return new Response(JSON.stringify(emptyLiveCart), { status: 200 })
      chatCount += 1
      if (chatCount === 1) return new Promise<Response>((resolve) => { finishFirstRequest = resolve })
      return new Response(JSON.stringify(liveResponse), { status: 200 })
    })
    await mount()
    await chooseMode('Live')
    await createIdentity()
    await act(async () => {
      fillMessage('first')
      container.querySelector('form')?.dispatchEvent(new Event('submit', { bubbles: true, cancelable: true }))
      fillMessage('second')
      container.querySelector('form')?.dispatchEvent(new Event('submit', { bubbles: true, cancelable: true }))
      await settle()
    })
    expect(chatCalls()).toHaveLength(1)
    expect(container.querySelector('textarea')?.disabled).toBe(true)
    expect(button('Demo')?.disabled).toBe(true)
    expect(button('Live')?.disabled).toBe(true)
    expect(container.querySelector('.new-chat-button')?.hasAttribute('disabled')).toBe(true)
    expect(container.querySelector('.topbar__new-chat')?.hasAttribute('disabled')).toBe(true)
    expect(button('Sign out')?.disabled).toBe(true)
    expect(container.querySelector('.loading-row[role="status"]')?.getAttribute('aria-label')).toBe('Waiting for the live chat service')
    await act(async () => { finishFirstRequest?.(new Response(JSON.stringify(liveResponse), { status: 200 })); await settle() })
    expect(container.querySelectorAll('.message--user')).toHaveLength(1)
    expect(container.querySelectorAll('.message--assistant')).toHaveLength(1)
    expect(container.textContent).toContain('first')
    expect(container.textContent).not.toContain('second')

    await chooseMode('Demo')
    expect(container.textContent).not.toContain('first')
    await chooseMode('Live')
    expect(container.textContent).toContain('first')
    await submit('follow-up after delayed response')
    const calls = chatCalls()
    expect(calls).toHaveLength(2)
    expect(new Headers(calls[1][1].headers).get('Authorization')).toBe('Bearer temporary-dev-token')
    expect(calls[1][1].body).toBe(JSON.stringify({ message: 'follow-up after delayed response', session_id: SESSION }))
  })

  it('keeps Demo and Live histories isolated and New chat clears only the selected in-memory history', async () => {
    vi.useFakeTimers()
    await mount()
    await submit('demo-only prompt')
    await act(async () => { vi.advanceTimersByTime(700) })
    expect(container.textContent).toContain('demo-only prompt')
    await chooseMode('Live')
    await createIdentity()
    await submit('live-only prompt')
    expect(container.textContent).toContain('live-only prompt')
    expect(container.textContent).not.toContain('demo-only prompt')
    await chooseMode('Demo')
    expect(container.textContent).toContain('demo-only prompt')
    expect(container.textContent).not.toContain('live-only prompt')
    await chooseMode('Live')
    expect(container.textContent).toContain('live-only prompt')
    await act(async () => { container.querySelector('.new-chat-button')?.dispatchEvent(new MouseEvent('click', { bubbles: true })) })
    expect(container.textContent).not.toContain('live-only prompt')
    await submit('fresh live conversation')
    const calls = chatCalls()
    expect(calls).toHaveLength(2)
    expect(calls[1][1].body).toBe(JSON.stringify({ message: 'fresh live conversation' }))
    await chooseMode('Demo')
    expect(container.textContent).toContain('demo-only prompt')
  })

  it('clears the previous Live session when an evaluation identity is replaced', async () => {
    let tokenNumber = 0
    fetchMock.mockImplementation(async (input: RequestInfo | URL) => {
      if (String(input).endsWith('/api/auth/demo-login')) {
        tokenNumber += 1
        return new Response(JSON.stringify({ access_token: `token-${tokenNumber}`, token_type: 'bearer', expires_in: 1800 }), { status: 200 })
      }
      return new Response(JSON.stringify(liveResponse), { status: 200 })
    })
    await mount()
    await chooseMode('Live')
    await createIdentity()
    await submit('first identity turn')
    expect(container.textContent).toContain('first identity turn')
    await click('Sign out')
    await createIdentity()
    expect(container.textContent).not.toContain('first identity turn')
    await submit('new identity turn')
    const calls = chatCalls()
    expect(calls).toHaveLength(2)
    expect(new Headers(calls[1][1].headers).get('Authorization')).toBe('Bearer token-2')
    expect(calls[1][1].body).toBe(JSON.stringify({ message: 'new identity turn' }))
  })

  it('clears a rejected identity and never reuses its session or key after explicit replacement', async () => {
    let tokenNumber = 0
    let chatCount = 0
    fetchMock.mockImplementation(async (input: RequestInfo | URL) => {
      if (String(input).endsWith('/api/auth/demo-login')) {
        tokenNumber += 1
        return new Response(JSON.stringify({ access_token: `identity-token-${tokenNumber}`, token_type: 'bearer', expires_in: 1800 }), { status: 200 })
      }
      if (String(input).endsWith('/api/cart/panel')) return new Response(JSON.stringify(emptyLiveCart), { status: 200 })
      chatCount += 1
      if (chatCount === 2) return new Response(JSON.stringify({ detail: 'private unauthorized detail' }), { status: 401 })
      return new Response(JSON.stringify(liveResponse), { status: 200 })
    })
    await mount()
    await chooseMode('Live')
    await createIdentity()
    await submit('first identity turn')
    await submit('turn rejected for expired identity')

    const callsAfterUnauthorized = chatCalls()
    expect(callsAfterUnauthorized).toHaveLength(2)
    const rejectedKey = new Headers(callsAfterUnauthorized[1][1].headers).get('Idempotency-Key')
    expect(new Headers(callsAfterUnauthorized[1][1].headers).get('Authorization')).toBe('Bearer identity-token-1')
    expect(container.querySelector('textarea')?.disabled).toBe(true)
    expect(container.textContent).toContain('This identity cannot continue its live session')
    expect(container.textContent).not.toContain('private unauthorized detail')

    await submit('blocked while identity is rejected')
    expect(chatCalls()).toHaveLength(2)
    await createIdentity()
    await submit('fresh identity conversation')

    const callsAfterReplacement = chatCalls()
    expect(callsAfterReplacement).toHaveLength(3)
    expect(new Headers(callsAfterReplacement[2][1].headers).get('Authorization')).toBe('Bearer identity-token-2')
    expect(callsAfterReplacement[2][1].body).toBe(JSON.stringify({ message: 'fresh identity conversation' }))
    const replacementKey = new Headers(callsAfterReplacement[2][1].headers).get('Idempotency-Key')
    expect(replacementKey).not.toBe(rejectedKey)
    expect(replacementKey).not.toBe(new Headers(callsAfterReplacement[0][1].headers).get('Idempotency-Key'))
  })

  it.each([
    [401, 'Demo access expired or was rejected.'],
    [404, 'conversation session is unavailable'],
    [409, 'in progress or unresolved'],
    [422, 'live chat request was invalid'],
    [503, 'temporarily unavailable'],
  ])('handles HTTP %s without treating it as success or leaking server details', async (status, safeText) => {
    fetchMock.mockImplementation(async (input: RequestInfo | URL) => {
      if (String(input).endsWith('/api/auth/demo-login')) {
        return new Response(JSON.stringify({ access_token: 'temporary-dev-token', token_type: 'bearer', expires_in: 1800 }), { status: 200 })
      }
      if (String(input).endsWith('/api/cart/panel')) return new Response(JSON.stringify(emptyLiveCart), { status: 200 })
      return new Response(JSON.stringify({ detail: 'backend secret and raw traceback' }), { status })
    })
    await mount()
    await chooseMode('Live')
    await createIdentity()
    await submit('test failure')
    expect(container.textContent?.toLowerCase()).toContain(String(safeText).toLowerCase())
    expect(container.textContent).not.toContain('backend secret')
    expect(container.textContent).not.toContain('raw traceback')
    expect(container.querySelectorAll('.message--assistant')).toHaveLength(0)
    expect(container.querySelector('[role="alert"]')).not.toBeNull()
    expect(chatCalls()).toHaveLength(1)
    expect(Boolean(button('Retry same turn'))).toBe(status === 503)
    expect(Boolean(button('Start new chat'))).toBe(true)
    if (status === 401) {
      expect(container.textContent).toContain('This identity cannot continue its live session')
      await act(async () => { container.querySelector('.new-chat-button')?.dispatchEvent(new MouseEvent('click', { bubbles: true })) })
      expect(container.querySelector('textarea')?.disabled).toBe(true)
      expect(container.textContent).toContain('Sign in to demo')
      expect(button('Sign in to demo')).toBeDefined()
      await act(async () => { fillCode() })
      await createIdentity()
      expect(container.querySelector('textarea')?.disabled).toBe(false)
    }
  })

  it('does not persist the development token or session state in browser storage', async () => {
    const secret = 'evaluation-token-memory-only'
    fetchMock.mockImplementation(async (input: RequestInfo | URL) => {
      if (String(input).endsWith('/api/auth/demo-login')) {
        return new Response(JSON.stringify({ access_token: secret, token_type: 'bearer', expires_in: 1800 }), { status: 200 })
      }
      return new Response(JSON.stringify(liveResponse), { status: 200 })
    })
    await mount()
    await chooseMode('Live')
    await createIdentity()
    await submit('private turn text')
    expect(localStorage.length).toBe(0)
    expect(sessionStorage.length).toBe(0)
    expect(document.cookie).toBe('')
    expect(container.textContent).not.toContain(secret)
    expect(window.location.href).not.toContain(secret)
    expect(window.location.href).not.toContain(SESSION)
  })

  it('completes the Demo discovery, menu, and cart journey without any network or order actions', async () => {
    await mount()
    const discovery = container.querySelector<HTMLDetailsElement>('.restaurant-browser')
    await act(async () => { if (discovery) discovery.open = true })

    const setControl = async (element: HTMLInputElement | HTMLSelectElement, value: string) => act(async () => {
      const setter = Object.getOwnPropertyDescriptor(Object.getPrototypeOf(element), 'value')?.set
      setter?.call(element, value)
      element.dispatchEvent(new Event(element instanceof HTMLInputElement ? 'input' : 'change', { bubbles: true }))
    })
    const search = Array.from(container.querySelectorAll('label')).find((label) => label.textContent?.includes('Search demo restaurants'))?.querySelector('input')
    const city = Array.from(container.querySelectorAll('label')).find((label) => label.textContent?.includes('Filter by city'))?.querySelector('select')
    const cuisine = Array.from(container.querySelectorAll('label')).find((label) => label.textContent?.includes('Filter by cuisine'))?.querySelector('select')
    expect(search && city && cuisine).toBeTruthy()
    await setControl(search!, 'Noodles')
    await setControl(city!, 'Chennai')
    await setControl(cuisine!, 'Fictional noodle bowls')
    expect(container.querySelectorAll('.restaurant-card')).toHaveLength(1)
    expect(container.textContent).toContain('Paper Lantern Noodles')
    expect(container.textContent).not.toContain('Juniper Moon Kitchen')

    await act(async () => container.querySelector<HTMLButtonElement>('[aria-label="View fictional menu for Paper Lantern Noodles"]')?.click())
    expect(container.querySelectorAll('.restaurant-dish')).toHaveLength(2)
    const addDish = async (name: string) => act(async () => {
      const dish = Array.from(container.querySelectorAll('article.restaurant-dish')).find((article) => article.textContent?.includes(name))
      Array.from(dish?.querySelectorAll<HTMLButtonElement>('button') ?? []).find((item) => item.textContent?.trim() === 'Add to demo cart')?.click()
    })
    await addDish('Lantern Sesame Noodles')
    expect(container.textContent).toContain('DEMO - ILLUSTRATIVE ONLY')
    expect(container.textContent).toContain('DEMO subtotal: INR 260.00')
    await act(async () => container.querySelector<HTMLButtonElement>('[aria-label="Increase Lantern Sesame Noodles quantity"]')?.click())
    expect(container.textContent).toContain('DEMO subtotal: INR 520.00')
    await act(async () => container.querySelector<HTMLButtonElement>('[aria-label="Decrease Lantern Sesame Noodles quantity"]')?.click())
    expect(container.textContent).toContain('DEMO subtotal: INR 260.00')
    await addDish('Red Kite Chili Noodles')
    expect(container.textContent).toContain('DEMO subtotal: INR 570.00')
    await act(async () => container.querySelector<HTMLButtonElement>('[aria-label="Remove Red Kite Chili Noodles from demo cart"]')?.click())
    expect(container.textContent).toContain('DEMO subtotal: INR 260.00')

    await click('Back to restaurants')
    const currentSearch = Array.from(container.querySelectorAll('label')).find((label) => label.textContent?.includes('Search demo restaurants'))?.querySelector('input')
    await setControl(currentSearch!, 'no matching restaurant')
    await click('Clear filters')
    await act(async () => container.querySelector<HTMLButtonElement>('[aria-label="View fictional menu for Juniper Moon Kitchen"]')?.click())
    await addDish('Moonlit Coconut Curry')
    expect(container.textContent).toContain('Replace the demo cart?')
    expect(container.textContent).toContain('Restaurant: Paper Lantern Noodles')
    await click('Keep current cart')
    expect(container.textContent).toContain('Restaurant: Paper Lantern Noodles')
    await addDish('Moonlit Coconut Curry')
    await click('Replace demo cart')
    expect(container.textContent).toContain('Restaurant: Juniper Moon Kitchen')
    expect(container.textContent).not.toContain('Lantern Sesame Noodles')
    await click('Clear demo cart')
    expect(container.textContent).toContain('Clear the demo cart?')
    await act(async () => Array.from(container.querySelector('.demo-cart-confirmation')?.querySelectorAll<HTMLButtonElement>('button') ?? []).find((item) => item.textContent?.trim() === 'Clear demo cart')?.click())
    expect(container.textContent).toContain('Your demo cart is empty.')
    const buttonLabels = Array.from(container.querySelectorAll('button')).map((item) => item.textContent?.trim() ?? '')
    expect(buttonLabels.some((label) => /checkout|payment|place order|cancel order|track order/i.test(label))).toBe(false)
    expect(fetchMock).not.toHaveBeenCalled()
    expect(chatCalls()).toHaveLength(0)
  })

  it('isolates the Demo cart from Live chat and preserves Live auth, session, and same-key retry', async () => {
    let chatCount = 0
    fetchMock.mockImplementation(async (input: RequestInfo | URL) => {
      if (String(input).endsWith('/api/auth/demo-login')) {
        return new Response(JSON.stringify({ access_token: 'temporary-dev-token', token_type: 'bearer', expires_in: 1800 }), { status: 200 })
      }
      if (String(input).endsWith('/api/cart/panel')) return new Response(JSON.stringify(emptyLiveCart), { status: 200 })
      chatCount += 1
      if (chatCount === 2) return new Response(JSON.stringify({ detail: 'private API detail' }), { status: 503 })
      return new Response(JSON.stringify(liveResponse), { status: 200 })
    })

    await mount()
    const discovery = container.querySelector<HTMLDetailsElement>('.restaurant-browser')
    await act(async () => { if (discovery) discovery.open = true })
    await act(async () => container.querySelector<HTMLButtonElement>('[aria-label="View fictional menu for Juniper Moon Kitchen"]')?.click())
    const dish = Array.from(container.querySelectorAll('article.restaurant-dish')).find((article) => article.textContent?.includes('Moonlit Coconut Curry'))
    await act(async () => Array.from(dish?.querySelectorAll<HTMLButtonElement>('button') ?? []).find((item) => item.textContent?.trim() === 'Add to demo cart')?.click())
    await click('Back to restaurants')
    await act(async () => container.querySelector<HTMLButtonElement>('[aria-label="View fictional menu for Paper Lantern Noodles"]')?.click())
    const otherDish = Array.from(container.querySelectorAll('article.restaurant-dish')).find((article) => article.textContent?.includes('Lantern Sesame Noodles'))
    await act(async () => Array.from(otherDish?.querySelectorAll<HTMLButtonElement>('button') ?? []).find((item) => item.textContent?.trim() === 'Add to demo cart')?.click())
    expect(container.textContent).toContain('Replace the demo cart?')
    expect(fetchMock).not.toHaveBeenCalled()

    await chooseMode('Live')
    expect(container.textContent).toContain('Live restaurant discovery is not connected yet')
    expect(container.textContent).not.toContain('Juniper Moon Kitchen')
    expect(container.textContent).not.toContain('Paper Lantern Noodles')
    expect(container.textContent).not.toContain('Moonlit Coconut Curry')
    expect(container.textContent).not.toContain('Lantern Sesame Noodles')
    expect(container.querySelector('.demo-cart')).toBeNull()
    expect(container.querySelector('.demo-cart-confirmation')).toBeNull()
    expect(fetchMock).not.toHaveBeenCalled()

    await createIdentity()
    expect(fetchMock.mock.calls.filter(([input]) => String(input).endsWith('/api/auth/demo-login'))).toHaveLength(1)
    await submit('first live turn after Demo browsing')
    await submit('live follow-up uses backend session')
    expect(chatCalls()).toHaveLength(2)
    const first = chatCalls()[0]
    const failedFollowUp = chatCalls()[1]
    expect(first[1].body).toBe(JSON.stringify({ message: 'first live turn after Demo browsing' }))
    expect(failedFollowUp[1].body).toBe(JSON.stringify({ message: 'live follow-up uses backend session', session_id: SESSION }))
    expect(new Headers(first[1].headers).get('Authorization')).toBe('Bearer temporary-dev-token')
    const firstKey = new Headers(first[1].headers).get('Idempotency-Key')
    const followUpKey = new Headers(failedFollowUp[1].headers).get('Idempotency-Key')
    expect(firstKey).toMatch(/^[0-9a-f-]{36}$/i)
    expect(followUpKey).toMatch(/^[0-9a-f-]{36}$/i)
    expect(followUpKey).not.toBe(firstKey)
    expect(container.textContent).not.toContain('private API detail')
    expect(container.querySelectorAll('.message--assistant')).toHaveLength(1)

    await click('Retry same turn')
    expect(chatCalls()).toHaveLength(3)
    expect(chatCalls()[2][1].body).toBe(failedFollowUp[1].body)
    expect(new Headers(chatCalls()[2][1].headers).get('Idempotency-Key')).toBe(followUpKey)
    expect(container.querySelectorAll('.message--assistant')).toHaveLength(2)
    expect(chatCalls().every(([, init]) => !String(init.body).includes('demo-restaurant') && !String(init.body).includes('demo-dish'))).toBe(true)

    await chooseMode('Demo')
    const demoPanel = container.querySelector<HTMLDetailsElement>('.restaurant-browser')
    await act(async () => { if (demoPanel) demoPanel.open = true })
    expect(container.textContent).toContain('Your demo cart is empty.')
    expect(container.textContent).not.toContain('DEMO subtotal:')
    expect(fetchMock.mock.calls.filter(([input]) => String(input).endsWith('/api/agent/chat'))).toHaveLength(3)
  })
})
