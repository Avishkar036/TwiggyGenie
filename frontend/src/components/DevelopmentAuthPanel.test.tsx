// @vitest-environment jsdom
import { act } from 'react'
import { createRoot, type Root } from 'react-dom/client'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { DevelopmentAuthPanel } from './DevelopmentAuthPanel'

Object.assign(globalThis, { IS_REACT_ACT_ENVIRONMENT: true })

describe('DevelopmentAuthPanel', () => {
  let container: HTMLDivElement
  let root: Root

  beforeEach(() => {
    container = document.createElement('div')
    document.body.append(container)
    root = createRoot(container)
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

  it('requests a token only after an explicit click and retains it only in React memory', async () => {
    const secret = 'evaluation-token-never-rendered-or-persisted'
    const log = vi.spyOn(console, 'log')
    const info = vi.spyOn(console, 'info')
    const warn = vi.spyOn(console, 'warn')
    const error = vi.spyOn(console, 'error')
    const fetchMock = vi.fn(async () => ({
      ok: true,
      json: async () => ({ access_token: secret, token_type: 'bearer', expires_in: 1800 }),
    } as Response))
    vi.stubGlobal('fetch', fetchMock)
    await act(async () => { root.render(<DevelopmentAuthPanel />) })
    expect(fetchMock).not.toHaveBeenCalled()

    const details = container.querySelector('details')
    expect(details?.textContent).toContain('not a production login')
    const createButton = Array.from(container.querySelectorAll('button')).find((button) => button.textContent?.includes('Create temporary'))
    expect(createButton).toBeDefined()
    await act(async () => {
      createButton?.click()
      await new Promise((resolve) => window.setTimeout(resolve, 0))
    })

    expect(fetchMock).toHaveBeenCalledTimes(1)
    expect(container.textContent).toContain('ready in memory')
    expect(container.textContent).not.toContain(secret)
    expect(localStorage.length).toBe(0)
    expect(sessionStorage.length).toBe(0)
    expect(document.cookie).toBe('')
    expect(log).not.toHaveBeenCalled()
    expect(info).not.toHaveBeenCalled()
    expect(warn).not.toHaveBeenCalled()
    expect(error).not.toHaveBeenCalled()

    await act(async () => root.unmount())
    root = createRoot(container)
    await act(async () => { root.render(<DevelopmentAuthPanel />) })
    expect(container.textContent).not.toContain('ready in memory')
    expect(fetchMock).toHaveBeenCalledTimes(1)
  })

  it('does not automatically request another evaluation identity after a failure', async () => {
    const fetchMock = vi.fn(async () => ({ ok: false, json: async () => ({ detail: 'private server data' }) } as Response))
    vi.stubGlobal('fetch', fetchMock)
    await act(async () => { root.render(<DevelopmentAuthPanel />) })
    const createButton = Array.from(container.querySelectorAll('button')).find((button) => button.textContent?.includes('Create temporary'))
    await act(async () => {
      createButton?.click()
      await new Promise((resolve) => window.setTimeout(resolve, 0))
    })
    expect(fetchMock).toHaveBeenCalledTimes(1)
    expect(container.textContent).toContain('The chat request could not be completed.')
    expect(container.textContent).not.toContain('private server data')
  })
})
