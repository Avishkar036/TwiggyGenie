// @vitest-environment jsdom
import { act } from 'react'
import { createRoot, type Root } from 'react-dom/client'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { LiveCartPanel } from './LiveCartPanel'

Object.assign(globalThis, { IS_REACT_ACT_ENVIRONMENT: true })

const ITEM_ID = 'd531b58b-48fb-4af9-8e15-237b9d9de394'
const ITEM = {
  id: ITEM_ID, dish_id: 'D9002', dish_name: 'Garden Rice Bowl', quantity: 2,
  unit_price: '165.00', line_total: '330.00', veg_type: 'veg', jain_friendly: true,
  allergens: ['peanut'], spice_level: 0,
}
const cart = (quantity = 2) => ({
  cart_id: 'cf8e9162-a43b-4f47-a82b-82a4aa482dd4', restaurant_name: 'Synthetic Sprout',
  items: [{ ...ITEM, quantity, line_total: `${quantity * 165}.00` }],
  subtotal: `${quantity * 165}.00`,
  validation_warnings: [{ dish_id: 'D9002', dish_name: 'Garden Rice Bowl', code: 'spice_level_unknown', message: 'Spice level is unknown.' }],
})
const emptyCart = { cart_id: null, restaurant_name: null, items: [], subtotal: '0.00', validation_warnings: [] }

describe('LiveCartPanel', () => {
  let container: HTMLDivElement
  let root: Root
  let fetchMock: ReturnType<typeof vi.fn>
  let onAuthExpired: ReturnType<typeof vi.fn<() => void>>

  beforeEach(() => {
    container = document.createElement('div')
    document.body.append(container)
    root = createRoot(container)
    fetchMock = vi.fn(async () => new Response(JSON.stringify(cart()), { status: 200 }))
    vi.stubGlobal('fetch', fetchMock)
    onAuthExpired = vi.fn<() => void>()
  })
  afterEach(() => {
    act(() => root.unmount())
    container.remove()
    vi.unstubAllGlobals()
  })

  const render = async (refreshKey = 0) => act(async () => {
    root.render(<LiveCartPanel token="memory-only-token" refreshKey={refreshKey} onAuthExpired={onAuthExpired} />)
    await new Promise((resolve) => setTimeout(resolve, 0))
  })
  const click = async (name: string) => act(async () => {
    Array.from(container.querySelectorAll('button')).find((button) => button.getAttribute('aria-label') === name)?.click()
    await new Promise((resolve) => setTimeout(resolve, 0))
  })

  it('loads only authenticated Commerce data and renders dietary warnings and totals', async () => {
    await render()
    expect(container.textContent).toContain('Synthetic Sprout')
    expect(container.textContent).toContain('Garden Rice Bowl')
    expect(container.textContent).toContain('Allergens: peanut.')
    expect(container.textContent).toContain('Spice level is unknown.')
    expect(container.textContent).toContain('Subtotal')
    expect(container.textContent).toContain('330.00')
    const request = fetchMock.mock.calls[0]
    expect(String(request[0])).toBe('http://localhost:8000/api/cart/panel')
    expect(new Headers(request[1]?.headers).get('Authorization')).toBe('Bearer memory-only-token')
    expect(localStorage.length).toBe(0)
  })

  it('sets quantity once, then refreshes authoritative cart state', async () => {
    let reads = 0
    let quantity = 2
    fetchMock.mockImplementation(async (_input: RequestInfo | URL, init?: RequestInit) => {
      if (init?.method === 'PATCH') {
        quantity = JSON.parse(init.body as string).quantity as number
        return new Response('{}', { status: 200 })
      }
      reads += 1
      return new Response(JSON.stringify(cart(quantity)), { status: 200 })
    })
    await render()
    await click('Increase Garden Rice Bowl quantity')
    expect(container.textContent).toContain('495.00')
    await click('Decrease Garden Rice Bowl quantity')
    const mutations = fetchMock.mock.calls.filter(([, init]) => init?.method === 'PATCH')
    expect(mutations).toHaveLength(2)
    expect(mutations.map(([, init]) => JSON.parse(init?.body as string))).toEqual([{ quantity: 3 }, { quantity: 2 }])
    expect(container.textContent).toContain('Subtotal')
    expect(container.textContent).toContain('330.00')
    expect(reads).toBe(3)
  })

  it('removes a line and shows the empty state from refreshed server data', async () => {
    fetchMock.mockImplementation(async (_input: RequestInfo | URL, init?: RequestInit) => {
      if (init?.method === 'DELETE') return new Response('{}', { status: 200 })
      return new Response(JSON.stringify(fetchMock.mock.calls.some(([, request]) => request?.method === 'DELETE') ? emptyCart : cart()), { status: 200 })
    })
    await render()
    await click('Remove Garden Rice Bowl from cart')
    expect(fetchMock.mock.calls.filter(([, init]) => init?.method === 'DELETE')).toHaveLength(1)
    expect(container.textContent).toContain('Your Live cart is empty.')
  })

  it('does not retry a network-uncertain mutation and refreshes read-only state', async () => {
    let reads = 0
    fetchMock.mockImplementation(async (_input: RequestInfo | URL, init?: RequestInit) => {
      if (init?.method === 'PATCH') throw new TypeError('private network detail')
      reads += 1
      return new Response(JSON.stringify(cart()), { status: 200 })
    })
    await render()
    await click('Increase Garden Rice Bowl quantity')
    expect(fetchMock.mock.calls.filter(([, init]) => init?.method === 'PATCH')).toHaveLength(1)
    expect(reads).toBe(2)
    expect(container.textContent).toContain('latest cart state was refreshed')
    expect(container.textContent).not.toContain('private network detail')
  })

  it('clears the identity after authentication expires', async () => {
    fetchMock.mockImplementation(async () => new Response('{}', { status: 401 }))
    await render()
    expect(onAuthExpired).toHaveBeenCalledTimes(1)
    expect(container.textContent).not.toContain('memory-only-token')
  })
})
