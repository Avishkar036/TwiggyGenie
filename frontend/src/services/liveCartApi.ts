import { apiEndpoint, type FetchLike } from './chatApi'
import type { LiveCartSnapshot } from '../types/liveCart'

const UUID_PATTERN = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i

export class LiveCartApiError extends Error {
  readonly status: number | null

  constructor(status: number | null) {
    super(status === 401 ? 'Authentication expired.' : 'The Live cart request could not be completed.')
    this.name = 'LiveCartApiError'
    this.status = status
  }

  get unauthorized(): boolean { return this.status === 401 }
}

function validAmount(value: unknown): value is string | number {
  return (typeof value === 'string' && /^\d+(?:\.\d+)?$/.test(value)) ||
    (typeof value === 'number' && Number.isFinite(value) && value >= 0)
}

function validateSnapshot(value: unknown): LiveCartSnapshot {
  if (!value || typeof value !== 'object' || Array.isArray(value)) throw new LiveCartApiError(null)
  const cart = value as Record<string, unknown>
  const keys = ['cart_id', 'restaurant_name', 'items', 'subtotal', 'validation_warnings']
  if (Object.keys(cart).sort().join('|') !== keys.sort().join('|') ||
      !(cart.cart_id === null || (typeof cart.cart_id === 'string' && UUID_PATTERN.test(cart.cart_id))) ||
      !(cart.restaurant_name === null || typeof cart.restaurant_name === 'string') ||
      !Array.isArray(cart.items) || !validAmount(cart.subtotal) || !Array.isArray(cart.validation_warnings)) {
    throw new LiveCartApiError(null)
  }
  const items = cart.items.map((raw): LiveCartSnapshot['items'][number] => {
    if (!raw || typeof raw !== 'object' || Array.isArray(raw)) throw new LiveCartApiError(null)
    const item = raw as Record<string, unknown>
    const itemKeys = ['id', 'dish_id', 'dish_name', 'quantity', 'unit_price', 'line_total', 'veg_type', 'jain_friendly', 'allergens', 'spice_level']
    if (Object.keys(item).sort().join('|') !== itemKeys.sort().join('|') ||
        typeof item.id !== 'string' || !UUID_PATTERN.test(item.id) ||
        typeof item.dish_id !== 'string' || !/^D\d{4}$/.test(item.dish_id) ||
        typeof item.dish_name !== 'string' || !Number.isSafeInteger(item.quantity) || (item.quantity as number) <= 0 ||
        !validAmount(item.unit_price) || !validAmount(item.line_total) ||
        !['veg', 'egg', 'nonveg'].includes(String(item.veg_type)) || typeof item.jain_friendly !== 'boolean' ||
        !Array.isArray(item.allergens) || !item.allergens.every((allergen) => typeof allergen === 'string') ||
        !Number.isInteger(item.spice_level) || (item.spice_level as number) < 0 || (item.spice_level as number) > 5) {
      throw new LiveCartApiError(null)
    }
    return item as unknown as LiveCartSnapshot['items'][number]
  })
  const warnings = cart.validation_warnings.map((raw): LiveCartSnapshot['validation_warnings'][number] => {
    if (!raw || typeof raw !== 'object' || Array.isArray(raw)) throw new LiveCartApiError(null)
    const warning = raw as Record<string, unknown>
    if (Object.keys(warning).sort().join('|') !== ['dish_id', 'dish_name', 'code', 'message'].sort().join('|') ||
        typeof warning.dish_id !== 'string' || typeof warning.dish_name !== 'string' ||
        warning.code !== 'spice_level_unknown' || typeof warning.message !== 'string') throw new LiveCartApiError(null)
    return warning as unknown as LiveCartSnapshot['validation_warnings'][number]
  })
  return {
    cart_id: cart.cart_id as string | null,
    restaurant_name: cart.restaurant_name as string | null,
    items,
    subtotal: String(cart.subtotal),
    validation_warnings: warnings,
  }
}

export function createLiveCartApi(baseUrl: string, fetchImpl: FetchLike = fetch) {
  const cartPanelUrl = apiEndpoint(baseUrl, '/api/cart/panel')
  const request = async (token: string, url: URL, method: string, body?: unknown): Promise<Response> => {
    if (!token.trim()) throw new LiveCartApiError(null)
    try {
      return await fetchImpl(url, {
        method,
        credentials: 'omit',
        headers: { Authorization: `Bearer ${token}`, ...(body ? { 'Content-Type': 'application/json' } : {}) },
        ...(body ? { body: JSON.stringify(body) } : {}),
      })
    } catch {
      throw new LiveCartApiError(null)
    }
  }
  const ensureOk = (response: Response) => {
    if (!response.ok) throw new LiveCartApiError(response.status)
  }

  return {
    async get(token: string): Promise<LiveCartSnapshot> {
      const response = await request(token, cartPanelUrl, 'GET')
      ensureOk(response)
      try { return validateSnapshot(await response.json()) } catch (error) {
        if (error instanceof LiveCartApiError) throw error
        throw new LiveCartApiError(null)
      }
    },
    async setQuantity(token: string, itemId: string, quantity: number): Promise<void> {
      if (!UUID_PATTERN.test(itemId) || !Number.isSafeInteger(quantity) || quantity < 1 || quantity > 2_147_483_647) {
        throw new LiveCartApiError(422)
      }
      const url = new URL(`/api/cart/items/${encodeURIComponent(itemId)}`, cartPanelUrl.origin)
      const response = await request(token, url, 'PATCH', { quantity })
      ensureOk(response)
    },
    async remove(token: string, itemId: string): Promise<void> {
      if (!UUID_PATTERN.test(itemId)) throw new LiveCartApiError(422)
      const url = new URL(`/api/cart/items/${encodeURIComponent(itemId)}`, cartPanelUrl.origin)
      const response = await request(token, url, 'DELETE')
      ensureOk(response)
    },
  }
}
