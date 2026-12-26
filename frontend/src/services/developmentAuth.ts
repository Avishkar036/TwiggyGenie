import { apiEndpoint, ChatApiError, type FetchLike } from './chatApi'

export interface DevelopmentTokenResult {
  access_token: string
  token_type: 'bearer'
  expires_in: number
}

/** Called only from the explicit development identity button. Never logs or persists the token. */
export async function createDevelopmentToken(
  baseUrl: string,
  fetchImpl: FetchLike = fetch,
  deliveryLocation?: { latitude: number; longitude: number },
): Promise<DevelopmentTokenResult> {
  let response: Response
  try {
    response = await fetchImpl(apiEndpoint(baseUrl, '/api/eval/token'), {
      method: 'POST',
      credentials: 'omit',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        diet: 'veg',
        allergens: [],
        city: 'Pune',
        ...(deliveryLocation ? {
          delivery_latitude: deliveryLocation.latitude,
          delivery_longitude: deliveryLocation.longitude,
        } : {}),
      }),
    })
  } catch {
    throw new ChatApiError('network')
  }
  if (!response.ok) throw new ChatApiError('http')
  try {
    const value: unknown = await response.json()
    if (!value || typeof value !== 'object' || Array.isArray(value)) throw new Error('invalid')
    const token = value as Record<string, unknown>
    if (typeof token.access_token !== 'string' || token.access_token.length === 0 || token.token_type !== 'bearer' ||
        typeof token.expires_in !== 'number' || !Number.isInteger(token.expires_in) || token.expires_in <= 0) {
      throw new Error('invalid')
    }
    return token as unknown as DevelopmentTokenResult
  } catch {
    throw new ChatApiError('invalid_response')
  }
}
