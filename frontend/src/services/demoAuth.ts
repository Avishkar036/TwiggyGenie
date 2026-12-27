import { apiEndpoint, ChatApiError, type FetchLike } from './chatApi'

export interface DemoTokenResult {
  access_token: string
  token_type: 'bearer'
  expires_in: number
}

/** Sends the access code only to the configured first-party API; never logs or persists it. */
export async function signInToDemo(
  baseUrl: string,
  accessCode: string,
  fetchImpl: FetchLike = fetch,
): Promise<DemoTokenResult> {
  let response: Response
  try {
    response = await fetchImpl(apiEndpoint(baseUrl, '/api/auth/demo-login'), {
      method: 'POST',
      credentials: 'omit',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ access_code: accessCode }),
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
    return token as unknown as DemoTokenResult
  } catch {
    throw new ChatApiError('invalid_response')
  }
}

export async function saveDemoDeliveryLocation(
  baseUrl: string,
  token: string,
  latitude: number,
  longitude: number,
  fetchImpl: FetchLike = fetch,
): Promise<void> {
  let response: Response
  try {
    response = await fetchImpl(apiEndpoint(baseUrl, '/api/profile/delivery-location'), {
      method: 'PUT',
      credentials: 'omit',
      headers: {
        Authorization: `Bearer ${token}`,
        'Content-Type': 'application/json',
      },
      body: JSON.stringify({ delivery_latitude: latitude, delivery_longitude: longitude }),
    })
  } catch {
    throw new ChatApiError('network')
  }
  if (!response.ok) throw new ChatApiError(response.status === 401 ? 'unauthorized' : 'http')
}
