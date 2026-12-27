import { describe, expect, it } from 'vitest'
import { ChatApiError, type FetchLike } from './chatApi'
import { saveDemoDeliveryLocation, signInToDemo } from './demoAuth'

describe('restricted demo authentication requests', () => {
  it('sends the access code only to the dedicated backend endpoint and validates the response', async () => {
    const calls: Array<[RequestInfo | URL, RequestInit | undefined]> = []
    const fetchImpl: FetchLike = async (input, init) => {
      calls.push([input, init])
      return new Response(JSON.stringify({ access_token: 'memory-only-token', token_type: 'bearer', expires_in: 900 }), { status: 200 })
    }
    const result = await signInToDemo('https://api.example.test', 'one-time-demo-code', fetchImpl)
    expect(result.expires_in).toBe(900)
    const [url, init] = calls[0]
    expect(String(url)).toBe('https://api.example.test/api/auth/demo-login')
    expect(init?.method).toBe('POST')
    expect(init?.credentials).toBe('omit')
    expect(init?.body).toBe(JSON.stringify({ access_code: 'one-time-demo-code' }))
    expect(new Headers(init?.headers).has('Authorization')).toBe(false)
    expect(String(url)).not.toContain('one-time-demo-code')
  })

  it('keeps login failures generic and validates token response shape', async () => {
    const denied: FetchLike = async () => new Response(JSON.stringify({ detail: 'private denial detail' }), { status: 401 })
    await expect(signInToDemo('https://api.example.test', 'bad', denied)).rejects.toThrow(ChatApiError)
    await expect(signInToDemo('https://api.example.test', 'bad', denied)).rejects.not.toThrow('private denial detail')
    const malformed: FetchLike = async () => new Response(JSON.stringify({ access_token: 'secret', token_type: 'bearer', expires_in: -1 }), { status: 200 })
    await expect(signInToDemo('https://api.example.test', 'code', malformed)).rejects.toThrow(ChatApiError)
  })

  it('sends saved delivery location only in an authenticated profile request', async () => {
    let call: [RequestInfo | URL, RequestInit | undefined] | undefined
    const fetchImpl: FetchLike = async (input, init) => {
      call = [input, init]
      return new Response(null, { status: 204 })
    }
    await saveDemoDeliveryLocation('https://api.example.test', 'bearer-token', 18.52, 73.85, fetchImpl)
    expect(String(call?.[0])).toBe('https://api.example.test/api/profile/delivery-location')
    expect(call?.[1]?.method).toBe('PUT')
    expect(new Headers(call?.[1]?.headers).get('Authorization')).toBe('Bearer bearer-token')
    expect(call?.[1]?.body).toBe(JSON.stringify({ delivery_latitude: 18.52, delivery_longitude: 73.85 }))
  })
})
