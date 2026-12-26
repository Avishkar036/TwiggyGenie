import { describe, expect, it } from 'vitest'
import { ChatApiError } from './chatApi'
import { createDevelopmentToken } from './developmentAuth'
import type { FetchLike } from './chatApi'

describe('development evaluation token request', () => {
  it('calls the eval endpoint only when asked and validates the token response', async () => {
    const calls: Array<[RequestInfo | URL, RequestInit | undefined]> = []
    const fetchImpl: FetchLike = async (input, init) => {
      calls.push([input, init])
      return new Response(JSON.stringify({ access_token: 'memory-only-secret', token_type: 'bearer', expires_in: 1800 }), { status: 200 })
    }
    const result = await createDevelopmentToken('http://localhost:8000', fetchImpl)

    expect(result).toEqual({ access_token: 'memory-only-secret', token_type: 'bearer', expires_in: 1800 })
    const [url, init] = calls[0]
    expect(String(url)).toBe('http://localhost:8000/api/eval/token')
    expect(init?.method).toBe('POST')
    expect(init?.credentials).toBe('omit')
    expect(new Headers(init?.headers).get('Content-Type')).toBe('application/json')
    expect(init?.body).toBe(JSON.stringify({ diet: 'veg', allergens: [], city: 'Pune' }))
    expect(new Headers(init?.headers).has('Authorization')).toBe(false)
  })

  it('returns generic failures without exposing token or server details', async () => {
    const fetchImpl: FetchLike = async () => new Response('private server detail', { status: 500 })
    await expect(createDevelopmentToken('http://localhost:8000', fetchImpl)).rejects.toThrow('could not be completed')
    const malformed: FetchLike = async () => new Response(JSON.stringify({ access_token: 'secret', token_type: 'bearer', expires_in: -1 }), { status: 200 })
    await expect(createDevelopmentToken('http://localhost:8000', malformed)).rejects.toThrow(ChatApiError)
    const network: FetchLike = async () => { throw new Error('evaluation-token private network detail') }
    await expect(createDevelopmentToken('http://localhost:8000', network)).rejects.toThrow('could not reach the API')
    await expect(createDevelopmentToken('http://localhost:8000', network)).rejects.not.toThrow('evaluation-token')
  })

  it('sends optional delivery coordinates only as profile fields when both are supplied', async () => {
    const calls: Array<RequestInit | undefined> = []
    const fetchImpl: FetchLike = async (_input, init) => {
      calls.push(init)
      return new Response(JSON.stringify({ access_token: 'temporary', token_type: 'bearer', expires_in: 900 }), { status: 200 })
    }
    await createDevelopmentToken('http://localhost:8000', fetchImpl, { latitude: 18.5204, longitude: 73.8567 })
    expect(JSON.parse(String(calls[0]?.body))).toEqual({
      diet: 'veg', allergens: [], city: 'Pune', delivery_latitude: 18.5204, delivery_longitude: 73.8567,
    })
  })
})
