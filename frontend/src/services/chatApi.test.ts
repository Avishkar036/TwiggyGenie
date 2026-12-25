import { describe, expect, it, vi } from 'vitest'
import { ChatApiError, createChatApiClient, validateChatRequest, validateChatResponse, type FetchLike } from './chatApi'

const KEY = '4dc9d9c2-b69d-4a6a-bcbb-49e9256747c8'
const SESSION = '1c1981ac-ffb3-4fa6-995e-67b8f82a982b'
const response = {
  session_id: SESSION,
  assistant_message: 'Demo-safe response',
  conversation_stage: 'DISCOVERY',
  pending_clarification_question: null,
  missing_required_information: [],
}

describe('chat API boundary', () => {
  it('sends the typed body, bearer, JSON content type, and a UUID idempotency key', async () => {
    const calls: Array<[RequestInfo | URL, RequestInit | undefined]> = []
    const fetchImpl: FetchLike = async (input, init) => {
      calls.push([input, init])
      return new Response(JSON.stringify(response), { status: 200 })
    }
    const client = createChatApiClient({ baseUrl: 'http://localhost:8000', fetchImpl, createKey: () => KEY })

    await expect(client.send('dev-token', { message: 'hello', session_id: SESSION })).resolves.toEqual(response)

    const [url, init] = calls[0]
    expect(String(url)).toBe('http://localhost:8000/api/agent/chat')
    expect(init?.method).toBe('POST')
    expect(init?.credentials).toBe('omit')
    expect(new Headers(init?.headers).get('Authorization')).toBe('Bearer dev-token')
    expect(new Headers(init?.headers).get('Content-Type')).toBe('application/json')
    expect(new Headers(init?.headers).get('Idempotency-Key')).toBe(KEY)
    expect(init?.body).toBe(JSON.stringify({ message: 'hello', session_id: SESSION }))
  })

  it('projects only supported request fields and validates request/response structures', async () => {
    const calls: Array<[RequestInfo | URL, RequestInit | undefined]> = []
    const fetchImpl: FetchLike = async (input, init) => {
      calls.push([input, init])
      return new Response(JSON.stringify(response), { status: 200 })
    }
    const client = createChatApiClient({ baseUrl: 'http://localhost:8000', fetchImpl, createKey: () => KEY })
    await client.send('dev-token', { message: 'hello', session_id: SESSION, user_id: 'never-forward' } as never)
    expect(calls[0][1]?.body).toBe(JSON.stringify({ message: 'hello', session_id: SESSION }))

    expect(() => validateChatRequest({ message: '  ' })).toThrowError(ChatApiError)
    expect(() => validateChatRequest({ message: 'hello', session_id: 'not-a-uuid' })).toThrowError(ChatApiError)
    expect(() => validateChatResponse({ ...response, assistant_message: 4 })).toThrowError(ChatApiError)
    expect(() => validateChatResponse({ ...response, user_id: 'private' })).toThrowError(ChatApiError)
  })

  it('uses generic safe errors for network, HTTP, malformed response, and key failures', async () => {
    const network = createChatApiClient({
      baseUrl: 'http://localhost:8000',
      fetchImpl: async () => { throw new Error('sensitive upstream token detail') },
      createKey: () => KEY,
    })
    await expect(network.send('private-token', { message: 'hello' })).rejects.toThrow('could not reach the API')
    await expect(network.send('private-token', { message: 'hello' })).rejects.not.toThrow('private-token')

    for (const status of [401, 404, 409, 422, 503]) {
      let callCount = 0
      let keyCount = 0
      const http = createChatApiClient({
        baseUrl: 'http://localhost:8000',
        fetchImpl: async () => { callCount += 1; return new Response('private server detail', { status }) },
        createKey: () => { keyCount += 1; return KEY },
      })
      let failure: unknown
      try {
        await http.send('private-token', { message: 'hello' })
      } catch (error) {
        failure = error
      }
      expect(failure).toBeInstanceOf(ChatApiError)
      expect((failure as Error).message).toBe('The chat request could not be completed.')
      expect((failure as Error).message).not.toContain('private-token')
      expect((failure as Error).message).not.toContain('private server detail')
      expect(callCount).toBe(1)
      expect(keyCount).toBe(1)
    }
    const malformed = createChatApiClient({ baseUrl: 'http://localhost:8000', fetchImpl: async () => new Response('{bad', { status: 200 }), createKey: () => KEY })
    await expect(malformed.send('private-token', { message: 'hello' })).rejects.toThrow('unexpected response')
    const badKeyFetch = vi.fn(async (_input: RequestInfo | URL, _init?: RequestInit) => new Response('', { status: 200 }))
    const badKey = createChatApiClient({ baseUrl: 'http://localhost:8000', fetchImpl: badKeyFetch, createKey: () => 'bad' })
    await expect(badKey.send('private-token', { message: 'hello' })).rejects.toThrow(ChatApiError)
    expect(badKeyFetch).not.toHaveBeenCalled()
  })
})
