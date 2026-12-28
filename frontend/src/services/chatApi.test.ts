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
  tool_events: [],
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
    const legacyResponse = { ...response }
    delete (legacyResponse as Partial<typeof legacyResponse>).tool_events
    expect(validateChatResponse(legacyResponse).tool_events).toEqual([])
    expect(() => validateChatResponse({ ...response, tool_events: [{ tool_name: 'cancel_order', state: 'succeeded', arguments: 'private' }] })).toThrowError(ChatApiError)
    expect(() => validateChatResponse({ ...response, tool_events: [{ tool_name: 'unknown-tool', state: 'succeeded' }] })).toThrowError(ChatApiError)
  })

  it('uses safe status-specific errors without automatic retries', async () => {
    let networkCalls = 0
    let networkKeys = 0
    const network = createChatApiClient({
      baseUrl: 'http://localhost:8000',
      fetchImpl: async () => { networkCalls += 1; throw new Error('sensitive upstream token detail') },
      createKey: () => { networkKeys += 1; return KEY },
    })
    const networkTurn = network.createTurn({ message: 'hello' })
    let networkFailure: unknown
    try { await network.sendTurn('private-token', networkTurn) } catch (error) { networkFailure = error }
    expect(networkFailure).toBeInstanceOf(ChatApiError)
    expect((networkFailure as ChatApiError).code).toBe('network')
    expect((networkFailure as ChatApiError).canRetrySameTurn).toBe(true)
    expect((networkFailure as Error).message).toContain('could not reach the API')
    expect((networkFailure as Error).message).not.toContain('private-token')
    expect(networkCalls).toBe(1)
    expect(networkKeys).toBe(1)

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
      const expected = status === 401 ? 'unauthorized' : status === 404 ? 'not_found' : status === 409 ? 'conflict' : status === 422 ? 'unprocessable' : 'service_unavailable'
      expect((failure as ChatApiError).code).toBe(expected)
      expect((failure as ChatApiError).canRetrySameTurn).toBe(status === 503)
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

  it('creates immutable one-key turns and can resend the exact same payload explicitly', async () => {
    const calls: RequestInit[] = []
    const client = createChatApiClient({
      baseUrl: 'http://localhost:8000',
      createKey: () => KEY,
      fetchImpl: async (_input, init) => {
        calls.push(init ?? {})
        return new Response(JSON.stringify(response), { status: 200 })
      },
    })
    const turn = client.createTurn({ message: 'same words', session_id: SESSION })
    expect(Object.isFrozen(turn)).toBe(true)
    expect(Object.isFrozen(turn.request)).toBe(true)
    await client.sendTurn('token', turn)
    await client.sendTurn('token', turn)
    expect(calls).toHaveLength(2)
    for (const call of calls) {
      expect(new Headers(call.headers).get('Idempotency-Key')).toBe(KEY)
      expect(call.body).toBe(JSON.stringify({ message: 'same words', session_id: SESSION }))
    }
  })
})
