export interface ChatRequest {
  message: string
  session_id?: string
}

export interface ChatResponse {
  session_id: string
  assistant_message: string
  conversation_stage: string | null
  pending_clarification_question: string | null
  missing_required_information: string[]
}

export type ChatApiErrorCode = 'configuration' | 'invalid_request' | 'network' | 'http' | 'invalid_response'

const UUID_PATTERN = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i
const API_MESSAGES: Record<ChatApiErrorCode, string> = {
  configuration: 'The API address is not configured correctly.',
  invalid_request: 'The chat request is invalid.',
  network: 'Twiggy Genie could not reach the API. Try again later.',
  http: 'The chat request could not be completed.',
  invalid_response: 'The API returned an unexpected response.',
}

export class ChatApiError extends Error {
  readonly code: ChatApiErrorCode

  constructor(code: ChatApiErrorCode) {
    super(API_MESSAGES[code])
    this.name = 'ChatApiError'
    this.code = code
  }
}

export type FetchLike = (input: RequestInfo | URL, init?: RequestInit) => Promise<Response>

export function apiEndpoint(baseUrl: string, path: '/api/agent/chat' | '/api/eval/token'): URL {
  try {
    const base = new URL(baseUrl)
    if (!['http:', 'https:'].includes(base.protocol) || !base.hostname || base.username || base.password || base.search || base.hash || (base.pathname !== '/' && base.pathname !== '')) {
      throw new Error('invalid')
    }
    return new URL(path, base)
  } catch {
    throw new ChatApiError('configuration')
  }
}

export function validateChatRequest(request: ChatRequest): ChatRequest {
  if (!request || typeof request.message !== 'string' || request.message.trim().length === 0 || request.message.length > 20_000) {
    throw new ChatApiError('invalid_request')
  }
  if (request.session_id !== undefined && !UUID_PATTERN.test(request.session_id)) {
    throw new ChatApiError('invalid_request')
  }
  return request
}

export function validateChatResponse(value: unknown): ChatResponse {
  if (!value || typeof value !== 'object' || Array.isArray(value)) throw new ChatApiError('invalid_response')
  const response = value as Record<string, unknown>
  const expectedKeys = [
    'assistant_message', 'conversation_stage', 'missing_required_information',
    'pending_clarification_question', 'session_id',
  ]
  if (Object.keys(response).sort().join('|') !== expectedKeys.sort().join('|') ||
      typeof response.session_id !== 'string' || !UUID_PATTERN.test(response.session_id) ||
      typeof response.assistant_message !== 'string' ||
      !(response.conversation_stage === null || typeof response.conversation_stage === 'string') ||
      !(response.pending_clarification_question === null || typeof response.pending_clarification_question === 'string') ||
      !Array.isArray(response.missing_required_information) ||
      !response.missing_required_information.every((item) => typeof item === 'string')) {
    throw new ChatApiError('invalid_response')
  }
  return response as unknown as ChatResponse
}

export interface ChatApiClientOptions {
  baseUrl: string
  fetchImpl?: FetchLike
  createKey?: () => string
}

/** API-only boundary for a future explicit live-chat mode. The demo composer does not call it. */
export function createChatApiClient({ baseUrl, fetchImpl = fetch, createKey = () => crypto.randomUUID() }: ChatApiClientOptions) {
  return {
    async send(token: string, request: ChatRequest): Promise<ChatResponse> {
      validateChatRequest(request)
      if (typeof token !== 'string' || token.trim().length === 0) throw new ChatApiError('invalid_request')
      let idempotencyKey: string
      try {
        idempotencyKey = createKey()
      } catch {
        throw new ChatApiError('invalid_request')
      }
      if (!UUID_PATTERN.test(idempotencyKey)) throw new ChatApiError('invalid_request')
      const body: ChatRequest = request.session_id === undefined
        ? { message: request.message }
        : { message: request.message, session_id: request.session_id }

      let response: Response
      try {
        response = await fetchImpl(apiEndpoint(baseUrl, '/api/agent/chat'), {
          method: 'POST',
          credentials: 'omit',
          headers: {
            Authorization: `Bearer ${token}`,
            'Content-Type': 'application/json',
            'Idempotency-Key': idempotencyKey,
          },
          body: JSON.stringify(body),
        })
      } catch {
        throw new ChatApiError('network')
      }
      if (!response.ok) throw new ChatApiError('http')
      try {
        return validateChatResponse(await response.json())
      } catch (error) {
        if (error instanceof ChatApiError) throw error
        throw new ChatApiError('invalid_response')
      }
    },
  }
}
