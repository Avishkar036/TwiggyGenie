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

export type ChatApiErrorCode =
  | 'configuration' | 'invalid_request' | 'network' | 'unauthorized' | 'not_found'
  | 'conflict' | 'unprocessable' | 'service_unavailable' | 'http' | 'invalid_response'

const UUID_PATTERN = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i
const API_MESSAGES: Record<ChatApiErrorCode, string> = {
  configuration: 'The API address is not configured correctly.',
  invalid_request: 'The chat request is invalid.',
  network: 'Twiggy Genie could not reach the API. Try again later.',
  unauthorized: 'Development access expired or was rejected.',
  not_found: 'The conversation session is unavailable.',
  conflict: 'This turn conflicts with a request that is in progress or unresolved.',
  unprocessable: 'The chat request is invalid.',
  service_unavailable: 'The chat service is temporarily unavailable.',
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

  get canRetrySameTurn(): boolean {
    return this.code === 'network' || this.code === 'service_unavailable'
  }
}

export type FetchLike = (input: RequestInfo | URL, init?: RequestInit) => Promise<Response>

export function apiEndpoint(
  baseUrl: string,
  path: '/api/agent/chat' | '/api/eval/token' | '/api/auth/demo-login' | '/api/profile/delivery-location',
): URL {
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

export interface PendingChatTurn {
  readonly idempotencyKey: string
  readonly request: Readonly<ChatRequest>
}

/** Typed API boundary used only by the explicit Live mode. */
export function createChatApiClient({ baseUrl, fetchImpl = fetch, createKey = () => crypto.randomUUID() }: ChatApiClientOptions) {
  const createTurn = (request: ChatRequest): PendingChatTurn => {
    validateChatRequest(request)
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
    return Object.freeze({ idempotencyKey, request: Object.freeze(body) })
  }

  const sendTurn = async (token: string, turn: PendingChatTurn): Promise<ChatResponse> => {
      validateChatRequest(turn.request)
      if (typeof token !== 'string' || token.trim().length === 0 || !UUID_PATTERN.test(turn.idempotencyKey)) {
        throw new ChatApiError('invalid_request')
      }
      const body: ChatRequest = turn.request.session_id === undefined
        ? { message: turn.request.message }
        : { message: turn.request.message, session_id: turn.request.session_id }

      let response: Response
      try {
        response = await fetchImpl(apiEndpoint(baseUrl, '/api/agent/chat'), {
          method: 'POST',
          credentials: 'omit',
          headers: {
            Authorization: `Bearer ${token}`,
            'Content-Type': 'application/json',
            'Idempotency-Key': turn.idempotencyKey,
          },
          body: JSON.stringify(body),
        })
      } catch {
        throw new ChatApiError('network')
      }
      if (!response.ok) {
        const code: ChatApiErrorCode = response.status === 401 ? 'unauthorized'
          : response.status === 404 ? 'not_found'
            : response.status === 409 ? 'conflict'
              : response.status === 422 ? 'unprocessable'
                : response.status === 503 ? 'service_unavailable' : 'http'
        throw new ChatApiError(code)
      }
      try {
        return validateChatResponse(await response.json())
      } catch (error) {
        if (error instanceof ChatApiError) throw error
        throw new ChatApiError('invalid_response')
      }
  }

  return {
    createTurn,
    async send(token: string, request: ChatRequest): Promise<ChatResponse> {
      return sendTurn(token, createTurn(request))
    },
    sendTurn,
  }
}
