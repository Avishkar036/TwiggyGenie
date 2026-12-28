import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { ChatComposer } from './components/ChatComposer'
import { ChatMessage } from './components/ChatMessage'
import { ChatModeSelector } from './components/ChatModeSelector'
import { RestaurantDiscovery } from './components/RestaurantDiscovery'
import { LiveCartPanel } from './components/LiveCartPanel'
import { ToolActivityPanel } from './components/ToolActivityPanel'
import { Header } from './components/Header'
import { Sidebar } from './components/Sidebar'
import { WelcomeScreen } from './components/WelcomeScreen'
import { createChatApiClient, ChatApiError, type PendingChatTurn } from './services/chatApi'
import { createDemoReply } from './services/demoReply'
import type { ChatEntry, ChatMode } from './types/chat'
import type { ChatResponse } from './services/chatApi'
import type { ChatToolEvent } from './services/chatApi'
import type { DevelopmentIdentity } from './components/DevelopmentAuthPanel'
import './App.css'

const DEMO_DELAY_MS = 650
const API_BASE_URL = import.meta.env.VITE_API_BASE_URL ?? 'http://localhost:8000'

function liveErrorMessage(error: unknown): string {
  if (!(error instanceof ChatApiError)) return 'The live chat request failed. No successful response was received.'
  switch (error.code) {
    case 'unauthorized':
      return 'Demo access expired or was rejected. This identity cannot continue its live session. Sign in again from Demo access.'
    case 'not_found':
      return 'This conversation session is unavailable and was not recreated. Start a new chat only if you want a separate session.'
    case 'conflict':
      return 'This turn conflicts with a request that may be in progress or unresolved. It was not automatically retried.'
    case 'unprocessable':
      return 'The live chat request was invalid. The server did not provide details here.'
    case 'service_unavailable':
      return 'The service is temporarily unavailable. You may explicitly retry this same turn.'
    case 'network':
      return 'The network request did not complete. You may explicitly retry this same turn.'
    default:
      return error.message
  }
}

function appendAssistantOnce(messages: ChatEntry[], turnKey: string, response: ChatResponse): ChatEntry[] {
  if (messages.some((message) => message.role === 'assistant' && message.turnKey === turnKey)) return messages
  let content = response.assistant_message
  const clarification = response.pending_clarification_question?.trim()
  if (clarification && !content.includes(clarification)) content = `${content}\n\n${clarification}`
  return [...messages, { id: crypto.randomUUID(), role: 'assistant', content, turnKey, source: 'live' }]
}

function App() {
  const [mode, setMode] = useState<ChatMode>('demo')
  const [demoMessages, setDemoMessages] = useState<ChatEntry[]>([])
  const [liveMessages, setLiveMessages] = useState<ChatEntry[]>([])
  const [liveIdentity, setLiveIdentity] = useState<DevelopmentIdentity | null>(null)
  const [liveSessionId, setLiveSessionId] = useState<string | null>(null)
  const [demoLoading, setDemoLoading] = useState(false)
  const [liveLoading, setLiveLoading] = useState(false)
  const [liveError, setLiveError] = useState('')
  const [requiresNewIdentity, setRequiresNewIdentity] = useState(false)
  const [retryTurn, setRetryTurn] = useState<PendingChatTurn | null>(null)
  const [retryAllowed, setRetryAllowed] = useState(false)
  const [liveToolEvents, setLiveToolEvents] = useState<ChatToolEvent[]>([])
  const [cartRefreshKey, setCartRefreshKey] = useState(0)
  const listEndRef = useRef<HTMLDivElement>(null)
  const textareaRef = useRef<HTMLTextAreaElement>(null)
  const sendingRef = useRef(false)
  const liveBlockedRef = useRef(false)
  const wasLoadingRef = useRef(false)
  const completedTurnKeys = useRef(new Set<string>())
  const chatApi = useMemo(() => createChatApiClient({ baseUrl: API_BASE_URL }), [])

  const isLoading = demoLoading || liveLoading
  const isIdentityValid = liveIdentity !== null
  const messages = mode === 'demo' ? demoMessages : liveMessages

  useEffect(() => {
    listEndRef.current?.scrollIntoView({ behavior: 'smooth', block: 'end' })
  }, [messages, isLoading, liveError])

  useEffect(() => {
    if (wasLoadingRef.current && !isLoading) textareaRef.current?.focus()
    wasLoadingRef.current = isLoading
  }, [isLoading])

  const changeIdentity = useCallback((identity: DevelopmentIdentity | null) => {
    liveBlockedRef.current = false
    setLiveIdentity(identity)
    setLiveMessages([])
    setLiveSessionId(null)
    setRetryTurn(null)
    setRetryAllowed(false)
    setRequiresNewIdentity(false)
    setLiveToolEvents([])
    completedTurnKeys.current.clear()
    setLiveError(identity ? '' : 'Live mode needs an authenticated demo session. Sign in from Demo access.')
  }, [])
  const expireLiveIdentity = useCallback(() => changeIdentity(null), [changeIdentity])

  useEffect(() => {
    if (!liveIdentity || isLoading) return
    const timeout = window.setTimeout(() => changeIdentity(null), Math.max(0, liveIdentity.expiresAt - Date.now()))
    return () => window.clearTimeout(timeout)
  }, [changeIdentity, isLoading, liveIdentity])

  const runLiveTurn = useCallback(async (turn: PendingChatTurn, token: string) => {
    if (sendingRef.current) return
    sendingRef.current = true
    setLiveLoading(true)
    setLiveError('')
    setRetryAllowed(false)
    try {
      const result = await chatApi.sendTurn(token, turn)
      setLiveSessionId(result.session_id)
      if (!completedTurnKeys.current.has(turn.idempotencyKey)) {
        completedTurnKeys.current.add(turn.idempotencyKey)
        setLiveMessages((current) => appendAssistantOnce(current, turn.idempotencyKey, result))
        setLiveToolEvents((current) => [...current, ...result.tool_events].slice(-32))
      }
      liveBlockedRef.current = false
      setRetryTurn(null)
    } catch (error) {
      liveBlockedRef.current = true
      const unauthorized = error instanceof ChatApiError && error.code === 'unauthorized'
      if (unauthorized) {
        // A rejected token must not remain available for a later send or identity switch.
        setLiveIdentity(null)
        setLiveSessionId(null)
        setRetryTurn(null)
        setRetryAllowed(false)
        setRequiresNewIdentity(true)
      } else {
        // Keep the original immutable request and key until an explicit same-key retry
        // or an explicit local New chat action resolves this blocked conversation.
        setRetryTurn(turn)
        setRetryAllowed(error instanceof ChatApiError && error.canRetrySameTurn)
      }
      setLiveError(liveErrorMessage(error))
    } finally {
      sendingRef.current = false
      setLiveLoading(false)
      // Reconcile server cart state after both success and an ambiguous chat
      // failure. This is a read only GET and never repeats the chat mutation.
      setCartRefreshKey((current) => current + 1)
    }
  }, [chatApi])

  const sendMessage = useCallback((rawMessage: string) => {
    const message = rawMessage.trim()
    if (!message || sendingRef.current) return
    if (mode === 'live' && liveBlockedRef.current) return

    if (mode === 'demo') {
      sendingRef.current = true
      setDemoMessages((current) => [...current, { id: crypto.randomUUID(), role: 'user', content: message }])
      setDemoLoading(true)
      window.setTimeout(() => {
        setDemoMessages((current) => [...current, { id: crypto.randomUUID(), role: 'assistant', content: createDemoReply(message), source: 'demo' }])
        setDemoLoading(false)
        sendingRef.current = false
      }, DEMO_DELAY_MS)
      return
    }

    if (!liveIdentity || liveIdentity.expiresAt <= Date.now()) {
      setLiveError('Demo access is missing or expired. Sign in from Demo access.')
      return
    }

    const request = liveSessionId ? { message, session_id: liveSessionId } : { message }
    let turn: PendingChatTurn
    try {
      turn = chatApi.createTurn(request)
    } catch (error) {
      setLiveError(liveErrorMessage(error))
      return
    }
    setLiveMessages((current) => [...current, { id: crypto.randomUUID(), role: 'user', content: message, turnKey: turn.idempotencyKey }])
    setRetryTurn(turn)
    void runLiveTurn(turn, liveIdentity.token)
  }, [chatApi, liveIdentity, liveSessionId, mode, runLiveTurn])

  const startNewChat = () => {
    if (sendingRef.current) return
    if (mode === 'demo') {
      setDemoMessages([])
    } else {
      setLiveMessages([])
      setLiveSessionId(null)
      setRetryTurn(null)
      setRetryAllowed(false)
      setLiveToolEvents([])
      liveBlockedRef.current = requiresNewIdentity
      setLiveError(requiresNewIdentity ? 'Sign in with a fresh restricted demo session before sending again.' : '')
      completedTurnKeys.current.clear()
    }
    textareaRef.current?.focus()
  }

  const retrySameTurn = () => {
    if (sendingRef.current || !retryAllowed || !retryTurn || !liveIdentity || liveIdentity.expiresAt <= Date.now() || mode !== 'live') return
    void runLiveTurn(retryTurn, liveIdentity.token)
  }

  const selectMode = (nextMode: ChatMode) => {
    if (sendingRef.current) return
    setMode(nextMode)
    if (nextMode === 'live' && !isIdentityValid) {
      setLiveError('Sign in to Demo access before sending in Live mode.')
    } else if (nextMode === 'live' && retryTurn) {
      // A failed turn remains blocked until the same-turn retry or a deliberate New chat.
      setLiveError(liveError || 'Resolve the previous live turn before continuing.')
    }
  }

  const inputDisabled = isLoading || (mode === 'live' && (!isIdentityValid || retryTurn !== null || requiresNewIdentity))

  return (
    <div className="app-shell">
      <Sidebar onNewChat={startNewChat} disabled={isLoading} />

      <main className="workspace" id="main" tabIndex={-1}>
        <Header onNewChat={startNewChat} disabled={isLoading} identity={liveIdentity} onIdentityChange={changeIdentity} />

        <section className={`chat-page${mode === 'live' ? ' chat-page--live' : ''}`} aria-label="Twiggy Genie chat">
          <div className="chat-main">
          <div className="chat-heading">
            <div>
              <p className="eyebrow">YOUR FOOD COMPANION</p>
              <h1>What sounds good today?</h1>
              <p className="chat-heading__copy">Tell Twiggy what you’re craving and we’ll figure out the next step together.</p>
            </div>
            <div className="chat-heading__tools">
              <span className="demo-badge"><span aria-hidden="true" /> {mode === 'demo' ? 'Demo mode' : 'Live API mode'}</span>
              <ChatModeSelector mode={mode} disabled={isLoading} onChange={selectMode} />
            </div>
          </div>

          <div className={`chat-card${messages.length ? ' chat-card--active' : ''}`}>
            <div className="message-history" role="log" aria-live="polite" aria-relevant="additions text">
              {!messages.length ? (
                <WelcomeScreen mode={mode} onPromptSelect={sendMessage} />
              ) : (
                <div className="message-list">
                  {messages.map((message) => <ChatMessage key={message.id} message={message} />)}
                  {isLoading && (
                    <div className="loading-row" role="status" aria-label={mode === 'live' ? 'Waiting for the live chat service' : 'Twiggy is preparing a demo response'}>
                      <div className="assistant-avatar" aria-hidden="true">t.</div>
                      <div className="loading-bubble">
                        <span className="loading-bubble__label">{mode === 'live' ? 'Waiting for the API' : 'Demo response incoming'}</span>
                        <span className="typing-dots" aria-hidden="true"><i /><i /><i /></span>
                      </div>
                    </div>
                  )}
                  <div ref={listEndRef} />
                </div>
              )}
            </div>

            {mode === 'live' && liveError && (
              <div className="live-error" role="alert" aria-live="assertive">
                <div className="live-error__copy">
                  <p>{liveError}</p>
                  {(retryTurn || requiresNewIdentity) && (
                    <p className="live-error__warning">Starting a new chat clears only this browser's conversation. It does not cancel or undo the previous backend turn or any Commerce side effects.</p>
                  )}
                </div>
                <div className="live-error__actions">
                  {retryAllowed && retryTurn && isIdentityValid && (
                    <button type="button" onClick={retrySameTurn} disabled={isLoading}>Retry same turn</button>
                  )}
                  {(retryTurn || requiresNewIdentity) && (
                    <button type="button" onClick={startNewChat} disabled={isLoading}>Start new chat</button>
                  )}
                </div>
              </div>
            )}

            <div className="composer-wrap">
              <ChatComposer disabled={inputDisabled} onSend={sendMessage} textareaRef={textareaRef} />
              <p className="composer-note">
                {mode === 'demo' ? (
                  <><span aria-hidden="true">✦</span> Demo only — no live restaurants or orders are connected.</>
                ) : !isIdentityValid ? (
                  'Sign in with restricted Demo access before sending a live turn.'
                ) : requiresNewIdentity ? (
                  'Sign in with a fresh restricted demo session before sending again.'
                ) : retryTurn ? (
                  'Resolve the previous turn with its same-key retry or start a new chat.'
                ) : (
                  'Live mode uses authenticated Commerce data. Order placement still requires explicit customer confirmation.'
                )}
              </p>
            </div>
          </div>
          <RestaurantDiscovery mode={mode} />
          </div>
          {mode === 'live' && (
            <div className="live-side-panel">
              {liveIdentity ? (
                <LiveCartPanel
                  key={liveIdentity.token}
                  token={liveIdentity.token}
                  refreshKey={cartRefreshKey}
                  onAuthExpired={expireLiveIdentity}
                />
              ) : (
                <aside className="live-cart live-cart--signed-out" aria-labelledby="live-cart-title">
                  <p className="live-cart__eyebrow">AUTHENTICATED COMMERCE DATA</p>
                  <h2 id="live-cart-title">Live cart</h2>
                  <p>Sign in with restricted Demo access to view an authenticated cart.</p>
                </aside>
              )}
              <ToolActivityPanel events={liveToolEvents} />
            </div>
          )}
        </section>
      </main>
    </div>
  )
}

export default App
