import { useCallback, useEffect, useRef, useState } from 'react'
import { ChatComposer } from './components/ChatComposer'
import { ChatMessage } from './components/ChatMessage'
import { Header } from './components/Header'
import { Sidebar } from './components/Sidebar'
import { WelcomeScreen } from './components/WelcomeScreen'
import { createDemoReply } from './services/demoReply'
import type { ChatEntry } from './types/chat'
import './App.css'

const DEMO_DELAY_MS = 650

function App() {
  const [messages, setMessages] = useState<ChatEntry[]>([])
  const [isLoading, setIsLoading] = useState(false)
  const [hasStarted, setHasStarted] = useState(false)
  const listEndRef = useRef<HTMLDivElement>(null)
  const textareaRef = useRef<HTMLTextAreaElement>(null)

  useEffect(() => {
    listEndRef.current?.scrollIntoView({ behavior: 'smooth', block: 'end' })
  }, [messages, isLoading])

  const sendMessage = useCallback((rawMessage: string) => {
    const message = rawMessage.trim()
    if (!message || isLoading) return

    setHasStarted(true)
    setMessages((current) => [
      ...current,
      { id: crypto.randomUUID(), role: 'user', content: message },
    ])
    setIsLoading(true)

    window.setTimeout(() => {
      setMessages((current) => [
        ...current,
        { id: crypto.randomUUID(), role: 'assistant', content: createDemoReply(message) },
      ])
      setIsLoading(false)
      textareaRef.current?.focus()
    }, DEMO_DELAY_MS)
  }, [isLoading])

  const startNewChat = () => {
    if (isLoading) return
    setMessages([])
    setHasStarted(false)
    textareaRef.current?.focus()
  }

  return (
    <div className="app-shell">
      <Sidebar onNewChat={startNewChat} disabled={isLoading} />

      <main className="workspace" id="main" tabIndex={-1}>
        <Header onNewChat={startNewChat} disabled={isLoading} />

        <section className="chat-page" aria-label="Twiggy Genie chat demo">
          <div className="chat-heading">
            <div>
              <p className="eyebrow">YOUR FOOD COMPANION</p>
              <h1>What sounds good today?</h1>
              <p className="chat-heading__copy">
                Tell Twiggy what you’re craving and we’ll figure out the next step together.
              </p>
            </div>
            <span className="demo-badge"><span aria-hidden="true" /> Demo mode</span>
          </div>

          <div className={`chat-card${hasStarted ? ' chat-card--active' : ''}`}>
            <div className="message-history" role="log" aria-live="polite" aria-relevant="additions text">
              {!hasStarted ? (
                <WelcomeScreen onPromptSelect={sendMessage} />
              ) : (
                <div className="message-list">
                  {messages.map((message) => <ChatMessage key={message.id} message={message} />)}
                  {isLoading && (
                    <div className="loading-row" role="status" aria-label="Twiggy is preparing a demo response">
                      <div className="assistant-avatar" aria-hidden="true">t.</div>
                      <div className="loading-bubble">
                        <span className="loading-bubble__label">Demo response incoming</span>
                        <span className="typing-dots" aria-hidden="true"><i /><i /><i /></span>
                      </div>
                    </div>
                  )}
                  <div ref={listEndRef} />
                </div>
              )}
            </div>

            <div className="composer-wrap">
              <ChatComposer
                disabled={isLoading}
                onSend={sendMessage}
                textareaRef={textareaRef}
              />
              <p className="composer-note">
                <span aria-hidden="true">✦</span> Demo only — no live restaurants or orders are connected.
              </p>
            </div>
          </div>
        </section>
      </main>
    </div>
  )
}

export default App
