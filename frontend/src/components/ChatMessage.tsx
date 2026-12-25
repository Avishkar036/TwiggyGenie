import type { ChatEntry } from '../types/chat'

interface ChatMessageProps {
  message: ChatEntry
}

export function ChatMessage({ message }: ChatMessageProps) {
  const isAssistant = message.role === 'assistant'

  return (
    <article className={`message message--${message.role}`} aria-label={isAssistant ? 'Assistant message' : 'Your message'}>
      {isAssistant && <div className="assistant-avatar" aria-hidden="true">t.</div>}
      <div className="message__content">
        {isAssistant && <span className="message__author">Twiggy <span>· {message.source === 'live' ? 'LIVE' : 'DEMO'}</span></span>}
        <p>{message.content}</p>
      </div>
    </article>
  )
}
