import type { FormEvent, KeyboardEvent, RefObject } from 'react'

interface ChatComposerProps {
  disabled: boolean
  onSend: (message: string) => void
  textareaRef: RefObject<HTMLTextAreaElement | null>
}

export function ChatComposer({ disabled, onSend, textareaRef }: ChatComposerProps) {
  const fieldRef = textareaRef

  const submit = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault()
    const input = fieldRef.current
    if (!input || disabled || !input.value.trim()) return
    onSend(input.value)
    input.value = ''
    input.style.height = 'auto'
  }

  const handleKeyDown = (event: KeyboardEvent<HTMLTextAreaElement>) => {
    if (event.key === 'Enter' && !event.shiftKey && !event.nativeEvent.isComposing) {
      event.preventDefault()
      event.currentTarget.form?.requestSubmit()
    }
  }

  const handleInput = (event: FormEvent<HTMLTextAreaElement>) => {
    const input = event.currentTarget
    input.style.height = 'auto'
    input.style.height = `${Math.min(input.scrollHeight, 144)}px`
  }

  return (
    <form className="composer" onSubmit={submit} aria-label="Send a chat message">
      <label className="sr-only" htmlFor="chat-message">Message Twiggy Genie</label>
      <textarea
        id="chat-message"
        ref={fieldRef}
        rows={1}
        maxLength={20000}
        placeholder="Tell us what you’re craving..."
        onKeyDown={handleKeyDown}
        onInput={handleInput}
        disabled={disabled}
        aria-describedby="composer-shortcut"
      />
      <div className="composer__bottom">
        <span id="composer-shortcut" className="composer__hint">
          <kbd>Enter</kbd> to send <span aria-hidden="true">·</span> <kbd>Shift</kbd> + <kbd>Enter</kbd> for a new line
        </span>
        <button className="send-button" type="submit" disabled={disabled} aria-label="Send message">
          <span>{disabled ? 'Thinking' : 'Send'}</span>
          <svg viewBox="0 0 20 20" aria-hidden="true"><path d="M3 10h13M10 4l6 6-6 6" /></svg>
        </button>
      </div>
    </form>
  )
}
