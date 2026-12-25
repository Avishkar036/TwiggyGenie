import type { ChatMode } from '../types/chat'

interface ChatModeSelectorProps {
  mode: ChatMode
  disabled: boolean
  onChange: (mode: ChatMode) => void
}

export function ChatModeSelector({ mode, disabled, onChange }: ChatModeSelectorProps) {
  return (
    <div className="mode-selector" role="group" aria-label="Chat mode">
      <button type="button" aria-pressed={mode === 'demo'} disabled={disabled} onClick={() => onChange('demo')}>Demo</button>
      <button type="button" aria-pressed={mode === 'live'} disabled={disabled} onClick={() => onChange('live')}>Live</button>
    </div>
  )
}
