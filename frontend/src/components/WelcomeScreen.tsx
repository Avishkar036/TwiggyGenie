import type { ChatMode, SuggestedPrompt } from '../types/chat'

const SUGGESTIONS: SuggestedPrompt[] = [
  {
    title: 'Find pizza in Pune',
    prompt: 'Find pizza in Pune',
    description: 'A little cheesy, a lot lovely',
    icon: 'pin',
  },
  {
    title: 'Show vegetarian options',
    prompt: 'Show vegetarian options',
    description: 'Explore something plant-forward',
    icon: 'leaf',
  },
  {
    title: 'Explore restaurants',
    prompt: 'Explore restaurants',
    description: 'Let’s see what sounds good',
    icon: 'sparkle',
  },
]

interface WelcomeScreenProps {
  mode: ChatMode
  onPromptSelect: (prompt: string) => void
}

function SuggestionIcon({ kind }: { kind: SuggestedPrompt['icon'] }) {
  if (kind === 'pin') {
    return <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M19 10c0 5-7 11-7 11S5 15 5 10a7 7 0 1 1 14 0Z" /><circle cx="12" cy="10" r="2.25" /></svg>
  }
  if (kind === 'leaf') {
    return <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M20.5 3.5C12 3 5 6.5 5 13a5.5 5.5 0 0 0 5.5 5.5c6.5 0 10-7 10-15Z" /><path d="M3.5 21c3-5.5 6.5-8.5 12-11" /></svg>
  }
  return <svg viewBox="0 0 24 24" aria-hidden="true"><path d="m12 2 1.9 6.1L20 10l-6.1 1.9L12 18l-1.9-6.1L4 10l6.1-1.9L12 2Z" /><path d="m19 15 .8 2.2L22 18l-2.2.8L19 21l-.8-2.2L16 18l2.2-.8L19 15Z" /></svg>
}

export function WelcomeScreen({ mode, onPromptSelect }: WelcomeScreenProps) {
  return (
    <div className="welcome-screen">
      <div className="welcome-art" aria-hidden="true">
        <div className="welcome-art__sun" />
        <div className="welcome-art__steam welcome-art__steam--one" />
        <div className="welcome-art__steam welcome-art__steam--two" />
        <div className="welcome-art__bowl"><span /><span /><span /></div>
        <div className="welcome-art__plate" />
        <span className="welcome-art__spark welcome-art__spark--one">✦</span>
        <span className="welcome-art__spark welcome-art__spark--two">✳</span>
      </div>

      <div className="welcome-copy">
        <p className="welcome-copy__hello">A warm hello,</p>
        <h2>Your next good meal<br />starts with a thought.</h2>
        <p className="welcome-copy__sub">Craving something? Tell us about it. We’re all ears (and appetite).</p>
      </div>

      <div className="suggestions" aria-label="Suggested prompts">
        {SUGGESTIONS.map((suggestion) => (
          <button
            className="suggestion-card"
            type="button"
            key={suggestion.prompt}
            onClick={() => onPromptSelect(suggestion.prompt)}
          >
            <span className={`suggestion-card__icon suggestion-card__icon--${suggestion.icon}`}>
              <SuggestionIcon kind={suggestion.icon} />
            </span>
            <span className="suggestion-card__text">
              <strong>{suggestion.title}</strong>
              <small>{suggestion.description}</small>
            </span>
            <span className="suggestion-card__arrow" aria-hidden="true">↗</span>
          </button>
        ))}
      </div>

      <p className="welcome-disclaimer">
        {mode === 'demo'
          ? 'Demo mode uses scripted responses. It does not search live restaurants or place orders.'
          : 'Live mode connects to the authenticated backend. Restaurant data may be unavailable, and this chat does not place orders.'}
      </p>
    </div>
  )
}
