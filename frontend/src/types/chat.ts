export type ChatRole = 'user' | 'assistant'

export interface ChatEntry {
  id: string
  role: ChatRole
  content: string
  turnKey?: string
  source?: ChatMode
}

export type ChatMode = 'demo' | 'live'

export interface SuggestedPrompt {
  title: string
  prompt: string
  description: string
  icon: 'pin' | 'leaf' | 'sparkle'
}
