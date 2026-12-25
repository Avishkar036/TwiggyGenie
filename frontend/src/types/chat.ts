export type ChatRole = 'user' | 'assistant'

export interface ChatEntry {
  id: string
  role: ChatRole
  content: string
}

export interface SuggestedPrompt {
  title: string
  prompt: string
  description: string
  icon: 'pin' | 'leaf' | 'sparkle'
}
