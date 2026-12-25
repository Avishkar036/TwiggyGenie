export const DEMO_LABEL = 'Demo response'

const DEMO_ONLY_SUFFIX = ' This is demo behavior only; no live restaurant data was searched.'

/** Return a stable, clearly-labeled reply without making any network request. */
export function createDemoReply(prompt: string): string {
  const normalized = prompt.toLocaleLowerCase('en-IN')

  if (normalized.includes('pizza') && normalized.includes('pune')) {
    return `Demo response: I can help you explore a pizza search in Pune.${DEMO_ONLY_SUFFIX}`
  }

  if (normalized.includes('vegetarian') || normalized.includes('vegetarian options')) {
    return `Demo response: I can help you narrow the conversation toward vegetarian options.${DEMO_ONLY_SUFFIX}`
  }

  if (normalized.includes('restaurant') || normalized.includes('explore')) {
    return `Demo response: Tell me a city and what kind of food you have in mind, and we can explore the flow.${DEMO_ONLY_SUFFIX}`
  }

  return `Demo response: I heard “${prompt}”. The chat interface is ready for a future backend connection.${DEMO_ONLY_SUFFIX}`
}
