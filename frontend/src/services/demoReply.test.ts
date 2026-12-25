import { describe, expect, it } from 'vitest'
import { createDemoReply, DEMO_LABEL } from './demoReply'

describe('createDemoReply', () => {
  it('returns the same clearly-labeled demo reply for the same pizza prompt', () => {
    const first = createDemoReply('Find pizza in Pune')

    expect(first).toBe(createDemoReply('Find pizza in Pune'))
    expect(first).toContain(DEMO_LABEL)
    expect(first).toContain('no live restaurant data was searched')
  })

  it('does not claim vegetarian menu results exist', () => {
    const reply = createDemoReply('Show vegetarian options')

    expect(reply).toContain('Demo response:')
    expect(reply).toContain('no live restaurant data was searched')
    expect(reply).not.toMatch(/found|available near you/i)
  })

  it('uses a safe fallback for arbitrary prompts', () => {
    const reply = createDemoReply('Something spicy')

    expect(reply).toContain('future backend connection')
    expect(reply).toContain('no live restaurant data was searched')
  })
})
