// @vitest-environment jsdom
import { act } from 'react'
import { createRoot, type Root } from 'react-dom/client'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { RestaurantDiscovery } from './RestaurantDiscovery'

Object.assign(globalThis, { IS_REACT_ACT_ENVIRONMENT: true })

describe('restaurant discovery', () => {
  let container: HTMLDivElement
  let root: Root
  let fetchMock: ReturnType<typeof vi.fn>

  beforeEach(() => {
    container = document.createElement('div')
    document.body.append(container)
    root = createRoot(container)
    fetchMock = vi.fn()
    vi.stubGlobal('fetch', fetchMock)
  })

  afterEach(() => {
    act(() => root.unmount())
    container.remove()
    vi.unstubAllGlobals()
  })

  const render = async (mode: 'demo' | 'live', liveState?: 'unavailable' | 'loading' | 'error') => act(async () => {
    root.render(<RestaurantDiscovery mode={mode} liveState={liveState} />)
  })
  const openPanel = async () => act(async () => {
    const summary = container.querySelector('summary')
    if (summary && summary.parentElement instanceof HTMLDetailsElement) summary.parentElement.open = true
  })
  const input = (label: string) => Array.from(container.querySelectorAll('label')).find((item) => item.textContent?.includes(label))?.querySelector('input') ?? null
  const select = (label: string) => Array.from(container.querySelectorAll('label')).find((item) => item.textContent?.includes(label))?.querySelector('select') ?? null
  const setInput = async (element: HTMLInputElement | HTMLSelectElement, value: string) => act(async () => {
    const setter = Object.getOwnPropertyDescriptor(Object.getPrototypeOf(element), 'value')?.set
    setter?.call(element, value)
    element.dispatchEvent(new Event(element instanceof HTMLInputElement ? 'input' : 'change', { bubbles: true }))
  })

  it('renders clearly labeled fictional demo cards and optional sample ratings', async () => {
    await render('demo')
    await openPanel()

    expect(container.textContent).toContain('DEMO FIXTURES - FICTIONAL RESTAURANTS')
    expect(container.textContent).toContain('Sample names and ratings are fictional UI data')
    expect(container.querySelectorAll('.restaurant-card')).toHaveLength(4)
    expect(container.textContent).toContain('Juniper Moon Kitchen')
    expect(container.textContent).toContain('Sample rating: 4.7 / 5')
    expect(container.textContent).toContain('Little Saffron Garden')
    expect(fetchMock).not.toHaveBeenCalled()
  })

  it('filters demo cards by text, city, and cuisine', async () => {
    await render('demo')
    await openPanel()

    const search = input('Search demo restaurants')
    const city = select('Filter by city')
    const cuisine = select('Filter by cuisine')
    expect(search).not.toBeNull()
    expect(city).not.toBeNull()
    expect(cuisine).not.toBeNull()

    await setInput(search!, 'noodles')
    expect(container.querySelectorAll('.restaurant-card')).toHaveLength(1)
    expect(container.textContent).toContain('Paper Lantern Noodles')

    await setInput(search!, '')
    await setInput(city!, 'Pune')
    await setInput(cuisine!, 'Fictional comfort food')
    expect(container.querySelectorAll('.restaurant-card')).toHaveLength(1)
    expect(container.textContent).toContain('Cloudberry Tiffin Club')
    expect(container.textContent).not.toContain('Juniper Moon Kitchen')
    expect(fetchMock).not.toHaveBeenCalled()
  })

  it('shows a useful empty state and clears filters', async () => {
    await render('demo')
    await openPanel()
    await setInput(input('Search demo restaurants')!, 'not in this fixture')

    expect(container.querySelectorAll('.restaurant-card')).toHaveLength(0)
    expect(container.textContent).toContain('No demo restaurants match those filters')
    const clear = Array.from(container.querySelectorAll('button')).find((button) => button.textContent === 'Clear filters')
    await act(async () => clear?.click())
    expect(container.querySelectorAll('.restaurant-card')).toHaveLength(4)
  })

  it('uses semantic responsive grid/card structure and makes no backend request', async () => {
    await render('demo')
    await openPanel()
    expect(container.querySelector('details.restaurant-browser[open]')).not.toBeNull()
    expect(container.querySelector('.restaurant-grid')).not.toBeNull()
    expect(container.querySelectorAll('article.restaurant-card')).toHaveLength(4)
    expect(fetchMock).not.toHaveBeenCalled()
  })

  it('opens only the selected fictional restaurant menu with dish details and prices', async () => {
    await render('demo')
    await openPanel()
    const action = container.querySelector<HTMLButtonElement>('[aria-label="View fictional menu for Paper Lantern Noodles"]')
    await act(async () => action?.click())

    expect(container.textContent).toContain('DEMO MENU - FICTIONAL DISHES AND PRICES')
    expect(container.textContent).toContain('Paper Lantern Noodles')
    expect(container.textContent).toContain('Fictional noodle bowls - fictional demo menu')
    expect(container.textContent).toContain('Lantern Sesame Noodles')
    expect(container.textContent).toContain('A fictional noodle bowl with sesame and crisp vegetables.')
    expect(container.textContent).toContain('Fictional price: INR 260.00')
    expect(container.textContent).toContain('Vegetarian')
    expect(container.textContent).toContain('Non-vegetarian')
    expect(container.textContent).not.toContain('Moonlit Coconut Curry')
    expect(container.textContent).not.toContain('Saffron Garden Thali')
    expect(container.querySelectorAll('.restaurant-dish')).toHaveLength(2)
    expect(document.activeElement?.textContent).toContain('Paper Lantern Noodles')
    expect(fetchMock).not.toHaveBeenCalled()
  })

  it('filters fictional dishes by category', async () => {
    await render('demo')
    await openPanel()
    await act(async () => container.querySelector<HTMLButtonElement>('[aria-label="View fictional menu for Juniper Moon Kitchen"]')?.click())
    await setInput(select('Filter menu by category')!, 'Desserts')

    expect(container.querySelectorAll('.restaurant-dish')).toHaveLength(1)
    expect(container.textContent).toContain('Citrus Cloud Pudding')
    expect(container.textContent).not.toContain('Moonlit Coconut Curry')
  })

  it('shows a clear empty-menu state and returns to discovery with focus', async () => {
    await render('demo')
    await openPanel()
    await act(async () => container.querySelector<HTMLButtonElement>('[aria-label="View fictional menu for Cloudberry Tiffin Club"]')?.click())

    expect(container.textContent).toContain('No fictional menu items yet')
    expect(container.textContent).toContain('No live menu request was made')
    const back = Array.from(container.querySelectorAll('button')).find((button) => button.textContent === 'Back to restaurants')
    await act(async () => back?.click())
    expect(container.querySelectorAll('.restaurant-card')).toHaveLength(4)
    expect(document.activeElement?.textContent).toContain('Restaurant discovery')
    expect(fetchMock).not.toHaveBeenCalled()
  })

  it('never presents fictional cards in Live mode and shows an honest unavailable state', async () => {
    await render('live')
    await openPanel()

    expect(container.textContent).toContain('Live restaurant discovery is not connected yet')
    expect(container.querySelectorAll('.restaurant-card')).toHaveLength(0)
    expect(container.textContent).not.toContain('Juniper Moon Kitchen')
    expect(container.textContent).not.toContain('DEMO MENU')
    expect(container.querySelectorAll('.restaurant-view-menu')).toHaveLength(0)
    expect(fetchMock).not.toHaveBeenCalled()
  })

  it('does not retain an open fictional menu after switching to Live and back', async () => {
    await render('demo')
    await openPanel()
    await act(async () => container.querySelector<HTMLButtonElement>('[aria-label="View fictional menu for Juniper Moon Kitchen"]')?.click())
    expect(container.textContent).toContain('Moonlit Coconut Curry')

    await render('live')
    expect(container.textContent).toContain('Live restaurant discovery is not connected yet')
    expect(container.textContent).not.toContain('Moonlit Coconut Curry')
    await render('demo')
    expect(container.textContent).not.toContain('Moonlit Coconut Curry')
    expect(container.querySelectorAll('.restaurant-card')).toHaveLength(4)
    expect(fetchMock).not.toHaveBeenCalled()
  })

  it('exposes accessible loading and error states for future Live integration', async () => {
    await render('live', 'loading')
    await openPanel()
    expect(container.querySelector('[role="status"]')?.textContent).toContain('Loading restaurant results')
    expect(container.querySelectorAll('.restaurant-card')).toHaveLength(0)

    await render('live', 'error')
    await openPanel()
    expect(container.querySelector('[role="alert"]')?.textContent).toContain('could not be loaded')
    expect(container.querySelectorAll('.restaurant-card')).toHaveLength(0)
    expect(fetchMock).not.toHaveBeenCalled()
  })
})
