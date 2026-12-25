// @vitest-environment jsdom
import { act } from 'react'
import { createRoot, type Root } from 'react-dom/client'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { RestaurantDiscovery } from './RestaurantDiscovery'
import { DEMO_DISHES } from '../data/demoMenus'
import { formatInrPaise, priceToPaise, subtotalPaise } from '../utils/demoCartPricing'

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
  const clickButton = async (name: string) => act(async () => {
    Array.from(container.querySelectorAll('button')).find((item) => item.textContent?.trim() === name)?.click()
  })
  const openMenu = async (restaurantName: string) => act(async () => {
    container.querySelector<HTMLButtonElement>(`[aria-label="View fictional menu for ${restaurantName}"]`)?.click()
  })
  const addDish = async (dishName: string) => act(async () => {
    const dish = Array.from(container.querySelectorAll('article.restaurant-dish')).find((item) => item.textContent?.includes(dishName))
    Array.from(dish?.querySelectorAll('button') ?? []).find((item) => item.textContent?.trim() === 'Add to demo cart')?.click()
  })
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

  it('adds fictional dishes and repeated adds increment the in-memory quantity', async () => {
    await render('demo')
    await openPanel()
    await openMenu('Juniper Moon Kitchen')
    await addDish('Moonlit Coconut Curry')

    expect(container.textContent).toContain('DEMO - ILLUSTRATIVE ONLY')
    expect(container.textContent).toContain('Restaurant: Juniper Moon Kitchen')
    expect(container.textContent).toContain('Fictional unit price: INR 280.00')
    expect(container.textContent).toContain('DEMO subtotal: INR 280.00')
    await addDish('Moonlit Coconut Curry')
    expect(container.querySelector('[aria-label="Moonlit Coconut Curry quantity"]')?.textContent).toBe('2')
    expect(container.textContent).toContain('DEMO subtotal: INR 560.00')
    expect(container.querySelectorAll('.restaurant-dish button')).toHaveLength(3)
    const moonlitDish = Array.from(container.querySelectorAll('article.restaurant-dish')).find((dish) => dish.textContent?.includes('Moonlit Coconut Curry'))
    expect(Array.from(moonlitDish?.querySelectorAll<HTMLButtonElement>('button') ?? []).find((button) => button.textContent?.trim() === 'Add to demo cart')?.disabled).toBe(false)
    await act(async () => {
      for (let index = 0; index < 2; index += 1) {
        Array.from(moonlitDish?.querySelectorAll<HTMLButtonElement>('button') ?? []).find((button) => button.textContent?.trim() === 'Add to demo cart')?.click()
      }
    })
    expect(container.querySelector('[aria-label="Moonlit Coconut Curry quantity"]')?.textContent).toBe('4')
    expect(container.textContent).toContain('DEMO subtotal: INR 1120.00')
    expect(container.textContent).toContain('not saved, sent to Commerce, or available for checkout')
    expect(fetchMock).not.toHaveBeenCalled()
  })

  it('increases and decreases quantity using accessible controls', async () => {
    await render('demo')
    await openPanel()
    await openMenu('Juniper Moon Kitchen')
    await addDish('Moonlit Coconut Curry')
    const increase = container.querySelector<HTMLButtonElement>('[aria-label="Increase Moonlit Coconut Curry quantity"]')
    const decrease = container.querySelector<HTMLButtonElement>('[aria-label="Decrease Moonlit Coconut Curry quantity"]')
    expect(decrease?.disabled).toBe(true)
    await act(async () => increase?.click())
    expect(container.querySelector('[aria-label="Moonlit Coconut Curry quantity"]')?.textContent).toBe('2')
    expect(decrease?.disabled).toBe(false)
    await act(async () => decrease?.click())
    expect(container.querySelector('[aria-label="Moonlit Coconut Curry quantity"]')?.textContent).toBe('1')
    expect(fetchMock).not.toHaveBeenCalled()
  })

  it('removes a dish and returns to the empty-cart state after the last item', async () => {
    await render('demo')
    await openPanel()
    await openMenu('Paper Lantern Noodles')
    await addDish('Lantern Sesame Noodles')
    const remove = container.querySelector<HTMLButtonElement>('[aria-label="Remove Lantern Sesame Noodles from demo cart"]')
    await act(async () => remove?.click())
    expect(container.textContent).toContain('Your demo cart is empty.')
    expect(container.querySelector('.demo-cart__subtotal')).toBeNull()
    expect(document.activeElement?.textContent).toBe('Demo cart')
    expect(fetchMock).not.toHaveBeenCalled()
  })

  it('requires explicit confirmation before clearing the cart', async () => {
    await render('demo')
    await openPanel()
    await openMenu('Juniper Moon Kitchen')
    await addDish('Moonlit Coconut Curry')
    await clickButton('Clear demo cart')
    expect(container.textContent).toContain('Clear the demo cart?')
    expect(container.querySelector('.demo-cart__line')).not.toBeNull()
    expect(document.activeElement?.textContent).toBe('Clear demo cart')
    await clickButton('Keep current cart')
    expect(container.querySelector('.demo-cart__line')).not.toBeNull()
    await clickButton('Clear demo cart')
    expect(container.querySelector('.demo-cart-confirmation')).not.toBeNull()
    await act(async () => Array.from(container.querySelectorAll<HTMLButtonElement>('.demo-cart-confirmation button')).find((button) => button.textContent === 'Clear demo cart')?.click())
    expect(container.textContent).toContain('Your demo cart is empty.')
    expect(document.activeElement?.textContent).toBe('Demo cart')
    expect(fetchMock).not.toHaveBeenCalled()
  })

  it('calculates fixture amounts and subtotals using exact integer paise', () => {
    expect(priceToPaise('280.00')).toBe(28_000n)
    expect(priceToPaise('0.10')).toBe(10n)
    expect(formatInrPaise(35n)).toBe('INR 0.35')
    const tenPaiseDish = { ...DEMO_DISHES[0], price: '0.10' }
    const quarterDish = { ...DEMO_DISHES[1], price: '0.25' }
    expect(subtotalPaise([
      { dishId: tenPaiseDish.id, quantity: 3 },
      { dishId: quarterDish.id, quantity: 2 },
    ], [tenPaiseDish, quarterDish], tenPaiseDish.demoRestaurantId)).toBe(80n)
    expect(() => priceToPaise('-1.00')).toThrow(RangeError)
    expect(() => priceToPaise('0.001')).toThrow(RangeError)
    expect(() => priceToPaise('invalid')).toThrow(RangeError)
    expect(() => subtotalPaise([{ dishId: tenPaiseDish.id, quantity: 0 }], [tenPaiseDish], tenPaiseDish.demoRestaurantId)).toThrow(RangeError)
    expect(() => subtotalPaise([{ dishId: tenPaiseDish.id, quantity: -1 }], [tenPaiseDish], tenPaiseDish.demoRestaurantId)).toThrow(RangeError)
    expect(() => subtotalPaise([{ dishId: tenPaiseDish.id, quantity: Number.MAX_SAFE_INTEGER + 1 }], [tenPaiseDish], tenPaiseDish.demoRestaurantId)).toThrow(RangeError)
    expect(() => subtotalPaise([{ dishId: 'not-a-fixture', quantity: 1 }], [tenPaiseDish], tenPaiseDish.demoRestaurantId)).toThrow(RangeError)
    expect(() => subtotalPaise([{ dishId: DEMO_DISHES[3].id, quantity: 1 }], [tenPaiseDish, DEMO_DISHES[3]], tenPaiseDish.demoRestaurantId)).toThrow(RangeError)
  })

  it('requires confirmation to replace a one-restaurant demo cart', async () => {
    await render('demo')
    await openPanel()
    await openMenu('Juniper Moon Kitchen')
    await addDish('Moonlit Coconut Curry')
    await clickButton('Back to restaurants')
    await openMenu('Paper Lantern Noodles')
    await addDish('Lantern Sesame Noodles')

    expect(container.textContent).toContain('A demo cart can contain one fictional restaurant at a time')
    expect(container.textContent).toContain('Restaurant: Juniper Moon Kitchen')
    expect(container.querySelectorAll('.demo-cart__line')).toHaveLength(1)
    await clickButton('Keep current cart')
    expect(container.textContent).not.toContain('Replace the demo cart?')
    expect(container.textContent).toContain('Restaurant: Juniper Moon Kitchen')
    await addDish('Lantern Sesame Noodles')
    expect(container.textContent).toContain('Replace the demo cart?')
    await clickButton('Replace demo cart')
    expect(container.textContent).toContain('Restaurant: Paper Lantern Noodles')
    expect(container.textContent).toContain('Lantern Sesame Noodles')
    expect(container.textContent).not.toContain('Moonlit Coconut Curry')
    expect(fetchMock).not.toHaveBeenCalled()
  })

  it('coalesces rapid cart actions and keeps a pending replacement confirmation authoritative', async () => {
    await render('demo')
    await openPanel()
    await openMenu('Juniper Moon Kitchen')
    await addDish('Moonlit Coconut Curry')
    await clickButton('Back to restaurants')
    await openMenu('Paper Lantern Noodles')
    const addOtherRestaurant = Array.from(container.querySelectorAll<HTMLButtonElement>('.restaurant-dish button'))
      .find((button) => button.textContent?.trim() === 'Add to demo cart')
    await act(async () => { addOtherRestaurant?.click(); addOtherRestaurant?.click() })

    expect(container.textContent).toContain('Replace the demo cart?')
    expect(container.textContent).toContain('Restaurant: Juniper Moon Kitchen')
    expect(container.querySelectorAll('.demo-cart__line')).toHaveLength(1)
    expect(container.querySelector<HTMLButtonElement>('[aria-label="Increase Moonlit Coconut Curry quantity"]')?.disabled).toBe(true)
    await clickButton('Keep current cart')
    expect(container.textContent).toContain('Restaurant: Juniper Moon Kitchen')
    expect(container.querySelector('.demo-cart__line')?.textContent).not.toContain('Lantern Sesame Noodles')
    expect(fetchMock).not.toHaveBeenCalled()
  })

  it('clears Demo cart state when Live mode is selected and never shows it in Live', async () => {
    await render('demo')
    await openPanel()
    await openMenu('Juniper Moon Kitchen')
    await addDish('Moonlit Coconut Curry')
    expect(container.textContent).toContain('Moonlit Coconut Curry')

    await render('live')
    expect(container.querySelector('.demo-cart')).toBeNull()
    expect(container.textContent).toContain('Live restaurant discovery is not connected yet')
    expect(container.textContent).not.toContain('Moonlit Coconut Curry')
    await render('demo')
    expect(container.textContent).toContain('Your demo cart is empty.')
    expect(fetchMock).not.toHaveBeenCalled()
  })

  it('clears a pending replacement confirmation when switching to Live', async () => {
    await render('demo')
    await openPanel()
    await openMenu('Juniper Moon Kitchen')
    await addDish('Moonlit Coconut Curry')
    await clickButton('Back to restaurants')
    await openMenu('Paper Lantern Noodles')
    await addDish('Lantern Sesame Noodles')
    expect(container.textContent).toContain('Replace the demo cart?')

    await render('live')
    expect(container.querySelector('.demo-cart-confirmation')).toBeNull()
    expect(container.querySelector('.demo-cart')).toBeNull()
    await render('demo')
    expect(container.querySelector('.demo-cart-confirmation')).toBeNull()
    expect(container.textContent).toContain('Your demo cart is empty.')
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
