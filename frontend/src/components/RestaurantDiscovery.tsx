import { useEffect, useMemo, useRef, useState } from 'react'
import type { ChatMode } from '../types/chat'
import { DEMO_RESTAURANTS } from '../data/demoRestaurants'
import { DEMO_DISHES } from '../data/demoMenus'
import type { DemoDishFixture, DemoRestaurantFixture } from '../types/restaurant'
import type { DemoCartState } from '../types/demoCart'
import { DemoCartPanel } from './DemoCartPanel'

export type LiveRestaurantPanelState = 'unavailable' | 'loading' | 'error'

interface RestaurantDiscoveryProps {
  mode: ChatMode
  liveState?: LiveRestaurantPanelState
}

export function RestaurantLoadingState() {
  return <p className="restaurant-state" role="status">Loading restaurant results...</p>
}

export function RestaurantErrorState() {
  return <p className="restaurant-state restaurant-state--error" role="alert">Restaurant results could not be loaded. Please try again later.</p>
}

export function RestaurantUnavailableState() {
  return (
    <p className="restaurant-state" role="status">
      Live restaurant discovery is not connected yet. No fictional demo listings are shown in Live mode.
    </p>
  )
}

interface DemoMenuViewProps {
  restaurant: DemoRestaurantFixture
  dishes: readonly DemoDishFixture[]
  onBack: () => void
  onAdd: (dish: DemoDishFixture, origin: HTMLButtonElement) => void
  actionsDisabled: boolean
  headingRef: React.RefObject<HTMLHeadingElement | null>
}

function DemoMenuView({ restaurant, dishes, onBack, onAdd, actionsDisabled, headingRef }: DemoMenuViewProps) {
  const [category, setCategory] = useState('')
  const categories = useMemo(() => [...new Set(dishes.map((dish) => dish.category))].sort(), [dishes])
  const filteredDishes = category ? dishes.filter((dish) => dish.category === category) : dishes
  const groupedDishes = categories
    .filter((item) => !category || category === item)
    .map((item) => ({ category: item, dishes: filteredDishes.filter((dish) => dish.category === item) }))

  return (
    <section className="restaurant-menu" aria-labelledby="restaurant-menu-heading">
      <button className="restaurant-back" type="button" disabled={actionsDisabled} onClick={onBack}>Back to restaurants</button>
      <p className="restaurant-menu-demo-label">DEMO MENU - FICTIONAL DISHES AND PRICES</p>
      <h2 id="restaurant-menu-heading" className="restaurant-menu__title" ref={headingRef} tabIndex={-1}>
        {restaurant.name}
      </h2>
      <p className="restaurant-menu__cuisine">{restaurant.cuisine} - fictional demo menu</p>
      <p className="restaurant-menu__disclaimer">Dishes, dietary labels, and prices below are fictional examples and are not available for real ordering.</p>

      {dishes.length > 0 && (
        <label className="restaurant-filter restaurant-menu__category-filter">
          <span>Filter menu by category</span>
          <select value={category} disabled={actionsDisabled} onChange={(event) => setCategory(event.target.value)}>
            <option value="">All categories</option>
            {categories.map((item) => <option key={item} value={item}>{item}</option>)}
          </select>
        </label>
      )}

      {dishes.length === 0 ? (
        <div className="restaurant-empty" role="status">
          <h3>No fictional menu items yet</h3>
          <p>This demo restaurant has no sample dishes. No live menu request was made.</p>
        </div>
      ) : filteredDishes.length === 0 ? (
        <div className="restaurant-empty" role="status">
          <h3>No dishes in this category</h3>
          <p>Choose another category to see more fictional examples.</p>
        </div>
      ) : (
        <div className="restaurant-menu__groups">
          {groupedDishes.map((group) => (
            <section className="restaurant-menu__group" key={group.category} aria-label={`${group.category} demo dishes`}>
              <h3>{group.category}</h3>
              <div className="restaurant-menu__dishes">
                {group.dishes.map((dish) => (
                  <article className="restaurant-dish" key={dish.id}>
                    <div className="restaurant-dish__heading">
                      <h4>{dish.name}</h4>
                      <span className={`restaurant-dish__diet restaurant-dish__diet--${dish.veg_type}`}>
                        {dish.veg_type === 'veg' ? 'Vegetarian' : dish.veg_type === 'nonveg' ? 'Non-vegetarian' : 'Contains egg'}
                      </span>
                    </div>
                    <p>{dish.description}</p>
                    <p className="restaurant-dish__price">Fictional price: INR {dish.price}</p>
                    {dish.dietaryTags && dish.dietaryTags.length > 0 && (
                      <ul className="restaurant-dish__tags" aria-label={`Fictional dietary tags for ${dish.name}`}>
                        {dish.dietaryTags.map((tag) => <li key={tag}>{tag}</li>)}
                      </ul>
                    )}
                    <button className="demo-cart__add" type="button" disabled={actionsDisabled} onClick={(event) => onAdd(dish, event.currentTarget)}>
                      Add to demo cart
                    </button>
                  </article>
                ))}
              </div>
            </section>
          ))}
        </div>
      )}
    </section>
  )
}

type CartConfirmation = { kind: 'replace'; dishId: string } | { kind: 'clear' }

function RestaurantDiscoveryView({ mode, liveState = 'unavailable' }: RestaurantDiscoveryProps) {
  const [search, setSearch] = useState('')
  const [city, setCity] = useState('')
  const [cuisine, setCuisine] = useState('')
  const [selectedRestaurantId, setSelectedRestaurantId] = useState<string | null>(null)
  const [demoCart, setDemoCart] = useState<DemoCartState | null>(null)
  const [cartConfirmation, setCartConfirmation] = useState<CartConfirmation | null>(null)
  const demoCartRef = useRef<DemoCartState | null>(null)
  const cartConfirmationRef = useRef<CartConfirmation | null>(null)
  const menuHeadingRef = useRef<HTMLHeadingElement>(null)
  const discoveryHeadingRef = useRef<HTMLHeadingElement>(null)
  const cartHeadingRef = useRef<HTMLHeadingElement>(null)
  const confirmationActionRef = useRef<HTMLButtonElement>(null)
  const returnFocusRef = useRef<HTMLButtonElement | null>(null)
  const wasConfirmingCartAction = useRef(false)
  const wasInMenu = useRef(false)
  const focusCartAfterRemoval = useRef(false)

  const commitDemoCart = (next: DemoCartState | null) => {
    demoCartRef.current = next
    setDemoCart(next)
  }

  const setConfirmation = (next: CartConfirmation | null) => {
    cartConfirmationRef.current = next
    setCartConfirmation(next)
  }

  const selectedRestaurant = mode === 'demo'
    ? DEMO_RESTAURANTS.find((restaurant) => restaurant.id === selectedRestaurantId)
    : undefined

  useEffect(() => {
    if (selectedRestaurant) menuHeadingRef.current?.focus()
    else if (wasInMenu.current) discoveryHeadingRef.current?.focus()
    wasInMenu.current = Boolean(selectedRestaurant)
  }, [selectedRestaurant])

  useEffect(() => {
    if (cartConfirmation) {
      confirmationActionRef.current?.focus()
      wasConfirmingCartAction.current = true
    } else if (wasConfirmingCartAction.current) {
      if (returnFocusRef.current?.isConnected) returnFocusRef.current.focus()
      else cartHeadingRef.current?.focus()
      returnFocusRef.current = null
      wasConfirmingCartAction.current = false
    }
  }, [cartConfirmation])

  useEffect(() => {
    if (focusCartAfterRemoval.current) {
      cartHeadingRef.current?.focus()
      focusCartAfterRemoval.current = false
    }
  }, [demoCart])

  const cities = useMemo(() => [...new Set(DEMO_RESTAURANTS.map((restaurant) => restaurant.city))].sort(), [])
  const cuisines = useMemo(() => [...new Set(DEMO_RESTAURANTS.map((restaurant) => restaurant.cuisine))].sort(), [])
  const filteredRestaurants = useMemo(() => {
    const term = search.trim().toLocaleLowerCase()
    return DEMO_RESTAURANTS.filter((restaurant) => {
      const matchesText = !term || [restaurant.name, restaurant.city, restaurant.cuisine]
        .some((value) => value.toLocaleLowerCase().includes(term))
      return matchesText && (!city || restaurant.city === city) && (!cuisine || restaurant.cuisine === cuisine)
    })
  }, [city, cuisine, search])

  const clearFilters = () => {
    setSearch('')
    setCity('')
    setCuisine('')
  }

  const addDemoDish = (dish: DemoDishFixture, origin: HTMLButtonElement) => {
    if (cartConfirmationRef.current) return
    const current = demoCartRef.current
    if (current && current.restaurantId !== dish.demoRestaurantId) {
      returnFocusRef.current = origin
      setConfirmation({ kind: 'replace', dishId: dish.id })
      return
    }
    if (!current) {
      commitDemoCart({ restaurantId: dish.demoRestaurantId, lines: [{ dishId: dish.id, quantity: 1 }] })
      return
    }
    const existing = current.lines.find((line) => line.dishId === dish.id)
    if (!existing) {
      commitDemoCart({ ...current, lines: [...current.lines, { dishId: dish.id, quantity: 1 }] })
    } else if (existing.quantity < Number.MAX_SAFE_INTEGER) {
      commitDemoCart({
        ...current,
        lines: current.lines.map((line) => line.dishId === dish.id ? { ...line, quantity: line.quantity + 1 } : line),
      })
    }
  }

  const changeQuantity = (dishId: string, delta: -1 | 1) => {
    if (cartConfirmationRef.current) return
    const current = demoCartRef.current
    if (!current) return
    commitDemoCart({
      ...current,
      lines: current.lines.map((line) => line.dishId === dishId
        ? { ...line, quantity: Math.max(1, Math.min(Number.MAX_SAFE_INTEGER, line.quantity + delta)) }
        : line),
    })
  }

  const removeDemoDish = (dishId: string) => {
    if (cartConfirmationRef.current) return
    const current = demoCartRef.current
    if (!current) return
    const lines = current.lines.filter((line) => line.dishId !== dishId)
    focusCartAfterRemoval.current = true
    commitDemoCart(lines.length ? { ...current, lines } : null)
  }

  const confirmCartAction = () => {
    const confirmation = cartConfirmationRef.current
    if (!confirmation) return
    setConfirmation(null)
    if (confirmation.kind === 'clear') {
      commitDemoCart(null)
    } else {
      const dish = DEMO_DISHES.find((item) => item.id === confirmation.dishId)
      if (dish) commitDemoCart({ restaurantId: dish.demoRestaurantId, lines: [{ dishId: dish.id, quantity: 1 }] })
    }
  }

  const requestClearCart = (origin: HTMLButtonElement) => {
    if (!demoCartRef.current || cartConfirmationRef.current) return
    returnFocusRef.current = origin
    setConfirmation({ kind: 'clear' })
  }

  return (
    <details className="restaurant-browser">
      <summary className="restaurant-browser__summary">
        <span>Restaurant discovery</span>
        <span className="restaurant-browser__summary-hint">Browse options</span>
      </summary>
      <section className="restaurant-browser__content" aria-label="Restaurant discovery">
        {mode === 'live' ? (
          liveState === 'loading' ? <RestaurantLoadingState />
            : liveState === 'error' ? <RestaurantErrorState />
              : <RestaurantUnavailableState />
        ) : (
          <>
            {selectedRestaurant ? (
              <DemoMenuView
                restaurant={selectedRestaurant}
                dishes={DEMO_DISHES.filter((dish) => dish.demoRestaurantId === selectedRestaurant.id)}
                onBack={() => setSelectedRestaurantId(null)}
                onAdd={addDemoDish}
                actionsDisabled={Boolean(cartConfirmation)}
                headingRef={menuHeadingRef}
              />
            ) : (
              <>
                <h2 className="restaurant-section-title" ref={discoveryHeadingRef} tabIndex={-1}>Restaurant discovery</h2>
                <p className="restaurant-demo-label">DEMO FIXTURES - FICTIONAL RESTAURANTS</p>
                <p className="restaurant-disclaimer">Sample names and ratings are fictional UI data, not real restaurant listings or reviews.</p>
                <div className="restaurant-filters">
              <label className="restaurant-filter restaurant-filter--search">
                <span>Search demo restaurants</span>
                <input
                  type="search"
                  value={search}
                  onChange={(event) => setSearch(event.target.value)}
                  placeholder="Search by name, city, or cuisine"
                />
              </label>
              <label className="restaurant-filter">
                <span>Filter by city</span>
                <select value={city} onChange={(event) => setCity(event.target.value)}>
                  <option value="">All demo cities</option>
                  {cities.map((option) => <option key={option} value={option}>{option}</option>)}
                </select>
              </label>
              <label className="restaurant-filter">
                <span>Filter by cuisine</span>
                <select value={cuisine} onChange={(event) => setCuisine(event.target.value)}>
                  <option value="">All demo cuisines</option>
                  {cuisines.map((option) => <option key={option} value={option}>{option}</option>)}
                </select>
              </label>
                </div>

                {filteredRestaurants.length ? (
                  <div className="restaurant-grid" aria-label="Fictional demo restaurants">
                    {filteredRestaurants.map((restaurant) => (
                      <article className="restaurant-card" key={restaurant.id}>
                        <div className="restaurant-card__topline">
                          <span className="restaurant-card__icon" aria-hidden="true">*</span>
                          <span className="restaurant-card__demo">DEMO</span>
                        </div>
                        <h3>{restaurant.name}</h3>
                        <p className="restaurant-card__cuisine">{restaurant.cuisine}</p>
                        <p className="restaurant-card__city">{restaurant.city}</p>
                        {restaurant.sampleRating && (
                          <p className="restaurant-card__rating">Sample rating: {restaurant.sampleRating} / 5</p>
                        )}
                        <button
                          className="restaurant-view-menu"
                          type="button"
                          aria-label={`View fictional menu for ${restaurant.name}`}
                          onClick={() => setSelectedRestaurantId(restaurant.id)}
                        >
                          View fictional menu
                        </button>
                      </article>
                    ))}
                  </div>
                ) : (
                  <div className="restaurant-empty" role="status">
                    <h3>No demo restaurants match those filters</h3>
                    <p>Try another search or clear the filters to browse the fictional examples.</p>
                    <button type="button" onClick={clearFilters}>Clear filters</button>
                  </div>
                )}
              </>
            )}
            <DemoCartPanel
              cart={demoCart}
              restaurant={DEMO_RESTAURANTS.find((item) => item.id === demoCart?.restaurantId)}
              dishes={DEMO_DISHES}
              onIncrease={(dishId) => changeQuantity(dishId, 1)}
              onDecrease={(dishId) => changeQuantity(dishId, -1)}
              onRemove={removeDemoDish}
              headingRef={cartHeadingRef}
              disabled={Boolean(cartConfirmation)}
              onClear={requestClearCart}
            />
            {cartConfirmation && (
              <section className="demo-cart-confirmation" role="alert" aria-live="assertive" aria-labelledby="demo-cart-confirmation-title">
                <h3 id="demo-cart-confirmation-title">
                  {cartConfirmation.kind === 'clear' ? 'Clear the demo cart?' : 'Replace the demo cart?'}
                </h3>
                <p>
                  {cartConfirmation.kind === 'clear'
                    ? 'This removes all fictional items from this in-memory demo cart.'
                    : 'A demo cart can contain one fictional restaurant at a time. Replacing it removes the current fictional items.'}
                </p>
                <div className="demo-cart-confirmation__actions">
                  <button type="button" onClick={() => setConfirmation(null)}>Keep current cart</button>
                  <button ref={confirmationActionRef} type="button" onClick={confirmCartAction}>
                    {cartConfirmation.kind === 'clear' ? 'Clear demo cart' : 'Replace demo cart'}
                  </button>
                </div>
              </section>
            )}
          </>
        )}
      </section>
    </details>
  )
}

export function RestaurantDiscovery(props: RestaurantDiscoveryProps) {
  return <RestaurantDiscoveryView key={props.mode} {...props} />
}
