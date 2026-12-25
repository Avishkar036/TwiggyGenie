import { useEffect, useMemo, useRef, useState } from 'react'
import type { ChatMode } from '../types/chat'
import { DEMO_RESTAURANTS } from '../data/demoRestaurants'
import { DEMO_DISHES } from '../data/demoMenus'
import type { DemoDishFixture, DemoRestaurantFixture } from '../types/restaurant'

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
  headingRef: React.RefObject<HTMLHeadingElement | null>
}

function DemoMenuView({ restaurant, dishes, onBack, headingRef }: DemoMenuViewProps) {
  const [category, setCategory] = useState('')
  const categories = useMemo(() => [...new Set(dishes.map((dish) => dish.category))].sort(), [dishes])
  const filteredDishes = category ? dishes.filter((dish) => dish.category === category) : dishes
  const groupedDishes = categories
    .filter((item) => !category || category === item)
    .map((item) => ({ category: item, dishes: filteredDishes.filter((dish) => dish.category === item) }))

  return (
    <section className="restaurant-menu" aria-labelledby="restaurant-menu-heading">
      <button className="restaurant-back" type="button" onClick={onBack}>Back to restaurants</button>
      <p className="restaurant-menu-demo-label">DEMO MENU - FICTIONAL DISHES AND PRICES</p>
      <h2 id="restaurant-menu-heading" className="restaurant-menu__title" ref={headingRef} tabIndex={-1}>
        {restaurant.name}
      </h2>
      <p className="restaurant-menu__cuisine">{restaurant.cuisine} - fictional demo menu</p>
      <p className="restaurant-menu__disclaimer">Dishes, dietary labels, and prices below are fictional examples and are not available for real ordering.</p>

      {dishes.length > 0 && (
        <label className="restaurant-filter restaurant-menu__category-filter">
          <span>Filter menu by category</span>
          <select value={category} onChange={(event) => setCategory(event.target.value)}>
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

function RestaurantDiscoveryView({ mode, liveState = 'unavailable' }: RestaurantDiscoveryProps) {
  const [search, setSearch] = useState('')
  const [city, setCity] = useState('')
  const [cuisine, setCuisine] = useState('')
  const [selectedRestaurantId, setSelectedRestaurantId] = useState<string | null>(null)
  const menuHeadingRef = useRef<HTMLHeadingElement>(null)
  const discoveryHeadingRef = useRef<HTMLHeadingElement>(null)
  const wasInMenu = useRef(false)

  const selectedRestaurant = mode === 'demo'
    ? DEMO_RESTAURANTS.find((restaurant) => restaurant.id === selectedRestaurantId)
    : undefined

  useEffect(() => {
    if (selectedRestaurant) menuHeadingRef.current?.focus()
    else if (wasInMenu.current) discoveryHeadingRef.current?.focus()
    wasInMenu.current = Boolean(selectedRestaurant)
  }, [selectedRestaurant])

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
          </>
        )}
      </section>
    </details>
  )
}

export function RestaurantDiscovery(props: RestaurantDiscoveryProps) {
  return <RestaurantDiscoveryView key={props.mode} {...props} />
}
