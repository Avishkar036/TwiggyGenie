import { useMemo, useState } from 'react'
import type { ChatMode } from '../types/chat'
import { DEMO_RESTAURANTS } from '../data/demoRestaurants'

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

export function RestaurantDiscovery({ mode, liveState = 'unavailable' }: RestaurantDiscoveryProps) {
  const [search, setSearch] = useState('')
  const [city, setCity] = useState('')
  const [cuisine, setCuisine] = useState('')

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
      </section>
    </details>
  )
}
