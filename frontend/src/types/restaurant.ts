/** JSON representation of Python Decimal values emitted by the Commerce API. */
export type CommerceDecimalJson = string

/** Exact fields in backend.app.schemas.RestaurantRead. */
export interface RestaurantRead {
  id: string
  name: string
  city: string
  cuisine: string
  description: string
  lat: CommerceDecimalJson
  lng: CommerceDecimalJson
  rating: CommerceDecimalJson
  open_hours: string
  is_open: boolean
  price_band: number
}

/** Exact optional query parameters supported by GET /api/restaurants. */
export interface RestaurantSearchQuery {
  city?: string
  cuisine?: string
  veg_available?: boolean
  min_rating?: CommerceDecimalJson
  skip?: number
  limit?: number
}

/** Deliberately separate local-only fixture shape; sampleRating is not API data. */
export interface DemoRestaurantFixture {
  id: string
  name: string
  cuisine: string
  city: string
  sampleRating?: string
}
