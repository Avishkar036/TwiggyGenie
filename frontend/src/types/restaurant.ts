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

/** Exact DishRead fields nested in RestaurantMenuRead from the Commerce API. */
export interface DishRead {
  id: string
  restaurant_id: string
  name: string
  veg_type: 'veg' | 'egg' | 'nonveg'
  jain_friendly: boolean
  spice_level: number
  allergens: string[]
  price: CommerceDecimalJson
  prep_minutes: number
  rating: CommerceDecimalJson
}

/** Exact GET /api/restaurants/{restaurant_id}/menu response shape. */
export interface RestaurantMenuRead {
  restaurant: RestaurantRead
  dishes: DishRead[]
}

/** Deliberately separate local-only fixture shape; sampleRating is not API data. */
export interface DemoRestaurantFixture {
  id: string
  name: string
  cuisine: string
  city: string
  sampleRating?: string
}

/** Fictional menu details. Description and category are not Commerce DishRead fields. */
export interface DemoDishFixture {
  id: string
  demoRestaurantId: string
  name: string
  description: string
  category: string
  veg_type: DishRead['veg_type']
  price: CommerceDecimalJson
  dietaryTags?: readonly string[]
}
