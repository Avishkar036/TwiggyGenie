export interface LiveCartItem {
  id: string
  dish_id: string
  dish_name: string
  quantity: number
  unit_price: string
  line_total: string
  veg_type: 'veg' | 'egg' | 'nonveg'
  jain_friendly: boolean
  allergens: string[]
  spice_level: number
}

export interface LiveCartWarning {
  dish_id: string
  dish_name: string
  code: 'spice_level_unknown'
  message: string
}

export interface LiveCartSnapshot {
  cart_id: string | null
  restaurant_name: string | null
  items: LiveCartItem[]
  subtotal: string
  validation_warnings: LiveCartWarning[]
}
