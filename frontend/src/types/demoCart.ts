export interface DemoCartLine {
  dishId: string
  quantity: number
}

export interface DemoCartState {
  restaurantId: string
  lines: DemoCartLine[]
}
