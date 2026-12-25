import { formatInrPaise, priceToPaise, subtotalPaise } from '../utils/demoCartPricing'
import type { DemoCartState } from '../types/demoCart'
import type { DemoDishFixture, DemoRestaurantFixture } from '../types/restaurant'
import type { RefObject } from 'react'

interface DemoCartPanelProps {
  cart: DemoCartState | null
  restaurant?: DemoRestaurantFixture
  dishes: readonly DemoDishFixture[]
  onIncrease: (dishId: string) => void
  onDecrease: (dishId: string) => void
  onRemove: (dishId: string) => void
  onClear: (origin: HTMLButtonElement) => void
  headingRef: RefObject<HTMLHeadingElement | null>
  disabled: boolean
}

export function DemoCartPanel({ cart, restaurant, dishes, onIncrease, onDecrease, onRemove, onClear, headingRef, disabled }: DemoCartPanelProps) {
  const cartDishes = cart?.lines.map((line) => ({
    line,
    dish: dishes.find((item) => item.id === line.dishId),
  })) ?? []
  const subtotal = cart ? subtotalPaise(cart.lines, dishes, cart.restaurantId) : 0n

  return (
    <aside className="demo-cart" aria-labelledby="demo-cart-heading">
      <p className="demo-cart__eyebrow">DEMO - ILLUSTRATIVE ONLY</p>
      <h2 id="demo-cart-heading" ref={headingRef} tabIndex={-1}>Demo cart</h2>
      <p className="demo-cart__disclaimer">This in-memory cart is fictional. It is not saved, sent to Commerce, or available for checkout.</p>

      {cartDishes.length === 0 ? (
        <div className="demo-cart__empty" role="status">
          <p>Your demo cart is empty.</p>
          <span>Add a fictional dish from a Demo menu to see it here.</span>
        </div>
      ) : (
        <>
          {restaurant && <p className="demo-cart__restaurant">Restaurant: {restaurant.name}</p>}
          <ul className="demo-cart__lines">
            {cartDishes.map(({ line, dish }) => {
              if (!dish) return null
              return (
                <li className="demo-cart__line" key={line.dishId}>
                  <div className="demo-cart__item-copy">
                    <strong>{dish.name}</strong>
                    <span>Fictional unit price: {formatInrPaise(priceToPaise(dish.price))}</span>
                  </div>
                  <div className="demo-cart__controls" aria-label={`Quantity controls for ${dish.name}`}>
                    <button type="button" aria-label={`Decrease ${dish.name} quantity`} disabled={disabled || line.quantity <= 1} onClick={() => onDecrease(dish.id)}>-</button>
                    <output aria-label={`${dish.name} quantity`} aria-live="polite">{line.quantity}</output>
                    <button type="button" aria-label={`Increase ${dish.name} quantity`} disabled={disabled || line.quantity >= Number.MAX_SAFE_INTEGER} onClick={() => onIncrease(dish.id)}>+</button>
                    <button className="demo-cart__remove" type="button" disabled={disabled} aria-label={`Remove ${dish.name} from demo cart`} onClick={() => onRemove(dish.id)}>Remove</button>
                  </div>
                </li>
              )
            })}
          </ul>
          <p className="demo-cart__subtotal" aria-live="polite">DEMO subtotal: {formatInrPaise(subtotal)}</p>
          <button className="demo-cart__clear" type="button" disabled={disabled} onClick={(event) => onClear(event.currentTarget)}>Clear demo cart</button>
        </>
      )}
    </aside>
  )
}
