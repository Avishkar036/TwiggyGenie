import { useCallback, useEffect, useRef, useState } from 'react'
import { createLiveCartApi, LiveCartApiError } from '../services/liveCartApi'
import type { LiveCartSnapshot } from '../types/liveCart'

interface LiveCartPanelProps {
  token: string
  refreshKey: number
  onAuthExpired: () => void
}

const API_BASE_URL = import.meta.env.VITE_API_BASE_URL ?? 'http://localhost:8000'
const MAX_QUANTITY = 2_147_483_647

function errorText(error: unknown): string {
  if (!(error instanceof LiveCartApiError)) return 'The Live cart could not be updated.'
  if (error.status === 404) return 'That cart item is no longer available. The cart was refreshed.'
  if (error.status === 409) return 'The cart changed elsewhere. The latest cart is shown; no mutation was retried.'
  if (error.status === 422) return 'That quantity is outside the supported range.'
  if (error.status === 503) return 'The cart service is temporarily unavailable.'
  return 'The Live cart request failed. The latest cart state was refreshed when possible.'
}

export function LiveCartPanel({ token, refreshKey, onAuthExpired }: LiveCartPanelProps) {
  const [cart, setCart] = useState<LiveCartSnapshot | null>(null)
  const [loading, setLoading] = useState(true)
  const [pendingItem, setPendingItem] = useState<string | null>(null)
  const [error, setError] = useState('')
  const sequence = useRef(0)
  const pending = useRef(false)
  const api = useRef(createLiveCartApi(API_BASE_URL)).current

  const refresh = useCallback(async () => {
    const requestId = ++sequence.current
    try {
      const current = await api.get(token)
      if (requestId === sequence.current) {
        setCart(current)
        setError('')
      }
    } catch (cause) {
      if (requestId === sequence.current) {
        if (cause instanceof LiveCartApiError && cause.unauthorized) onAuthExpired()
        else setError('The authenticated Live cart could not be loaded. Use Refresh to try again.')
      }
    } finally {
      if (requestId === sequence.current) setLoading(false)
    }
  }, [api, onAuthExpired, token])

  useEffect(() => {
    void refresh()
    return () => { sequence.current += 1 }
  }, [refresh, refreshKey])

  const mutate = async (itemId: string, operation: () => Promise<void>) => {
    if (pending.current) return
    pending.current = true
    setPendingItem(itemId)
    setError('')
    try {
      await operation()
      await refresh()
    } catch (cause) {
      if (cause instanceof LiveCartApiError && cause.unauthorized) {
        onAuthExpired()
      } else {
        setError(errorText(cause))
        // A failed response may follow a committed request. Reconcile with a
        // read-only request; never automatically repeat the mutation.
        await refresh()
        setError(errorText(cause))
      }
    } finally {
      pending.current = false
      setPendingItem(null)
    }
  }

  return (
    <aside className="live-cart" aria-labelledby="live-cart-title">
      <div className="live-cart__header">
        <div>
          <p className="live-cart__eyebrow">AUTHENTICATED COMMERCE DATA</p>
          <h2 id="live-cart-title">Live cart</h2>
        </div>
        <button className="live-cart__refresh" type="button" onClick={() => { setLoading(true); void refresh() }} disabled={loading || pendingItem !== null}>
          Refresh
        </button>
      </div>
      {loading && !cart ? <p className="live-cart__state" role="status">Loading your cart…</p> : null}
      {error && <p className="live-cart__error" role="alert">{error}</p>}
      {cart && cart.items.length === 0 ? (
        <p className="live-cart__state" role="status">Your Live cart is empty.</p>
      ) : null}
      {cart && cart.items.length > 0 && (
        <>
          {cart.restaurant_name && <p className="live-cart__restaurant">{cart.restaurant_name}</p>}
          <ul className="live-cart__items">
            {cart.items.map((item) => (
              <li className="live-cart__item" key={item.id}>
                <div className="live-cart__item-title">
                  <strong>{item.dish_name}</strong>
                  <span>{item.veg_type === 'veg' ? 'Vegetarian' : item.veg_type === 'egg' ? 'Contains egg' : 'Non-vegetarian'}
                    {item.jain_friendly ? ' · Jain-friendly' : ''}</span>
                </div>
                <p className="live-cart__price">₹{item.unit_price} each · Line total ₹{item.line_total}</p>
                {(item.allergens.length > 0 || item.spice_level === 0) && (
                  <p className="live-cart__warning">
                    {item.allergens.length > 0 ? `Allergens: ${item.allergens.join(', ')}.` : ''}
                    {item.spice_level === 0 ? ' Spice level is unknown.' : ''}
                  </p>
                )}
                <div className="live-cart__controls" aria-label={`Controls for ${item.dish_name}`}>
                  <button type="button" aria-label={`Decrease ${item.dish_name} quantity`} disabled={pendingItem !== null || loading || item.quantity <= 1} onClick={() => void mutate(item.id, () => api.setQuantity(token, item.id, item.quantity - 1))}>−</button>
                  <output aria-label={`${item.dish_name} quantity`} aria-live="polite">{item.quantity}</output>
                  <button type="button" aria-label={`Increase ${item.dish_name} quantity`} disabled={pendingItem !== null || loading || item.quantity >= MAX_QUANTITY} onClick={() => void mutate(item.id, () => api.setQuantity(token, item.id, item.quantity + 1))}>+</button>
                  <button className="live-cart__remove" type="button" aria-label={`Remove ${item.dish_name} from cart`} disabled={pendingItem !== null || loading} onClick={() => void mutate(item.id, () => api.remove(token, item.id))}>Remove</button>
                </div>
              </li>
            ))}
          </ul>
          {cart.validation_warnings.map((warning) => (
            <p className="live-cart__warning" key={`${warning.code}-${warning.dish_id}`}>{warning.message} ({warning.dish_name})</p>
          ))}
          <p className="live-cart__subtotal">Subtotal <strong>₹{cart.subtotal}</strong></p>
          <p className="live-cart__note">This panel shows the authenticated cart. It does not place an order.</p>
        </>
      )}
      {pendingItem && <p className="live-cart__pending" role="status">Updating cart…</p>}
    </aside>
  )
}
