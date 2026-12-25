import type { DemoDishFixture } from '../types/restaurant'
import type { DemoCartLine } from '../types/demoCart'

/** Parse a fixture decimal directly to integer paise without floating point. */
export function priceToPaise(price: string): bigint {
  const match = /^(\d+)(?:\.(\d{1,2}))?$/.exec(price)
  if (!match) throw new RangeError('Demo price must be a non-negative decimal with at most two fractional digits')
  const wholePaise = BigInt(match[1]) * 100n
  const fractionalPaise = BigInt((match[2] ?? '').padEnd(2, '0') || '0')
  return wholePaise + fractionalPaise
}

export function subtotalPaise(
  lines: readonly DemoCartLine[],
  dishes: readonly DemoDishFixture[],
  restaurantId: string,
): bigint {
  return lines.reduce((subtotal, line) => {
    const dish = dishes.find((item) => item.id === line.dishId)
    if (!dish || dish.demoRestaurantId !== restaurantId || !Number.isSafeInteger(line.quantity) || line.quantity < 1) {
      throw new RangeError('Demo cart line is invalid')
    }
    return subtotal + priceToPaise(dish.price) * BigInt(line.quantity)
  }, 0n)
}

export function formatInrPaise(paise: bigint): string {
  if (paise < 0n) throw new RangeError('Demo subtotal cannot be negative')
  const rupees = paise / 100n
  const remainder = String(paise % 100n).padStart(2, '0')
  return `INR ${rupees}.${remainder}`
}
