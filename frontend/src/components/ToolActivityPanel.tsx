import type { ChatToolEvent } from '../services/chatApi'

interface ToolActivityPanelProps {
  events: readonly ChatToolEvent[]
}

const labels: Record<ChatToolEvent['tool_name'], string> = {
  search_restaurants: 'Search restaurants',
  get_menu: 'Get menu',
  add_to_cart: 'Add to cart',
  view_cart: 'View cart',
  preview_order: 'Preview order',
  place_order: 'Place order',
  track_order: 'Track order',
  cancel_order: 'Cancel order',
}

export function ToolActivityPanel({ events }: ToolActivityPanelProps) {
  return (
    <details className="tool-activity">
      <summary>Tool activity <span>{events.length} verified event{events.length === 1 ? '' : 's'}</span></summary>
      {events.length ? (
        <ol aria-label="Verified MCP tool activity">
          {events.map((event, index) => (
            <li key={`${event.tool_name}-${index}`}>
              <span>{labels[event.tool_name]}</span>
              <span className={`tool-activity__state tool-activity__state--${event.state}`}>{event.state}</span>
            </li>
          ))}
        </ol>
      ) : <p>No completed tool events in this Live conversation yet.</p>}
    </details>
  )
}
