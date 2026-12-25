import { BrandMark } from './BrandMark'

interface SidebarProps {
  onNewChat: () => void
  disabled: boolean
}

export function Sidebar({ onNewChat, disabled }: SidebarProps) {
  return (
    <aside className="sidebar" aria-label="Main navigation">
      <a className="brand-lockup" href="#main" aria-label="Twiggy Genie home">
        <BrandMark />
        <span>Twiggy <b>Genie</b></span>
      </a>

      <button className="new-chat-button" type="button" onClick={onNewChat} disabled={disabled}>
        <span className="new-chat-button__icon" aria-hidden="true">＋</span>
        Start a new chat
      </button>

      <div className="sidebar__section">
        <p className="sidebar__label">YOUR SPACE</p>
        <a className="nav-link nav-link--active" href="#main" aria-current="page">
          <span className="nav-link__icon" aria-hidden="true">◉</span>
          Food assistant
        </a>
        <span className="nav-link nav-link--disabled" aria-disabled="true">
          <span className="nav-link__icon" aria-hidden="true">◷</span>
          Recent chats <small>SOON</small>
        </span>
      </div>

      <div className="sidebar__spacer" />

      <div className="sidebar-card">
        <div className="sidebar-card__icon" aria-hidden="true">✦</div>
        <p className="sidebar-card__title">A little more you</p>
        <p className="sidebar-card__copy">Your taste, your pace. Start with a craving and we’ll go from there.</p>
      </div>

      <div className="sidebar__footer">
        <span className="status-dot" aria-hidden="true" />
        Frontend demo <span className="sidebar__footer-tag">PHASE 6A.1</span>
      </div>
    </aside>
  )
}
