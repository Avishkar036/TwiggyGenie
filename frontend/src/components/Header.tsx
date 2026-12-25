import { BrandMark } from './BrandMark'

interface HeaderProps {
  onNewChat: () => void
  disabled: boolean
}

export function Header({ onNewChat, disabled }: HeaderProps) {
  return (
    <header className="topbar">
      <a className="brand-lockup brand-lockup--mobile" href="#main" aria-label="Twiggy Genie home">
        <BrandMark />
        <span>Twiggy <b>Genie</b></span>
      </a>
      <div className="topbar__right">
        <span className="topbar__privacy"><span aria-hidden="true">◌</span> Your kitchen, your call</span>
        <button className="topbar__new-chat" type="button" onClick={onNewChat} disabled={disabled}>
          <span aria-hidden="true">＋</span> New chat
        </button>
      </div>
    </header>
  )
}
