import { BrandMark } from './BrandMark'
import { DevelopmentAuthPanel, type DevelopmentIdentity } from './DevelopmentAuthPanel'

interface HeaderProps {
  onNewChat: () => void
  disabled: boolean
  identity: DevelopmentIdentity | null
  onIdentityChange: (identity: DevelopmentIdentity | null) => void
}

export function Header({ onNewChat, disabled, identity, onIdentityChange }: HeaderProps) {
  return (
    <header className="topbar">
      <a className="brand-lockup brand-lockup--mobile" href="#main" aria-label="Twiggy Genie home">
        <BrandMark />
        <span>Twiggy <b>Genie</b></span>
      </a>
      <div className="topbar__right">
        <DevelopmentAuthPanel identity={identity} onIdentityChange={onIdentityChange} disabled={disabled} />
        <span className="topbar__privacy"><span aria-hidden="true">◌</span> Your kitchen, your call</span>
        <button className="topbar__new-chat" type="button" onClick={onNewChat} disabled={disabled}>
          <span aria-hidden="true">＋</span> New chat
        </button>
      </div>
    </header>
  )
}
