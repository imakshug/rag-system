import { Component } from 'react'
import type { ReactNode } from 'react'

function startAgain() {
  try {
    sessionStorage.clear() // the saved chat may be what crashes the page
  } catch {
    // Storage blocked: nothing was saved.
  }
  location.reload()
}

// Without this, any error while drawing the page leaves it blank. React logs the error itself.
export class ErrorBoundary extends Component<{ children: ReactNode }, { failed: boolean }> {
  state = { failed: false }

  static getDerivedStateFromError() {
    return { failed: true }
  }

  render() {
    if (!this.state.failed) return this.props.children
    return (
      <main className="crash">
        <div className="banner error" role="alert">
          <h1>This page stopped working</h1>
          <p>Reload to carry on; your chat is kept. If it happens again, start again with an empty chat.</p>
          <div className="actions">
            <button type="button" onClick={() => location.reload()}>
              Reload
            </button>
            <button type="button" className="link" onClick={startAgain}>
              Start again
            </button>
          </div>
        </div>
      </main>
    )
  }
}
