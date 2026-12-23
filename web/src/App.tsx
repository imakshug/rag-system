import { useCallback, useEffect, useRef, useState } from 'react'
import type { FormEvent, KeyboardEvent } from 'react'
import { About } from './About'
import { ApiError, MAX_QUESTION_CHARS, ask, health, search } from './api'
import type { AskResponse, SearchHit } from './api'
import { Answer, SearchResults } from './Results'
import { DocumentPanel } from './Upload'
import type { ActiveDocument } from './Upload'

const REPO = 'https://github.com/imakshug/rag-system'
const POLL_MS = 2_000
const WARMUP_EXPECTED_S = 90
const WARMUP_LIMIT_MS = 180_000

// From evals/questions.jsonl and evals/unanswerable.jsonl; the last one shows a refusal.
const EXAMPLES = [
  'How do I put a variable piece of the URL into my function?',
  'Can I let any website call my API by using a wildcard?',
  'Which extra package do I need to accept uploaded files?',
  "How do I turn on FastAPI's built-in rate limiter?",
]

const DOC_KEY = 'rag.document'
const EXPIRED = 'Your uploaded document has expired or was deleted. Questions now go to the FastAPI docs.'

function loadDocument(): ActiveDocument | null {
  try {
    const raw = sessionStorage.getItem(DOC_KEY)
    const doc: unknown = raw ? JSON.parse(raw) : null
    if (doc && typeof doc === 'object' && 'id' in doc && 'filename' in doc && 'chunks' in doc) {
      return doc as ActiveDocument
    }
  } catch {
    // Corrupt or blocked storage: start with the FastAPI docs.
  }
  return null
}

function saveDocument(doc: ActiveDocument | null) {
  try {
    if (doc) sessionStorage.setItem(DOC_KEY, JSON.stringify(doc))
    else sessionStorage.removeItem(DOC_KEY)
  } catch {
    // Storage blocked: the document stays active until the page is reloaded.
  }
}

type Mode = 'ask' | 'search'

type Server = { state: 'warming'; since: number } | { state: 'ready' } | { state: 'down'; message: string }

type View =
  | { kind: 'idle' }
  | { kind: 'queued'; mode: Mode; q: string }
  | { kind: 'loading'; mode: Mode; q: string; since: number }
  | { kind: 'answer'; data: AskResponse }
  | { kind: 'results'; hits: SearchHit[] }
  | { kind: 'error'; mode: Mode; q: string; error: ApiError }

function useElapsed(since: number | null): number {
  const [now, setNow] = useState(Date.now)
  useEffect(() => {
    if (since === null) return
    const timer = setInterval(() => setNow(Date.now()), 250)
    return () => clearInterval(timer)
  }, [since])
  return since === null ? 0 : Math.max(0, Math.floor((now - since) / 1000))
}

function useServer(onReady: () => void): [Server, () => void] {
  const [server, setServer] = useState<Server>(() => ({ state: 'warming', since: Date.now() }))
  useEffect(() => {
    if (server.state !== 'warming') return
    let live = true
    void (async () => {
      while (live) {
        try {
          await health()
          if (!live) return
          setServer({ state: 'ready' })
          onReady()
          return
        } catch (err) {
          if (Date.now() - server.since > WARMUP_LIMIT_MS) {
            const why = err instanceof Error ? err.message : String(err)
            if (live) setServer({ state: 'down', message: why })
            return
          }
          await new Promise((r) => setTimeout(r, POLL_MS))
        }
      }
    })()
    return () => {
      live = false
    }
  }, [server, onReady])
  const retry = useCallback(() => setServer({ state: 'warming', since: Date.now() }), [])
  return [server, retry]
}

function ServerStatus({ server, retry }: { server: Server; retry: () => void }) {
  const elapsed = useElapsed(server.state === 'warming' ? server.since : null)
  if (server.state === 'ready') return null
  if (server.state === 'down') {
    return (
      <div className="banner error">
        <p>The server did not start. {server.message}</p>
        <button type="button" onClick={retry}>
          Try again
        </button>
      </div>
    )
  }
  const pct = Math.min(95, Math.round((elapsed / WARMUP_EXPECTED_S) * 100))
  return (
    <div className="banner warming">
      <p>
        Warming up the server (first visit can take about a minute). <span className="tabular">{elapsed} s</span>
      </p>
      <progress max={100} value={pct} aria-label="Server start-up progress">
        {pct}%
      </progress>
      <p className="small">You can type a question now; it runs as soon as the server is ready.</p>
    </div>
  )
}

function Loading({ mode, since, source }: { mode: Mode; since: number; source: string }) {
  const elapsed = useElapsed(since)
  return (
    <div className="loading">
      <span className="spinner" aria-hidden="true" />
      <p>
        {mode === 'ask' ? `Searching ${source} and writing an answer` : `Searching ${source}`}{' '}
        <span className="tabular">{elapsed} s</span>
      </p>
      {elapsed >= 20 && (
        <p className="small">
          Still working. If the server went idle it is waking up again, which can take about a minute.
        </p>
      )}
    </div>
  )
}

function statusText(server: Server, view: View): string {
  if (view.kind === 'loading') return view.mode === 'ask' ? 'Writing an answer.' : 'Searching.'
  if (view.kind === 'queued') return 'Question queued until the server is ready.'
  if (view.kind === 'answer') {
    return view.data.found ? `Answer ready, ${view.data.citations.length} sources.` : 'Not in the docs.'
  }
  if (view.kind === 'results') return `${view.hits.length} passages found.`
  if (view.kind === 'error') return view.error.message
  if (server.state === 'ready') return 'Server ready.'
  return server.state === 'warming' ? 'Warming up the server.' : 'The server did not start.'
}

export default function App() {
  const [question, setQuestion] = useState('')
  const [mode, setMode] = useState<Mode>('ask')
  const [view, setView] = useState<View>({ kind: 'idle' })
  const [doc, setDoc] = useState<ActiveDocument | null>(loadDocument)
  const latest = useRef(0) // ignores answers to questions that were replaced
  const queued = useRef<{ mode: Mode; q: string } | null>(null) // asked while warming up

  const chooseDocument = useCallback((next: ActiveDocument | null) => {
    saveDocument(next)
    setDoc(next)
    setView({ kind: 'idle' })
  }, [])

  const run = useCallback(
    async (m: Mode, q: string) => {
      const id = ++latest.current
      const docId = doc?.id
      setView({ kind: 'loading', mode: m, q, since: Date.now() })
      let next: View
      try {
        next =
          m === 'ask'
            ? { kind: 'answer', data: await ask(q, docId) }
            : { kind: 'results', hits: await search(q, docId) }
      } catch (err) {
        let error = err instanceof ApiError ? err : new ApiError(0, `Unexpected error: ${String(err)}`)
        if (docId && error.status === 404) {
          saveDocument(null)
          setDoc(null)
          error = new ApiError(404, EXPIRED)
        }
        next = { kind: 'error', mode: m, q, error }
      }
      if (id === latest.current) setView(next)
    },
    [doc],
  )

  const runQueued = useCallback(() => {
    const job = queued.current
    queued.current = null
    if (job) void run(job.mode, job.q)
  }, [run])
  const [server, retryServer] = useServer(runQueued)

  function submit(m: Mode, text: string) {
    const q = text.trim()
    if (!q) return
    if (server.state === 'warming') {
      queued.current = { mode: m, q }
      setView({ kind: 'queued', mode: m, q })
    } else void run(m, q)
  }

  function onSubmit(e: FormEvent) {
    e.preventDefault()
    submit(mode, question)
  }

  function onKeyDown(e: KeyboardEvent<HTMLTextAreaElement>) {
    if (e.key === 'Enter' && !e.shiftKey && !e.nativeEvent.isComposing) {
      e.preventDefault()
      submit(mode, question)
    }
  }

  function pickExample(q: string) {
    setQuestion(q)
    submit(mode, q)
  }

  const busy = view.kind === 'loading'
  const empty = question.trim() === ''
  const source = doc ? doc.filename : 'the docs'

  return (
    <div className="page">
      <header className="masthead">
        <h1>FastAPI docs assistant</h1>
        <p className="lede">
          Answers questions from the FastAPI documentation with cited sources, and says so when the docs do not
          cover it.
        </p>
        <nav aria-label="Project links">
          <a href={REPO}>Source on GitHub</a>
          <a href={`${REPO}/blob/main/docs/architecture.html`}>Architecture</a>
        </nav>
      </header>

      <main className="layout">
        <div className="primary">
          <ServerStatus server={server} retry={retryServer} />

          <DocumentPanel
            active={doc}
            onUploaded={chooseDocument}
            onClear={() => chooseDocument(null)}
            disabled={server.state !== 'ready' || busy}
          />

          <form className="ask" onSubmit={onSubmit}>
            <fieldset className="modes">
              <legend className="visually-hidden">Mode</legend>
              <label>
                <input type="radio" name="mode" checked={mode === 'ask'} onChange={() => setMode('ask')} />
                Answer with sources
              </label>
              <label>
                <input type="radio" name="mode" checked={mode === 'search'} onChange={() => setMode('search')} />
                Search passages only
              </label>
            </fieldset>

            <label htmlFor="question" className="field-label">
              {doc ? `Your question about ${doc.filename}` : 'Your question about FastAPI'}
            </label>
            <textarea
              id="question"
              rows={3}
              value={question}
              maxLength={MAX_QUESTION_CHARS}
              onChange={(e) => setQuestion(e.target.value)}
              onKeyDown={onKeyDown}
              aria-describedby="question-help question-count"
              placeholder="How do I declare a query parameter with a default value?"
            />
            <div className="form-row">
              <p id="question-help" className="small">
                Enter to send, Shift+Enter for a new line.
              </p>
              <p id="question-count" className="small tabular">
                {question.length} / {MAX_QUESTION_CHARS}
              </p>
              <button type="submit" disabled={empty || busy}>
                {mode === 'ask' ? 'Ask' : 'Search'}
              </button>
            </div>
            <p className="privacy small">
              In answer mode your question is sent to OpenRouter, a third-party model provider. Do not include
              personal information. Search mode stays on this server.
            </p>
          </form>

          {!doc && (
            <section className="examples" aria-labelledby="examples-title">
              <h2 id="examples-title">Try an example</h2>
              <ul>
                {EXAMPLES.map((q) => (
                  <li key={q}>
                    <button type="button" className="chip" onClick={() => pickExample(q)} disabled={busy}>
                      {q}
                    </button>
                  </li>
                ))}
              </ul>
            </section>
          )}

          <p className="visually-hidden" role="status" aria-live="polite">
            {statusText(server, view)}
          </p>

          <section className="output" aria-label="Result" aria-busy={busy}>
            {view.kind === 'idle' && doc && (
              <p className="empty">
                Ask a question about {doc.filename}. Answers come only from that document, with sources. If it does
                not cover the question, it says so.
              </p>
            )}
            {view.kind === 'idle' && !doc && (
              <p className="empty">
                Ask a question about FastAPI, or pick an example. Answers come only from the FastAPI docs, with
                sources. If the docs do not cover it, it says so.
              </p>
            )}
            {view.kind === 'queued' && (
              <p className="empty">
                Queued: &ldquo;{view.q}&rdquo;. It runs as soon as the server is ready.
              </p>
            )}
            {view.kind === 'loading' && <Loading mode={view.mode} since={view.since} source={source} />}
            {view.kind === 'answer' && <Answer data={view.data} />}
            {view.kind === 'results' && <SearchResults hits={view.hits} />}
            {view.kind === 'error' && (
              <div className="banner error">
                <p>{view.error.message}</p>
                <div className="actions">
                  <button type="button" onClick={() => void run(view.mode, view.q)}>
                    Try again
                  </button>
                  {view.mode === 'ask' && (
                    <button type="button" className="secondary" onClick={() => void run('search', view.q)}>
                      Search {source} instead
                    </button>
                  )}
                </div>
              </div>
            )}
          </section>
        </div>

        <About />
      </main>
    </div>
  )
}
