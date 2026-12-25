import { useCallback, useEffect, useRef, useState } from 'react'
import type { FormEvent, KeyboardEvent } from 'react'
import {
  ApiError,
  MAX_HISTORY_ANSWER_CHARS,
  MAX_HISTORY_TURNS,
  MAX_QUESTION_CHARS,
  ask,
  fileUrl,
  health,
  search,
} from './api'
import type { AskResponse, SearchHit, Turn } from './api'
import { OverviewPanel } from './Overview'
import { Answer, AnswerText, SearchResults } from './Results'
import { DropZone, Icon, UploadError, UploadProgress } from './Upload'
import { useElapsed } from './useElapsed'
import { useUpload } from './useUpload'
import type { ActiveDocument } from './useUpload'

const REPO = 'https://github.com/imakshug/rag-system'
const POLL_MS = 2_000
const WARMUP_EXPECTED_S = 90
const WARMUP_LIMIT_MS = 180_000

const DOC_KEY = 'rag.document'
const EXPIRED = 'Your document has expired or was deleted. Upload it again.'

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

type Server = { state: 'warming'; since: number } | { state: 'ready'; maxUploadMb?: number } | { state: 'down'; message: string }

type Job = { id: number; mode: Mode; q: string; docId?: string; history: Turn[] }

// One exchange in the chat thread.
type Entry = { id: number; mode: Mode; q: string; docId?: string } & (
  | { kind: 'queued' }
  | { kind: 'loading'; since: number }
  | { kind: 'answer'; data: AskResponse }
  | { kind: 'results'; hits: SearchHit[] }
  | { kind: 'error'; error: ApiError }
)

const CHAT_KEY = 'rag.chat'
const STORED_ENTRIES = 20

function loadThread(): Entry[] {
  try {
    const stored: unknown = JSON.parse(sessionStorage.getItem(CHAT_KEY) ?? '[]')
    if (Array.isArray(stored)) return stored.filter((e) => e?.docId && (e.kind === 'answer' || e.kind === 'results')) as Entry[]
  } catch {
    // Corrupt or blocked storage: start a new chat.
  }
  return []
}

function saveThread(entries: Entry[]) {
  try {
    const done = entries.filter((e) => e.kind === 'answer' || e.kind === 'results')
    sessionStorage.setItem(CHAT_KEY, JSON.stringify(done.slice(-STORED_ENTRIES)))
  } catch {
    // Storage blocked or full: the chat lasts until the page is reloaded.
  }
}

// The answered turns about the same document that came before entry `id`.
function historyBefore(entries: Entry[], id: number, docId?: string): Turn[] {
  return entries
    .flatMap((e) =>
      e.kind === 'answer' && e.id < id && e.docId === docId
        ? // Cut by code point, so a surrogate pair is never split.
          [{ question: e.q, answer: Array.from(e.data.text).slice(0, MAX_HISTORY_ANSWER_CHARS).join('') }]
        : [],
    )
    .slice(-MAX_HISTORY_TURNS)
}

function useServer(onReady: () => void): [Server, () => void] {
  const [server, setServer] = useState<Server>(() => ({ state: 'warming', since: Date.now() }))
  useEffect(() => {
    if (server.state !== 'warming') return
    let live = true
    void (async () => {
      while (live) {
        try {
          const { max_upload_mb } = await health()
          if (!live) return
          setServer({ state: 'ready', maxUploadMb: max_upload_mb })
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

function Loading({ mode, since, draft }: { mode: Mode; since: number; draft: string }) {
  const elapsed = useElapsed(since)
  return (
    <div className={draft ? 'writing draft' : 'writing'}>
      <p className="writing-label">
        <span className="dots" aria-hidden="true">
          <i />
          <i />
          <i />
        </span>
        {draft
          ? 'Draft, still being checked against the document'
          : mode === 'ask'
            ? 'Finding the right passages and writing an answer'
            : 'Finding the right passages'}
        <span className="tabular small">{elapsed} s</span>
      </p>
      {draft ? (
        <AnswerText text={draft} citations={[]} prefix="draft" />
      ) : (
        <div className="ghost" aria-hidden="true">
          <i />
          <i />
          <i />
        </div>
      )}
      {elapsed >= 20 && !draft && (
        <p className="small">
          Still working. If the server went idle it is waking up again, which can take about a minute.
        </p>
      )}
    </div>
  )
}

function statusText(server: Server, last: Entry | undefined, doc: ActiveDocument | null): string {
  if (last?.kind === 'loading') return last.mode === 'ask' ? 'Writing an answer.' : 'Searching.'
  if (last?.kind === 'queued') return 'Question queued until the server is ready.'
  if (last?.kind === 'answer') {
    if (last.data.withheld) return 'The answer failed a check and is not shown.'
    if (!last.data.found) return 'Not in the document.'
    const warning = { partly: ' Some claims are not backed by them.', unchecked: ' The claims were not checked.' }
    const { check, citations } = last.data
    return `Answer ready, ${citations.length} sources.${check === 'partly' || check === 'unchecked' ? warning[check] : ''}`
  }
  if (last?.kind === 'results') return `${last.hits.length} passages found.`
  if (last?.kind === 'error') return last.error.message
  if (server.state === 'ready') return doc ? `${doc.filename} is open.` : 'Server ready.'
  return server.state === 'warming' ? 'Warming up the server.' : 'The server did not start.'
}

export default function App() {
  const [question, setQuestion] = useState('')
  const [entries, setEntries] = useState<Entry[]>(loadThread)
  const [doc, setDoc] = useState<ActiveDocument | null>(loadDocument)
  // Text of the answer being written; kept out of `entries`, so it is never saved or sent on.
  const [draft, setDraft] = useState({ id: 0, text: '' })
  const nextId = useRef(Math.max(0, ...entries.map((e) => e.id)) + 1)
  const queued = useRef<Job | null>(null) // asked while warming up
  const lastTurn = useRef<HTMLDivElement>(null)
  const questionBox = useRef<HTMLTextAreaElement>(null)
  const startTitle = useRef<HTMLHeadingElement>(null)
  const moveFocus = useRef(false)

  useEffect(() => saveThread(entries), [entries])

  // Every document starts with an empty chat; null goes back to the start page.
  const chooseDocument = useCallback((next: ActiveDocument | null) => {
    saveDocument(next)
    setDoc(next)
    queued.current = null
    setEntries([])
    setQuestion('')
    moveFocus.current = true
  }, [])

  // The button that was used is now gone or disabled, which would send focus to the top of the page.
  useEffect(() => {
    if (!moveFocus.current) return
    moveFocus.current = false
    ;(doc ? questionBox : startTitle).current?.focus()
  }, [doc, entries])

  const run = useCallback(async ({ id, mode: m, q, docId, history }: Job) => {
    const base = { id, mode: m, q, docId }
    const loading: Entry = { ...base, kind: 'loading', since: Date.now() }
    setEntries((all) =>
      all.some((e) => e.id === id) ? all.map((e) => (e.id === id ? loading : e)) : [...all, loading],
    )
    // An older question can still be arriving after "New chat"; it must not replace a newer draft.
    const onDraft = (text: string) => setDraft((d) => (d.id > id ? d : { id, text }))
    onDraft('')
    let next: Entry
    try {
      next =
        m === 'ask'
          ? { ...base, kind: 'answer', data: await ask(q, docId, history, onDraft) }
          : { ...base, kind: 'results', hits: await search(q, docId) }
    } catch (err) {
      let error = err instanceof ApiError ? err : new ApiError(0, `Unexpected error: ${String(err)}`)
      if (docId && error.status === 404) {
        setDoc((current) => {
          if (current?.id !== docId) return current
          saveDocument(null)
          return null
        })
        error = new ApiError(404, EXPIRED)
      }
      next = { ...base, kind: 'error', error }
    }
    // Only replaces: an answer that arrives after "New chat" is dropped.
    setEntries((all) => all.map((e) => (e.id === id ? next : e)))
  }, [])

  const runQueued = useCallback(() => {
    const job = queued.current
    queued.current = null
    if (job) void run(job)
  }, [run])
  const [server, retryServer] = useServer(runQueued)

  const last = entries.at(-1)
  const busy = entries.some((e) => e.kind === 'loading')
  const writing = busy && draft.text !== ''

  // Bring a new question, then its answer, into view.
  useEffect(() => {
    lastTurn.current?.scrollIntoView?.({ block: 'nearest' })
  }, [last?.id, last?.kind, writing])

  function submit(m: Mode, text: string) {
    const q = text.trim()
    if (!q || busy || !doc) return
    const id = nextId.current++
    const job: Job = { id, mode: m, q, docId: doc.id, history: historyBefore(entries, id, doc.id) }
    setQuestion('')
    if (server.state === 'warming') {
      queued.current = job
      // Only the latest question waits for the server.
      setEntries((all) => [...all.filter((e) => e.kind !== 'queued'), { id, mode: m, q, docId: doc?.id, kind: 'queued' }])
    } else void run(job)
  }

  // Runs a failed question again in place, against the document that is active now.
  function retry(entry: Entry, m: Mode) {
    void run({ id: entry.id, mode: m, q: entry.q, docId: doc?.id, history: historyBefore(entries, entry.id, doc?.id) })
  }

  function onSubmit(e: FormEvent) {
    e.preventDefault()
    submit('ask', question)
  }

  function onKeyDown(e: KeyboardEvent<HTMLTextAreaElement>) {
    if (e.key === 'Enter' && !e.shiftKey && !e.nativeEvent.isComposing) {
      e.preventDefault()
      submit('ask', question)
    }
  }

  const empty = question.trim() === ''
  const ready = server.state === 'ready'
  const upload = useUpload(chooseDocument, !ready || busy, server.state === 'ready' ? server.maxUploadMb : undefined)
  const uploading = upload.state.kind === 'uploading' || upload.state.kind === 'reading'
  async function deleteActive({ id, filename }: ActiveDocument) {
    if (!window.confirm(`Delete ${filename}? This also clears the chat about it.`)) return
    if (await upload.remove(id)) chooseDocument(null)
  }

  const label = doc ? `Your question about ${doc.filename}` : 'Upload a document to ask a question'

  return (
    <div className="app">
      <header className="sidebar">
        <h1>Document assistant</h1>
        <button type="button" className="side" onClick={() => chooseDocument(null)} disabled={!doc && entries.length === 0}>
          <Icon name="plus" />
          New chat
        </button>
        <button type="button" className="side" onClick={upload.pick} disabled={upload.off}>
          <Icon name="upload" />
          Upload document
        </button>
        <div className="current">
          {doc && (
            <>
              <h2>Chatting with</h2>
              <p>
                <strong>{doc.filename}</strong> <span className="small">({doc.chunks} {doc.chunks === 1 ? 'section' : 'sections'})</span>
              </p>
              {doc.hasFile && (
                // Browsers cannot show DOCX, so the server sends it as a download.
                <a className="view" href={fileUrl(doc.id)} target="_blank" rel="noreferrer">
                  {/\.docx$/i.test(doc.filename) ? 'Download document' : 'View document (new tab)'}
                </a>
              )}
              <button type="button" className="link" onClick={() => void deleteActive(doc)} disabled={upload.off}>
                Delete document
              </button>
            </>
          )}
        </div>
        <a className="repo small" href={REPO}>
          Source on GitHub
        </a>
      </header>

      {doc && <OverviewPanel overview={doc.overview} documentId={doc.id} onAsk={(q) => submit('ask', q)} disabled={busy || !ready} />}

      <main className="chat">
        <div className="scroll">
          <div className="column">
            <ServerStatus server={server} retry={retryServer} />

            {!!doc?.imagesSkipped && (
              <p className="small">
                Images that could not be read: {doc.imagesSkipped}. Answers will not cover them.
              </p>
            )}

            {!doc && entries.length === 0 && !uploading && (
              <div className="welcome">
                <h2 ref={startTitle} tabIndex={-1}>
                  What do you want to read?
                </h2>
                <p className="small">Upload a document and ask about it. Every answer shows its sources.</p>
                <DropZone upload={upload} />
              </div>
            )}

            {doc && entries.length === 0 && !uploading && (
              <div className="welcome">
                <h2>What do you want to know?</h2>
              </div>
            )}

            <p className="visually-hidden" role="status" aria-live="polite">
              {statusText(server, last, doc)}
            </p>

            <section className="thread" aria-label="Conversation" aria-busy={busy}>
            {entries.map((entry) => (
              <div key={entry.id} className="turn" ref={entry === last ? lastTurn : undefined}>
                <p className="turn-question">
                  <span className="visually-hidden">You asked: </span>
                  {entry.q}
                </p>
                {entry.kind === 'queued' && (
                  <p className="empty">
                    Queued: &ldquo;{entry.q}&rdquo;. It runs as soon as the server is ready.
                  </p>
                )}
                {entry.kind === 'loading' && (
                  <Loading mode={entry.mode} since={entry.since} draft={draft.id === entry.id ? draft.text : ''} />
                )}
                {entry.kind === 'answer' && (
                  <Answer data={entry.data} prefix={`t${entry.id}`} documentId={entry.docId} />
                )}
                {entry.kind === 'results' && <SearchResults hits={entry.hits} documentId={entry.docId} />}
                {entry.kind === 'error' && (
                  <div className="banner error">
                    <p>{entry.error.message}</p>
                    {doc && (
                    <div className="actions">
                      <button type="button" onClick={() => retry(entry, entry.mode)} disabled={busy}>
                        Try again
                      </button>
                      {entry.mode === 'ask' && (
                        <button type="button" className="secondary" onClick={() => retry(entry, 'search')} disabled={busy}>
                          Search the document instead
                        </button>
                      )}
                    </div>
                    )}
                  </div>
                )}
              </div>
            ))}
            </section>

            <UploadProgress upload={upload} />
          </div>
        </div>

        <div className="composer column">
          <UploadError upload={upload} />
          <form className="ask" onSubmit={onSubmit}>
            <button type="button" className="icon-button" onClick={upload.pick} disabled={upload.off} aria-label="Attach a document">
              <Icon name="clip" />
            </button>
            <label htmlFor="question" className="visually-hidden">
              {label}
            </label>
            <textarea
              id="question"
              ref={questionBox}
              rows={1}
              value={question}
              disabled={!doc}
              maxLength={MAX_QUESTION_CHARS}
              onChange={(e) => setQuestion(e.target.value)}
              onKeyDown={onKeyDown}
              placeholder={doc ? `Ask about ${doc.filename}` : 'Upload a document to start'}
            />
            <button type="submit" className="send" disabled={empty || busy || !doc} aria-label="Ask">
              <Icon name="send" />
            </button>
          </form>
          {upload.field}
          <p className="privacy">Questions, document passages and images are sent to OpenRouter. Don&rsquo;t share anything confidential.</p>
        </div>
      </main>
    </div>
  )
}
