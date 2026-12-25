// Typed client for the FastAPI service in api/main.py. Types mirror its Pydantic models.

export type SearchHit = {
  id: string
  source: string
  heading: string
  text: string
  score: number
  method: string
  image?: string | null // path of the preview, when the passage describes an image
  page?: number | null // first and last page, for a PDF
  page_end?: number | null
  summary?: boolean // written by the AI about those pages, not a quote
}

export type Citation = {
  n: number
  id: string
  source: string
  heading: string
  text: string
  image?: string | null // path of the preview, when the passage describes an image
  page?: number | null // first and last page, for a PDF
  page_end?: number | null
  summary?: boolean // written by the AI about those pages, not a quote
}

export type AskResponse = {
  text: string // contains [n] markers that match citations[].n
  found: boolean
  citations: Citation[]
  tokens: number
  seconds: number
  cost: number | null
  // Missing from answers saved before these fields existed.
  withheld?: boolean // an answer was written, but it failed a check
  check?: 'supported' | 'partly' | 'unchecked' | null // do the sources support the claims? null: not asked
  unsupported?: string[] // the claims they do not support, when 'partly'
}

export type Overview = {
  about: string // about and summary contain [n] markers that match citations[].n
  topics: string[]
  summary: string
  questions: string[]
  citations: Citation[]
}

export type Turn = { question: string; answer: string }

export type DocumentStatus = {
  document_id: string
  filename: string
  status: 'waiting' | 'reading' | 'ready' | 'failed'
  done: number // sections indexed so far
  total: number // 0 until the text is extracted
  version?: number // goes up with every change; missing from an older server
  error: string | null // why it failed
  chunks: number // this and the fields below are set once ready
  pages: number | null
  overview: Overview | null
  images_skipped?: number // images that could not be described
}

// Mirrors MAX_QUESTION_CHARS in rag/retrieve.py.
export const MAX_QUESTION_CHARS = 1000
export const SEARCH_K = 5
// Mirror MAX_HISTORY_TURNS and MAX_HISTORY_ANSWER_CHARS in rag/chat.py.
export const MAX_HISTORY_TURNS = 4
export const MAX_HISTORY_ANSWER_CHARS = 2000
// Mirror the formats in rag/parsing.py and UPLOAD_LIMIT in api/main.py.
export const UPLOAD_ACCEPT = '.pdf,.docx,.txt,.md,.png,.jpg,.jpeg,.webp'
export const UPLOADS_PER_HOUR = 5

// Cloud Run scales to zero: a cold start holds the first request for 60 to 90 s,
// so every timeout leaves room for one.
export const HEALTH_TIMEOUT_MS = 30_000
const SEARCH_TIMEOUT_MS = 100_000
const STATUS_TIMEOUT_MS = 45_000 // held for up to 20 s, then a busy CPU to answer it
// A follow-up is two model calls with retries; Cloud Run gives up at 300 s anyway.
const ASK_TIMEOUT_MS = 300_000
// Only the transfer: the document is read afterwards, in the background.
const UPLOAD_TIMEOUT_MS = 300_000

const BASE = (import.meta.env.VITE_API_URL ?? '').replace(/\/+$/, '')

export const imageUrl = (path: string) => BASE + path
// Browsers' PDF viewers open at the page named in the fragment.
export const fileUrl = (id: string, page?: number) =>
  `${BASE}/documents/${encodeURIComponent(id)}/file${page ? `#page=${page}` : ''}`

// status 0: the request never got an HTTP answer (network failure or timeout).
export class ApiError extends Error {
  readonly status: number
  constructor(status: number, message: string) {
    super(status ? `${message} (Error ${status})` : message)
    this.name = 'ApiError'
    this.status = status
  }
}

type ValidationItem = { loc?: (string | number)[]; msg?: string }

function detailText(detail: unknown): string {
  if (typeof detail === 'string') return detail
  // FastAPI's own 422: a list of {loc, msg, type}
  if (Array.isArray(detail)) {
    return detail
      .map((d: ValidationItem) => {
        const field = d.loc?.filter((p) => p !== 'body' && p !== 'query').join('.')
        return field ? `${field}: ${d.msg ?? 'invalid'}` : (d.msg ?? 'invalid')
      })
      .join('; ')
  }
  return ''
}

export function errorMessage(status: number, detail: unknown, retryAfter: string | null = null): string {
  const text = detailText(detail)
  switch (status) {
    case 422:
      return text ? `The question was not accepted: ${text}` : 'The question was not accepted.'
    case 429: {
      const secs = Number(retryAfter)
      const wait = retryAfter && secs > 0 ? `in ${secs} s` : 'in a minute'
      return `Too many requests in the last minute. Try again ${wait}.`
    }
    case 404:
      return text || 'This was not found. It may have expired or been deleted.'
    case 413:
      return text || 'The request is too large.'
    case 500:
      return 'Something went wrong on the server. Try again in a moment.'
    case 502:
      return `The model provider failed to write an answer. ${text || 'Try again in a moment.'}`
    case 503:
      return text || 'This service is unavailable right now.'
    case 504:
      return 'The server took too long to answer. Try again in a moment.'
    default:
      return text || 'The server could not handle this request.'
  }
}

export function uploadErrorMessage(status: number, detail: unknown, retryAfter: string | null = null): string {
  const text = detailText(detail)
  switch (status) {
    case 413:
    case 415:
    case 422:
      return text ? `The file was not accepted: ${text}` : 'The file was not accepted.'
    case 429: {
      const mins = Math.ceil(Number(retryAfter) / 60)
      return `Upload limit reached (${UPLOADS_PER_HOUR} per hour). Try again ${mins > 0 ? `in ${mins} min` : 'later'}.`
    }
    case 503:
      return text || 'Uploads are unavailable right now.'
    default:
      return errorMessage(status, detail, retryAfter)
  }
}

async function readJson(res: Response): Promise<unknown> {
  return res.status === 204 ? undefined : res.json()
}

const CUT = 'The connection was lost before the answer was complete. Try again.'

async function request<T>(
  path: string,
  init: RequestInit,
  timeoutMs: number,
  describe: typeof errorMessage = errorMessage,
  read: (res: Response) => Promise<unknown> = readJson,
): Promise<T> {
  const controller = new AbortController()
  const timer = setTimeout(() => controller.abort(), timeoutMs)
  let message = 'Could not reach the server. Check your connection and try again.'
  try {
    const res = await fetch(BASE + path, { ...init, signal: controller.signal })
    message = CUT // from here on the server was reached
    if (!res.ok) {
      const body: unknown = await res.json().catch(() => null)
      const detail = body && typeof body === 'object' && 'detail' in body ? body.detail : null
      throw new ApiError(res.status, describe(res.status, detail, res.headers.get('Retry-After')))
    }
    return (await read(res)) as T
  } catch (err) {
    if (err instanceof ApiError) throw err
    if (controller.signal.aborted) message = `The server did not answer within ${timeoutMs / 1000} s. Try again.`
    throw new ApiError(0, message)
  } finally {
    clearTimeout(timer)
  }
}

// max_upload_mb is missing from an older server, which then checks the size alone.
export function health(): Promise<{ status: string; max_upload_mb?: number }> {
  return request('/health', {}, HEALTH_TIMEOUT_MS)
}

export function search(q: string, documentId?: string, k = SEARCH_K): Promise<SearchHit[]> {
  const params = new URLSearchParams({ q, k: String(k) })
  if (documentId) params.set('document_id', documentId)
  return request(`/search?${params}`, {}, SEARCH_TIMEOUT_MS)
}

type StreamLine =
  | { type: 'text'; text: string }
  | { type: 'answer'; answer: AskResponse }
  | { type: 'error'; status: number; detail: string }

const NDJSON = 'application/x-ndjson'

// Reads the lines of a streamed answer. The draft is not checked yet: only the returned answer is.
async function readStream(res: Response, onDraft: (draft: string) => void): Promise<unknown> {
  // A server without streaming, or a proxy in between, answers with plain JSON.
  if (!res.body || !res.headers.get('Content-Type')?.includes(NDJSON)) return res.json()
  const reader = res.body.getReader()
  const decoder = new TextDecoder()
  let buffer = ''
  let draft = ''
  for (;;) {
    const { done, value } = await reader.read()
    if (done) throw new ApiError(0, CUT) // ended without an answer line
    buffer += decoder.decode(value, { stream: true })
    const lines = buffer.split('\n')
    buffer = lines.pop() ?? ''
    for (const text of lines) {
      const line = JSON.parse(text) as StreamLine
      if (line.type === 'answer') return line.answer
      if (line.type === 'error') throw new ApiError(line.status, errorMessage(line.status, line.detail))
      draft += line.text
    }
    onDraft(draft)
  }
}

export function ask(
  question: string,
  documentId?: string,
  history: Turn[] = [],
  onDraft: (draft: string) => void = () => {},
): Promise<AskResponse> {
  // undefined fields are left out of the JSON
  const body = JSON.stringify({ question, document_id: documentId, history: history.length ? history : undefined })
  const headers = { 'Content-Type': 'application/json', Accept: NDJSON }
  return request('/ask', { method: 'POST', headers, body }, ASK_TIMEOUT_MS, errorMessage, (res) => readStream(res, onDraft))
}

export function deleteDocument(id: string): Promise<void> {
  return request(`/documents/${encodeURIComponent(id)}`, { method: 'DELETE' }, SEARCH_TIMEOUT_MS)
}

// With `seen`, the version of the last answer, the server holds the request until something
// changes, for up to 20 s (PROGRESS_WAIT_SECONDS in api/main.py).
export function documentStatus(id: string, seen?: number): Promise<DocumentStatus> {
  const query = seen === undefined ? '' : `?seen=${seen}`
  return request(`/documents/${encodeURIComponent(id)}${query}`, {}, STATUS_TIMEOUT_MS)
}

export function uploadDocument(file: File): Promise<DocumentStatus> {
  const form = new FormData()
  form.append('file', file)
  return request('/documents', { method: 'POST', body: form }, UPLOAD_TIMEOUT_MS, uploadErrorMessage)
}
