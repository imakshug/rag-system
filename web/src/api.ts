// Typed client for the FastAPI service in api/main.py. Types mirror its Pydantic models.

export type SearchHit = {
  id: string
  source: string
  heading: string
  text: string
  score: number
  method: string
  image?: string | null // path of the preview, when the passage describes an image
}

export type Citation = {
  n: number
  id: string
  source: string
  heading: string
  text: string
  image?: string | null // path of the preview, when the passage describes an image
}

export type AskResponse = {
  text: string // contains [n] markers that match citations[].n
  found: boolean
  citations: Citation[]
  tokens: number
  seconds: number
  cost: number | null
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
// Mirror the limits in rag/parsing.py, rag/uploads.py and api/main.py (UPLOAD_LIMIT).
export const UPLOAD_ACCEPT = '.pdf,.docx,.txt,.md,.png,.jpg,.jpeg,.webp'
export const MAX_UPLOAD_MB = 50
export const UPLOADS_PER_HOUR = 5

// Cloud Run scales to zero: a cold start holds the first request for 60 to 90 s,
// so every timeout leaves room for one.
export const HEALTH_TIMEOUT_MS = 30_000
const SEARCH_TIMEOUT_MS = 100_000
// A follow-up is two model calls with retries; Cloud Run gives up at 300 s anyway.
const ASK_TIMEOUT_MS = 300_000
// Only the transfer: the document is read afterwards, in the background.
const UPLOAD_TIMEOUT_MS = 300_000

const BASE = (import.meta.env.VITE_API_URL ?? '').replace(/\/+$/, '')

export const imageUrl = (path: string) => BASE + path
export const fileUrl = (id: string) => `${BASE}/documents/${encodeURIComponent(id)}/file`

// status 0: the request never got an HTTP answer (network failure or timeout).
export class ApiError extends Error {
  readonly status: number
  constructor(status: number, message: string) {
    super(message)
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
    case 502:
      return `The model provider failed to write an answer. ${text || 'Try again in a moment.'}`
    case 503:
      return text || 'This service is unavailable right now.'
    default:
      return `The server returned an error (HTTP ${status}).${text ? ` ${text}` : ''}`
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

async function request<T>(
  path: string,
  init: RequestInit,
  timeoutMs: number,
  describe: typeof errorMessage = errorMessage,
): Promise<T> {
  const controller = new AbortController()
  const timer = setTimeout(() => controller.abort(), timeoutMs)
  let res: Response
  try {
    res = await fetch(BASE + path, { ...init, signal: controller.signal })
  } catch {
    throw controller.signal.aborted
      ? new ApiError(0, `The server did not answer within ${timeoutMs / 1000} s. Try again.`)
      : new ApiError(0, 'Could not reach the server. Check your connection and try again.')
  } finally {
    clearTimeout(timer)
  }
  if (!res.ok) {
    const body: unknown = await res.json().catch(() => null)
    const detail = body && typeof body === 'object' && 'detail' in body ? body.detail : null
    throw new ApiError(res.status, describe(res.status, detail, res.headers.get('Retry-After')))
  }
  return (res.status === 204 ? undefined : await res.json()) as T
}

export function health(): Promise<{ status: string }> {
  return request('/health', {}, HEALTH_TIMEOUT_MS)
}

export function search(q: string, documentId?: string, k = SEARCH_K): Promise<SearchHit[]> {
  const params = new URLSearchParams({ q, k: String(k) })
  if (documentId) params.set('document_id', documentId)
  return request(`/search?${params}`, {}, SEARCH_TIMEOUT_MS)
}

export function ask(question: string, documentId?: string, history: Turn[] = []): Promise<AskResponse> {
  // undefined fields are left out of the JSON
  const body = JSON.stringify({ question, document_id: documentId, history: history.length ? history : undefined })
  return request('/ask', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body }, ASK_TIMEOUT_MS)
}

export function deleteDocument(id: string): Promise<void> {
  return request(`/documents/${encodeURIComponent(id)}`, { method: 'DELETE' }, SEARCH_TIMEOUT_MS)
}

export function documentStatus(id: string): Promise<DocumentStatus> {
  return request(`/documents/${encodeURIComponent(id)}`, {}, HEALTH_TIMEOUT_MS)
}

export function uploadDocument(file: File): Promise<DocumentStatus> {
  const form = new FormData()
  form.append('file', file)
  return request('/documents', { method: 'POST', body: form }, UPLOAD_TIMEOUT_MS, uploadErrorMessage)
}
