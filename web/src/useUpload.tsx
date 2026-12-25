import { useEffect, useRef, useState } from 'react'
import { ApiError, UPLOAD_ACCEPT, deleteDocument, documentStatus, uploadDocument } from './api'
import type { DocumentStatus, Overview } from './api'

export type ActiveDocument = { id: string; filename: string; chunks: number; overview?: Overview | null; imagesSkipped?: number; hasFile?: boolean }

type Reading = { kind: 'reading'; id: string; name: string; since: number; status?: DocumentStatus }

type State =
  | { kind: 'idle' }
  | { kind: 'uploading'; name: string; since: number }
  | Reading
  | { kind: 'error'; message: string }
  | { kind: 'deleting' }

const READING_KEY = 'rag.reading'
const RETRY_MS = 4_000
const MAX_FAILED_POLLS = 40

function loadReading(): State {
  try {
    const saved = JSON.parse(sessionStorage.getItem(READING_KEY) ?? 'null') as Reading | null
    if (saved?.id && saved.name && saved.since) return { kind: 'reading', id: saved.id, name: saved.name, since: saved.since }
  } catch {
    // Corrupt or blocked storage: nothing to resume.
  }
  return { kind: 'idle' }
}

// One hidden file input serves every upload button and the drop area.
export function useUpload(onUploaded: (doc: ActiveDocument) => void, disabled: boolean, maxMb?: number) {
  const [state, setState] = useState<State>(loadReading)
  const input = useRef<HTMLInputElement>(null)
  const readingId = state.kind === 'reading' ? state.id : null
  const off = disabled || state.kind === 'uploading' || state.kind === 'reading' || state.kind === 'deleting'

  // The server reads the document in the background: ask how far it is until it is done.
  // It holds each request until something changes, and the next one follows at once, without
  // a timer: Cloud Run reads only while a request is open, and browsers slow the timers of
  // hidden tabs down to one a minute. The ID is kept in storage, so a reloaded page carries on.
  useEffect(() => {
    if (!readingId) return
    let live = true
    let timer: ReturnType<typeof setTimeout>
    let seen: number | undefined
    let failed = 0

    function fail(message: string) {
      setState({ kind: 'error', message })
    }

    async function poll(id: string) {
      const asked = Date.now()
      let again = false
      try {
        const status = await documentStatus(id, seen)
        if (!live) return
        failed = 0
        if (status.status === 'failed') {
          return fail(`The file was not accepted: ${status.error ?? 'it could not be read.'}`)
        }
        if (status.status === 'ready') {
          setState({ kind: 'idle' })
          onUploaded({
            id,
            filename: status.filename,
            chunks: status.chunks,
            overview: status.overview,
            imagesSkipped: status.images_skipped,
            hasFile: true,
          })
          return
        }
        setState((s) => (s.kind === 'reading' && s.id === id ? { ...s, status } : s))
        // Same version and no wait: the server does not hold requests, so do not flood it.
        again = status.version !== seen || Date.now() - asked > 1_000
        seen = status.version
      } catch (err) {
        if (!live) return
        if (err instanceof ApiError && err.status === 404) {
          return fail('The server restarted before it finished reading your document. Upload it again.')
        }
        if (++failed >= MAX_FAILED_POLLS) return fail('Lost contact with the server while it was reading your document. Upload it again.')
      }
      if (again) void poll(id)
      else timer = setTimeout(() => void poll(id), RETRY_MS)
    }

    void poll(readingId)
    return () => {
      live = false
      clearTimeout(timer)
    }
  }, [readingId, onUploaded])

  const since = state.kind === 'reading' ? state.since : 0
  const readingName = state.kind === 'reading' ? state.name : ''
  useEffect(() => {
    try {
      if (readingId) sessionStorage.setItem(READING_KEY, JSON.stringify({ id: readingId, name: readingName, since }))
      else sessionStorage.removeItem(READING_KEY)
    } catch {
      // Storage blocked: reloading the page loses track of the document.
    }
  }, [readingId, readingName, since])

  async function send(file: File | undefined) {
    if (!file || off) return
    if (maxMb && file.size > maxMb * 1_000_000) {
      setState({ kind: 'error', message: `The file was not accepted: it is larger than ${maxMb} MB.` })
      return
    }
    const started = Date.now()
    setState({ kind: 'uploading', name: file.name, since: started })
    try {
      const res = await uploadDocument(file)
      setState({ kind: 'reading', id: res.document_id, name: res.filename, since: started })
    } catch (err) {
      const message = err instanceof ApiError ? err.message : `Unexpected error: ${String(err)}`
      setState({ kind: 'error', message })
    }
  }

  // True once the file is gone; a 404 means it already was.
  async function remove(id: string): Promise<boolean> {
    setState({ kind: 'deleting' })
    try {
      await deleteDocument(id)
    } catch (err) {
      if (!(err instanceof ApiError && err.status === 404)) {
        const why = err instanceof Error ? err.message : String(err)
        setState({ kind: 'error', message: `The document was not deleted. ${why}` })
        return false
      }
    }
    setState({ kind: 'idle' })
    return true
  }

  const field = (
    <input
      ref={input}
      type="file"
      className="visually-hidden"
      tabIndex={-1}
      aria-label="Upload a document or image"
      accept={UPLOAD_ACCEPT}
      disabled={off}
      onChange={(e) => {
        const file = e.target.files?.[0]
        e.target.value = '' // picking the same file again still fires a change
        void send(file)
      }}
    />
  )

  return { state, off, maxMb, field, send, remove, pick: () => input.current?.click() }
}


export type Upload = ReturnType<typeof useUpload>
