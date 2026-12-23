import { useRef, useState } from 'react'
import { ApiError, MAX_UPLOAD_MB, UPLOAD_ACCEPT, deleteDocument, uploadDocument } from './api'
import type { Overview } from './api'

export type ActiveDocument = { id: string; filename: string; chunks: number; overview?: Overview | null }

type State = { kind: 'idle' } | { kind: 'uploading'; name: string } | { kind: 'error'; message: string } | { kind: 'deleting' }

// One hidden file input serves every upload button and the drop area.
export function useUpload(onUploaded: (doc: ActiveDocument) => void, disabled: boolean) {
  const [state, setState] = useState<State>({ kind: 'idle' })
  const input = useRef<HTMLInputElement>(null)
  const uploading = state.kind === 'uploading'
  const off = disabled || uploading || state.kind === 'deleting'

  async function send(file: File | undefined) {
    if (!file || off) return
    if (file.size > MAX_UPLOAD_MB * 1_000_000) {
      setState({ kind: 'error', message: `The file was not accepted: it is larger than ${MAX_UPLOAD_MB} MB.` })
      return
    }
    setState({ kind: 'uploading', name: file.name })
    try {
      const res = await uploadDocument(file)
      setState({ kind: 'idle' })
      onUploaded({ id: res.document_id, filename: res.filename, chunks: res.chunks, overview: res.overview })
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
      aria-label="Upload a PDF, DOCX, TXT or MD file"
      accept={UPLOAD_ACCEPT}
      disabled={off}
      onChange={(e) => {
        const file = e.target.files?.[0]
        e.target.value = '' // picking the same file again still fires a change
        void send(file)
      }}
    />
  )

  return { state, off, field, send, remove, pick: () => input.current?.click() }
}


export type Upload = ReturnType<typeof useUpload>
