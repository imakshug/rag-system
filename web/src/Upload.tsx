import { useState } from 'react'
import type { ChangeEvent } from 'react'
import { ApiError, MAX_PDF_PAGES, MAX_UPLOAD_MB, MAX_UPLOAD_SECTIONS, UPLOAD_ACCEPT, uploadDocument } from './api'

export type ActiveDocument = { id: string; filename: string; chunks: number }

type State = { kind: 'idle' } | { kind: 'uploading'; name: string } | { kind: 'error'; message: string }

type Props = {
  active: ActiveDocument | null
  onUploaded: (doc: ActiveDocument) => void
  onClear: () => void
  disabled: boolean
}

export function DocumentPanel({ active, onUploaded, onClear, disabled }: Props) {
  const [state, setState] = useState<State>({ kind: 'idle' })

  async function onChange(e: ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0]
    e.target.value = '' // picking the same file again still fires a change
    if (!file) return
    if (file.size > MAX_UPLOAD_MB * 1_000_000) {
      setState({ kind: 'error', message: `The file was not accepted: it is larger than ${MAX_UPLOAD_MB} MB.` })
      return
    }
    setState({ kind: 'uploading', name: file.name })
    try {
      const res = await uploadDocument(file)
      setState({ kind: 'idle' })
      onUploaded({ id: res.document_id, filename: res.filename, chunks: res.chunks })
    } catch (err) {
      const message = err instanceof ApiError ? err.message : `Unexpected error: ${String(err)}`
      setState({ kind: 'error', message })
    }
  }

  const uploading = state.kind === 'uploading'

  return (
    <section className="upload" aria-labelledby="upload-title">
      <h2 id="upload-title">Your own document</h2>
      {active ? (
        <div className="active-doc">
          <p>
            Asking about <strong>{active.filename}</strong>{' '}
            <span className="small">({active.chunks} sections)</span>
          </p>
          <button type="button" className="secondary" onClick={onClear}>
            Back to FastAPI docs
          </button>
        </div>
      ) : (
        <div className="upload-row">
          <label htmlFor="upload-file" className="field-label">
            Upload a PDF, DOCX, TXT or MD file
          </label>
          <input
            id="upload-file"
            type="file"
            accept={UPLOAD_ACCEPT}
            onChange={(e) => void onChange(e)}
            disabled={disabled || uploading}
            aria-describedby="upload-help upload-privacy"
          />
          <p id="upload-help" className="small">
            Up to {MAX_UPLOAD_MB} MB, {MAX_PDF_PAGES} pages and {MAX_UPLOAD_SECTIONS} sections of text (about 40
            pages). Scanned PDFs without a text layer are not supported.
            Uploads are deleted after 7 days without use.
          </p>
        </div>
      )}
      <p id="upload-privacy" className="privacy small">
        Uploaded text is stored on this service and, in answer mode, passages from it are sent to OpenRouter with
        your question. Do not upload confidential or personal documents.
      </p>
      <div aria-live="polite">
        {uploading && (
          <div className="loading">
            <span className="spinner" aria-hidden="true" />
            <p>Reading and indexing {state.name}. Long documents can take a few minutes.</p>
          </div>
        )}
        {state.kind === 'error' && (
          <div className="banner error">
            <p>{state.message}</p>
          </div>
        )}
      </div>
    </section>
  )
}
