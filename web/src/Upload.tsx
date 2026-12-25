import { useEffect, useRef, useState } from 'react'
import type { DragEvent } from 'react'
import { useElapsed } from './useElapsed'
import type { Upload } from './useUpload'

export function DropZone({ upload }: { upload: Upload }) {
  const [over, setOver] = useState(false)

  function onDrag(e: DragEvent, inside: boolean) {
    e.preventDefault() // without this the browser opens the dropped file
    setOver(inside)
  }

  return (
    <button
      type="button"
      className={over ? 'dropzone over' : 'dropzone'}
      onClick={upload.pick}
      disabled={upload.off}
      onDragOver={(e) => onDrag(e, true)}
      onDragLeave={(e) => onDrag(e, false)}
      onDrop={(e) => {
        onDrag(e, false)
        void upload.send(e.dataTransfer.files[0])
      }}
    >
      <Icon name="upload" />
      <strong>Drop a document or image here, or browse</strong>
      <span className="small">PDF, DOCX, TXT, MD, PNG, JPG or WEBP{upload.maxMb ? `, up to ${upload.maxMb} MB` : ''}. Deleted after 7 days without use.</span>
    </button>
  )
}

type Step = { title: string; note: string; done?: number; total?: number }

function currentStep(state: Upload['state']): Step {
  const status = state.kind === 'reading' ? state.status : undefined
  if (state.kind === 'uploading') return { title: 'Uploading your document', note: 'Keep this page open until the upload is done.' }
  if (status?.status === 'waiting') return { title: 'Waiting for its turn', note: 'Another document is being read first. Keep this page open.' }
  if (!status?.total) return { title: 'Getting the text out', note: 'Pictures are described too, so you can ask about them. Keep this page open.' }
  const { done, total } = status
  if (done < total) return { title: 'Reading your document', note: 'Keep this page open until it is done; reading can pause when it is closed.', done, total }
  return { title: 'Writing a summary', note: 'Almost there. Your document opens by itself.', done, total }
}

export function UploadProgress({ upload }: { upload: Upload }) {
  const { state } = upload
  const active = state.kind === 'uploading' || state.kind === 'reading'
  const step = currentStep(state)
  return (
    <>
      {/* Only the step is announced; the counts change too often. */}
      <p className="visually-hidden" aria-live="polite">
        {active ? step.title : ''}
      </p>
      {active && (
        <ReadingCard
          name={state.name}
          since={state.since}
          step={step}
          onCancel={state.kind === 'reading' ? () => void upload.remove(state.id) : undefined}
        />
      )}
    </>
  )
}

function ReadingCard({ name, since, step, onCancel }: { name: string; since: number; step: Step; onCancel?: () => void }) {
  const elapsed = useElapsed(since)
  const card = useRef<HTMLDivElement>(null)
  // Braces matter: scrollIntoView returns a promise in newer browsers, and React would call it as a clean-up.
  useEffect(() => {
    card.current?.scrollIntoView?.({ block: 'nearest' })
  }, [])
  return (
    <div className="reading" ref={card}>
      <div className="page" aria-hidden="true">
        <i />
        <i />
        <i />
        <i />
        <i />
      </div>
      <h2>{step.title}</h2>
      <p className="reading-name">{name}</p>
      {!!step.total && (
        <>
          <progress max={step.total} value={step.done} aria-label="Sections read" />
          <p className="tabular">
            {step.done} of {step.total} sections
          </p>
        </>
      )}
      <p className="small">{step.note}</p>
      <p className="reading-time tabular" aria-hidden="true">
        {Math.floor(elapsed / 60)}:{String(elapsed % 60).padStart(2, '0')}
      </p>
      {onCancel && (
        <button type="button" className="link" onClick={onCancel}>
          Cancel
        </button>
      )}
    </div>
  )
}

export function UploadError({ upload }: { upload: Upload }) {
  const { state } = upload
  return (
    <div aria-live="polite">
      {state.kind === 'error' && (
        <div className="banner error">
          <p>{state.message}</p>
        </div>
      )}
    </div>
  )
}

const PATHS = {
  upload: 'M12 16V4m0 0L7 9m5-5 5 5M4 20h16',
  clip: 'M21 11.5 12.5 20a5 5 0 0 1-7-7l9-9a3.3 3.3 0 0 1 4.7 4.7l-9 9a1.7 1.7 0 0 1-2.4-2.4l8.3-8.3',
  send: 'M12 19V5m0 0-6 6m6-6 6 6',
  plus: 'M12 5v14M5 12h14',
}

export function Icon({ name }: { name: keyof typeof PATHS }) {
  return (
    <svg className="icon" viewBox="0 0 24 24" aria-hidden="true">
      <path d={PATHS[name]} />
    </svg>
  )
}
