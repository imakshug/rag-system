import { useState } from 'react'
import type { DragEvent } from 'react'
import { MAX_UPLOAD_MB } from './api'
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
      <strong>Drop a document here, or browse</strong>
      <span className="small">PDF, DOCX, TXT or MD, up to {MAX_UPLOAD_MB} MB. Deleted after 7 days without use.</span>
    </button>
  )
}

export function UploadStatus({ upload }: { upload: Upload }) {
  const { state } = upload
  return (
    <div aria-live="polite">
      {state.kind === 'uploading' && (
        <div className="loading">
          <span className="spinner" aria-hidden="true" />
          <p>Reading {state.name}. Long documents can take a few minutes.</p>
        </div>
      )}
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
