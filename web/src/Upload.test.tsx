import { render, screen } from '@testing-library/react'
import { StrictMode } from 'react'
import { afterEach, expect, it, vi } from 'vitest'
import { UploadProgress } from './Upload'
import type { Upload } from './useUpload'

afterEach(() => {
  Reflect.deleteProperty(Element.prototype, 'scrollIntoView')
})

it('shows and removes the reading card where scrollIntoView returns a promise', () => {
  Element.prototype.scrollIntoView = vi.fn(() => Promise.resolve())
  const upload = (state: Upload['state']) => ({ state }) as Upload
  const page = (state: Upload['state']) => (
    <StrictMode>
      <UploadProgress upload={upload(state)} />
    </StrictMode>
  )
  const { rerender } = render(page({ kind: 'uploading', name: 'a.pdf', since: Date.now() }))
  expect(screen.getByRole('heading', { name: 'Uploading your document' })).toBeTruthy()
  rerender(page({ kind: 'idle' }))
  expect(screen.queryByText('a.pdf')).toBeNull()
})
