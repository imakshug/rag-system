import { fireEvent, render, screen } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'
import { ApiError, errorMessage, uploadErrorMessage } from './api'
import { ErrorBoundary } from './ErrorBoundary'

afterEach(() => {
  vi.restoreAllMocks()
  vi.unstubAllGlobals()
  sessionStorage.clear()
})

it('shows a message instead of a blank page when drawing fails, and can start again', () => {
  vi.spyOn(console, 'error').mockImplementation(() => {})
  const reload = vi.fn()
  vi.stubGlobal('location', { reload })
  sessionStorage.setItem('rag.chat', 'broken')
  const Broken = () => {
    throw new Error('boom')
  }
  render(
    <ErrorBoundary>
      <Broken />
    </ErrorBoundary>,
  )
  expect(screen.getByRole('alert').textContent).toContain('This page stopped working')
  fireEvent.click(screen.getByRole('button', { name: 'Start again' }))
  expect(sessionStorage.length).toBe(0)
  expect(reload).toHaveBeenCalledOnce()
})

it.each([
  [404, null, 'This was not found. It may have expired or been deleted. (Error 404)'],
  [413, null, 'The request is too large. (Error 413)'],
  [500, 'Something went wrong on the server.', 'Something went wrong on the server. Try again in a moment. (Error 500)'],
  [504, null, 'The server took too long to answer. Try again in a moment. (Error 504)'],
  [418, null, 'The server could not handle this request. (Error 418)'],
])('says what HTTP %i means and shows the code', (status, detail, message) => {
  expect(new ApiError(status, errorMessage(status, detail)).message).toBe(message)
})

it('explains a refused upload, and shows no code when the server was never reached', () => {
  expect(new ApiError(413, uploadErrorMessage(413, null)).message).toBe('The file was not accepted. (Error 413)')
  expect(new ApiError(0, 'Could not reach the server.').message).toBe('Could not reach the server.')
})
