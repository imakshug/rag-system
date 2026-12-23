import { cleanup, fireEvent, render, screen, within } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'
import App from './App'
import type { AskResponse } from './api'

type Handler = (url: URL, init?: RequestInit) => Response | Promise<Response>

const json = (body: unknown, status = 200) =>
  new Response(JSON.stringify(body), { status, headers: { 'Content-Type': 'application/json' } })

const healthy: Handler = () => json({ status: 'ok' })

function mockApi(routes: Record<string, Handler>) {
  const fetchMock = vi.fn((input: RequestInfo | URL, init?: RequestInit) => {
    const url = new URL(String(input))
    const handler = routes[url.pathname]
    if (!handler) throw new Error(`unexpected request ${url}`)
    return Promise.resolve(handler(url, init))
  })
  vi.stubGlobal('fetch', fetchMock)
  return fetchMock
}

const answer: AskResponse = {
  text: 'Declare it in the path with braces [1], then add a typed argument [2].',
  found: true,
  citations: [
    { n: 1, id: 'a', source: 'fastapi/tutorial/path-params.md', heading: 'Path Parameters', text: 'passage one' },
    { n: 2, id: 'b', source: 'fastapi/tutorial/path-params.md', heading: 'Path parameters with types', text: 'passage two' },
  ],
  tokens: 1234,
  seconds: 8.42,
  cost: 0.00021,
}

async function askQuestion(q = 'How do path parameters work?') {
  await screen.findByText('Server ready.')
  fireEvent.change(screen.getByLabelText('Your question about FastAPI'), { target: { value: q } })
  fireEvent.click(screen.getByRole('button', { name: 'Ask' }))
}

afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
})

describe('App', () => {
  it('shows the warm-up state until /health answers, then runs the queued question', async () => {
    let wake!: () => void
    const fetchMock = mockApi({
      '/health': () => new Promise<Response>((resolve) => (wake = () => resolve(json({ status: 'ok' })))),
      '/ask': () => json(answer),
    })
    render(<App />)
    expect(screen.getByText(/Warming up the server \(first visit/)).toBeTruthy()

    fireEvent.change(screen.getByLabelText('Your question about FastAPI'), { target: { value: 'path params?' } })
    fireEvent.keyDown(screen.getByLabelText('Your question about FastAPI'), { key: 'Enter' })
    expect(screen.getByText(/Queued:/)).toBeTruthy()
    expect(fetchMock).toHaveBeenCalledTimes(1)

    wake()
    await screen.findByRole('heading', { name: 'Answer' })
    expect(screen.queryByText(/first visit can take/)).toBeNull()
    expect(fetchMock.mock.calls[1][0]).toBe('http://api.test/ask')
  })

  it('renders an answer with citation links to the sources and the meta line', async () => {
    mockApi({ '/health': healthy, '/ask': () => json(answer) })
    render(<App />)
    await askQuestion()

    const link = await screen.findByRole('link', { name: 'Source 1' })
    expect(link.getAttribute('href')).toBe('#source-1')
    expect(screen.getByRole('link', { name: 'Source 2' }).getAttribute('href')).toBe('#source-2')
    const sources = screen.getByRole('region', { name: 'Sources' })
    expect(within(sources).getAllByRole('listitem')).toHaveLength(2)
    expect(document.getElementById('source-1')?.textContent).toContain('Path Parameters')
    expect(document.getElementById('source-1')?.textContent).toContain('fastapi/tutorial/path-params.md')
    expect(screen.getByText('8.4 s')).toBeTruthy()
    expect(screen.getByText('1,234 tokens')).toBeTruthy()
    expect(screen.getByText('$0.0002')).toBeTruthy()

    fireEvent.click(link)
    expect((document.getElementById('source-1') as HTMLDetailsElement).open).toBe(true)
  })

  it('shows the refusal text when found is false', async () => {
    const refusal = 'The FastAPI documentation I searched does not contain enough evidence to answer this.'
    mockApi({
      '/health': healthy,
      '/ask': () => json({ ...answer, text: refusal, found: false, citations: [], tokens: 0, seconds: 0 }),
    })
    render(<App />)
    await askQuestion("How do I turn on FastAPI's built-in rate limiter?")
    expect(await screen.findByRole('heading', { name: 'Not in the docs' })).toBeTruthy()
    expect(screen.getByText(refusal)).toBeTruthy()
    expect(screen.queryByRole('heading', { name: 'Sources' })).toBeNull()
  })

  it.each([
    [429, { detail: 'Too many questions; try again in a minute.' }, /Too many requests in the last minute\. Try again in 60 s\./],
    [503, { detail: 'Answers are off: no model credentials are configured.' }, /Answers are off/],
    [502, { detail: 'The model request failed.' }, /model provider failed to write an answer\. The model request failed\./],
  ])('maps HTTP %i to a clear message with retry', async (status, body, message) => {
    mockApi({
      '/health': healthy,
      '/ask': () =>
        new Response(JSON.stringify(body), {
          status,
          headers: { 'Content-Type': 'application/json', ...(status === 429 ? { 'Retry-After': '60' } : {}) },
        }),
    })
    render(<App />)
    await askQuestion()
    expect(await screen.findByText(message, { selector: 'p:not([role=status])' })).toBeTruthy()
    expect(screen.getByRole('button', { name: 'Try again' })).toBeTruthy()
    expect(screen.getByRole('button', { name: 'Search the docs instead' })).toBeTruthy()
  })

  it('shows a 422 validation error whose detail is a list', async () => {
    mockApi({
      '/health': healthy,
      '/ask': () =>
        json(
          { detail: [{ loc: ['body', 'question'], msg: 'String should have at most 1000 characters', type: 'x' }] },
          422,
        ),
    })
    render(<App />)
    await askQuestion()
    expect(
      await screen.findByText('The question was not accepted: question: String should have at most 1000 characters', {
        selector: 'p:not([role=status])',
      }),
    ).toBeTruthy()
  })

  it('falls back to search and shows ranked passages without raw scores', async () => {
    const fetchMock = mockApi({
      '/health': healthy,
      '/ask': () => json({ detail: 'Answers are off: no model credentials are configured.' }, 503),
      '/search': (url) => {
        expect(url.searchParams.get('q')).toBe('cors')
        expect(url.searchParams.get('k')).toBe('5')
        return json([
          {
            id: 'c1',
            source: 'fastapi/tutorial/cors.md',
            heading: 'CORS',
            text: 'allow_origins\n{* ../../docs_src/cors/tutorial001.py hl[2:6] *}',
            score: 6.02,
            method: 'rerank',
          },
        ])
      },
    })
    render(<App />)
    await askQuestion('cors')
    fireEvent.click(await screen.findByRole('button', { name: 'Search the docs instead' }))
    expect(await screen.findByRole('heading', { name: 'Top 1 passages' })).toBeTruthy()
    expect(screen.getByText('fastapi/tutorial/cors.md')).toBeTruthy()
    expect(screen.queryByText(/6\.02/)).toBeNull()
    const text = document.querySelector('.passage')?.textContent
    expect(text).toBe('allow_origins\n[code example not included]')
    expect(fetchMock).toHaveBeenCalledTimes(3)
  })

  it('search mode calls /search directly', async () => {
    mockApi({ '/health': healthy, '/search': () => json([]) })
    render(<App />)
    await screen.findByText('Server ready.')
    fireEvent.click(screen.getByLabelText('Search passages only'))
    fireEvent.change(screen.getByLabelText('Your question about FastAPI'), { target: { value: 'zzz' } })
    fireEvent.click(screen.getByRole('button', { name: 'Search' }))
    expect(await screen.findByRole('heading', { name: 'No passages found' })).toBeTruthy()
  })

  it('renders HTML in model output as text, not markup', async () => {
    const evil = '<img src=x onerror="alert(1)"><b>bold</b> see `<script>` [1] and [9]'
    mockApi({ '/health': healthy, '/ask': () => json({ ...answer, text: evil }) })
    render(<App />)
    await askQuestion()
    await screen.findByRole('heading', { name: 'Answer' })
    const body = document.querySelector('.answer-text')!
    expect(body.querySelector('img, b, script')).toBeNull()
    expect(body.textContent).toContain('<img src=x onerror="alert(1)"><b>bold</b>')
    expect(body.querySelector('code')?.textContent).toBe('<script>')
    // [9] has no matching citation, so it stays plain text
    expect(body.querySelectorAll('a.cite')).toHaveLength(1)
    expect(body.textContent).toContain('[9]')
  })
})
