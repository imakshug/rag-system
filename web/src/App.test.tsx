import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import App from './App'
import type { AskResponse } from './api'

type Handler = (url: URL, init?: RequestInit) => Response | Promise<Response>

const json = (body: unknown, status = 200) =>
  new Response(JSON.stringify(body), { status, headers: { 'Content-Type': 'application/json' } })

const healthy: Handler = () => json({ status: 'ok' })

const stored = { id: 'D'.repeat(22), filename: 'notes.md', chunks: 3 }

// Most tests start with a document already open; upload tests clear it first.
beforeEach(() => sessionStorage.setItem('rag.document', JSON.stringify(stored)))

// The status line once the server answers, without and with an open document.
const READY = /^Server ready\.$| is open\.$/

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

function typeAndAsk(q: string) {
  fireEvent.change(screen.getByLabelText('Your question about notes.md'), { target: { value: q } })
  fireEvent.click(screen.getByRole('button', { name: 'Ask' }))
}

async function askQuestion(q = 'How do path parameters work?') {
  await screen.findByText(READY)
  typeAndAsk(q)
}

afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
  sessionStorage.clear()
})

const uploaded = {
  document_id: 'D'.repeat(22),
  filename: 'notes.md',
  status: 'ready',
  done: 0,
  total: 0,
  error: null,
  chunks: 3,
  pages: null,
  overview: null,
}
const documentPath = `/documents/${uploaded.document_id}`
const accepted: Handler = () => json({ ...uploaded, status: 'waiting', chunks: 0 }, 202)

const overview = {
  about: 'Notes about a launch [1].',
  topics: ['launch'],
  summary: 'They say where the code is [1].',
  questions: ['Where is the code?', 'Who has it?', 'When is the launch?'],
  citations: [{ n: 1, id: 'c', source: 'notes.md', heading: 'Notes', text: 'blue folder' }],
}

async function uploadFile(name = 'notes.md') {
  await screen.findByText(READY)
  const input = screen.getByLabelText('Upload a document or image')
  fireEvent.change(input, { target: { files: [new File(['# Notes'], name)] } })
}

describe('App', () => {
  it('shows the warm-up state until /health answers, then runs the queued question', async () => {
    let wake!: () => void
    const fetchMock = mockApi({
      '/health': () => new Promise<Response>((resolve) => (wake = () => resolve(json({ status: 'ok' })))),
      '/ask': () => json(answer),
    })
    render(<App />)
    expect(screen.getByText(/Warming up the server \(first visit/)).toBeTruthy()

    fireEvent.change(screen.getByLabelText('Your question about notes.md'), { target: { value: 'path params?' } })
    fireEvent.keyDown(screen.getByLabelText('Your question about notes.md'), { key: 'Enter' })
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
    expect(link.getAttribute('href')).toBe('#t1-source-1')
    expect(screen.getByRole('link', { name: 'Source 2' }).getAttribute('href')).toBe('#t1-source-2')
    expect(within(screen.getByRole('article')).getAllByRole('listitem')).toHaveLength(2)
    expect(document.getElementById('t1-source-1')?.textContent).toContain('Path Parameters')
    expect(document.getElementById('t1-source-1')?.textContent).toContain('fastapi/tutorial/path-params.md')

    fireEvent.click(link)
    expect((document.getElementById('t1-source-1') as HTMLDetailsElement).open).toBe(true)
    expect(document.activeElement).toBe(document.querySelector('#t1-source-1 summary'))
  })

  it.each<[Partial<AskResponse>, RegExp]>([
    [{ check: 'supported' }, /checked each claim against its source/],
    [{ check: 'partly', unsupported: ['Boil it for **nine** minutes <b>now</b>'] }, /Not backed by the sources shown/],
    [{ check: 'unchecked' }, /were not checked against the sources/],
  ])('says how the claims were checked (%#)', async (fields, message) => {
    mockApi({ '/health': healthy, '/ask': () => json({ ...answer, ...fields }) })
    render(<App />)
    await askQuestion()
    expect(await screen.findByText(message)).toBeTruthy()
    const box = screen.queryByRole('complementary', { name: 'Claim check' })
    expect(box === null).toBe(fields.check === 'supported')
    if (fields.unsupported) expect(box!.querySelector('li')?.textContent).toBe('Boil it for nine minutes <b>now</b>')
  })

  it('does not call a withheld answer "not in the document"', async () => {
    mockApi({ '/health': healthy, '/ask': () => json({ ...answer, text: 'Could not be verified.', found: false, withheld: true, citations: [] }) })
    render(<App />)
    await askQuestion()
    expect(await screen.findByRole('heading', { name: 'Answer not shown' })).toBeTruthy()
  })

  it('says that a summary is not a quote', async () => {
    const [one, two] = answer.citations
    const summary = { ...one, heading: 'Summary of pages 1-12', page: 1, page_end: 12, summary: true }
    mockApi({ '/health': healthy, '/ask': () => json({ ...answer, citations: [summary, two] }) })
    render(<App />)
    await askQuestion()
    const card = (await screen.findByText('Summary of pages 1-12')).closest('details')!
    expect(card.textContent).toContain('It is not a quote.')
    expect(screen.getAllByText(/It is not a quote/)).toHaveLength(1)
  })

  it('names the page of a PDF source and links to it', async () => {
    const [one, two] = answer.citations
    mockApi({
      '/health': healthy,
      '/ask': () => json({ ...answer, citations: [{ ...one, page: 42, page_end: 42 }, { ...two, page: 42, page_end: 43 }] }),
    })
    render(<App />)
    await askQuestion()
    expect(await screen.findByText(/path-params\.md, page 42$/)).toBeTruthy()
    expect(screen.getByText(/path-params\.md, pages 42-43$/)).toBeTruthy()
    const [link] = screen.getAllByText('Open page 42 (new tab)')
    expect(link.getAttribute('href')).toBe(`http://api.test/documents/${stored.id}/file#page=42`)
  })

  describe('streamed answers', () => {
    const encode = (line: object) => new TextEncoder().encode(JSON.stringify(line) + '\n')

    // A response the test writes to by hand.
    function stream() {
      let out!: ReadableStreamDefaultController<Uint8Array>
      const body = new ReadableStream<Uint8Array>({ start: (controller) => void (out = controller) })
      const response = new Response(body, { headers: { 'Content-Type': 'application/x-ndjson' } })
      return { response, send: (line: object) => out.enqueue(encode(line)), out }
    }

    async function ask() {
      const s = stream()
      let calls = 0
      const fetchMock = mockApi({ '/health': healthy, '/ask': () => (calls++ ? json(answer) : s.response) })
      render(<App />)
      await askQuestion()
      s.send({ type: 'text', text: 'Declare **it' })
      s.send({ type: 'text', text: '** <b>here' })
      return { ...s, fetchMock }
    }

    it('shows the draft as unchecked, then replaces it with the answer', async () => {
      const { send, fetchMock } = await ask()
      expect(await screen.findByText('Draft, still being checked against the document')).toBeTruthy()
      const draft = document.querySelector('.draft .answer-text')!
      expect(draft.textContent).toBe('Declare it <b>here')
      expect(screen.queryByRole('heading', { name: 'Answer' })).toBeNull()
      expect(new Headers(fetchMock.mock.calls[1][1]?.headers).get('Accept')).toBe('application/x-ndjson')

      send({ type: 'answer', answer })
      await screen.findByRole('heading', { name: 'Answer' })
      expect(document.querySelector('.draft')).toBeNull()
      expect(screen.getAllByRole('link', { name: 'Source 1' })).toHaveLength(1)
    })

    it('removes a draft that fails the check', async () => {
      const { send } = await ask()
      await screen.findByText(/still being checked/)
      const text = 'The answer could not be verified against the document, so it is not shown.'
      send({ type: 'answer', answer: { ...answer, found: false, citations: [], text } })
      expect(await screen.findByText(text)).toBeTruthy()
      expect(document.body.textContent).not.toContain('Declare')
    })

    it.each([
      ['an error line', (s: ReturnType<typeof stream>) => s.send({ type: 'error', status: 502, detail: 'It stopped.' }), /failed to write an answer\. It stopped\./],
      ['an early end', (s: ReturnType<typeof stream>) => s.out.close(), /connection was lost before the answer was complete/],
      ['a cut connection', (s: ReturnType<typeof stream>) => s.out.error(new TypeError('network')), /connection was lost before the answer was complete/],
    ])('shows %s with Try again, and the retry works', async (_name, end, message) => {
      const s = await ask()
      await screen.findByText(/still being checked/)
      end(s)
      expect(await screen.findByText(message, { selector: 'p:not([role=status])' })).toBeTruthy()
      expect(document.body.textContent).not.toContain('Declare')
      fireEvent.click(screen.getByRole('button', { name: 'Try again' }))
      expect(await screen.findByRole('heading', { name: 'Answer' })).toBeTruthy()
    })
  })

  it('shows the refusal text when found is false', async () => {
    const refusal = 'The FastAPI documentation I searched does not contain enough evidence to answer this.'
    mockApi({
      '/health': healthy,
      '/ask': () => json({ ...answer, text: refusal, found: false, citations: [], tokens: 0, seconds: 0 }),
    })
    render(<App />)
    await askQuestion("How do I turn on FastAPI's built-in rate limiter?")
    expect(await screen.findByRole('heading', { name: 'Not in the document' })).toBeTruthy()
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
    expect(screen.getByRole('button', { name: 'Search the document instead' })).toBeTruthy()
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
      await screen.findByText('The question was not accepted: question: String should have at most 1000 characters (Error 422)', {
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
        expect(url.searchParams.get('document_id')).toBe(stored.id)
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
    fireEvent.click(await screen.findByRole('button', { name: 'Search the document instead' }))
    expect(await screen.findByRole('heading', { name: 'Top 1 passages' })).toBeTruthy()
    expect(screen.getByText('fastapi/tutorial/cors.md')).toBeTruthy()
    expect(screen.queryByText(/6\.02/)).toBeNull()
    const text = document.querySelector('.passage')?.textContent
    expect(text).toBe('allow_origins\n[code example not included]')
    expect(fetchMock).toHaveBeenCalledTimes(3)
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

  it('shows bold, code and lists in an answer', async () => {
    const text = 'Two steps:\n1. Open **FastAPI** [1]\n2. Call `**kwargs`\n\n- one\n- two\n\n### Note\nDone.'
    mockApi({ '/health': healthy, '/ask': () => json({ ...answer, text }) })
    render(<App />)
    await askQuestion()
    await screen.findByRole('heading', { name: 'Answer' })
    const body = document.querySelector('.answer-text')!
    expect(body.innerHTML).not.toMatch(/\*\*(?!kwargs)|###/)
    expect([...body.querySelectorAll('ol > li')].map((li) => li.textContent)).toEqual(['Open FastAPI 1', 'Call **kwargs'])
    expect(body.querySelectorAll('ul > li')).toHaveLength(2)
    expect([...body.querySelectorAll('strong')].map((s) => s.textContent)).toEqual(['FastAPI', 'Note'])
    expect(body.querySelector('li a.cite')).toBeTruthy()
  })

  it('uploads a document, then sends its id with questions and searches', async () => {
    sessionStorage.clear()
    const fetchMock = mockApi({
      '/health': healthy,
      '/documents': (_url, init) => {
        expect(init?.method).toBe('POST')
        expect((init!.body as FormData).get('file')).toBeInstanceOf(File)
        return accepted(_url, init)
      },
      '/ask': (_url, init) => {
        expect(JSON.parse(String(init?.body))).toEqual({ question: 'what?', document_id: uploaded.document_id })
        return json({ detail: 'Answers are off: no model credentials are configured.' }, 503)
      },
      [documentPath]: (_url, init) => (init?.method === 'DELETE' ? new Response(null, { status: 204 }) : json(uploaded)),
      '/search': (url) => {
        expect(url.searchParams.get('document_id')).toBe(uploaded.document_id)
        return json([])
      },
    })
    render(<App />)
    await uploadFile()
    expect(await screen.findByText('(3 sections)')).toBeTruthy()
    expect(screen.getByText('notes.md')).toBeTruthy()
    expect(screen.getByText(/No overview is available/)).toBeTruthy()
    expect(JSON.parse(sessionStorage.getItem('rag.document') ?? '{}').id).toBe(uploaded.document_id)

    fireEvent.change(screen.getByLabelText('Your question about notes.md'), { target: { value: 'what?' } })
    fireEvent.click(screen.getByRole('button', { name: 'Ask' }))
    fireEvent.click(await screen.findByRole('button', { name: 'Search the document instead' }))
    await screen.findByRole('heading', { name: 'No passages found' })
    expect(fetchMock).toHaveBeenCalledTimes(5)
    const view = screen.getByRole('link', { name: 'View document (new tab)' })
    expect(view.getAttribute('href')).toBe(`http://api.test${documentPath}/file`)

    vi.stubGlobal('confirm', () => true)
    fireEvent.click(screen.getByRole('button', { name: 'Delete document' }))
    expect(await screen.findByRole('button', { name: /Drop a document or image here/ })).toBeTruthy()
    expect(fetchMock.mock.calls.at(-1)?.[1]?.method).toBe('DELETE')
    expect(sessionStorage.getItem('rag.document')).toBeNull()
  })

  it('moves focus and says so when a document opens, and when it is closed or deleted', async () => {
    sessionStorage.clear()
    vi.stubGlobal('confirm', () => true)
    mockApi({
      '/health': healthy,
      '/documents': accepted,
      [documentPath]: (_url, init) => (init?.method === 'DELETE' ? new Response(null, { status: 204 }) : json(uploaded)),
    })
    render(<App />)
    await screen.findByText(READY)
    expect(document.activeElement).toBe(document.body) // the first visit leaves focus alone
    for (const close of ['New chat', 'Delete document']) {
      await uploadFile()
      await screen.findByText('notes.md is open.')
      expect(document.activeElement).toBe(screen.getByLabelText('Your question about notes.md'))

      fireEvent.click(screen.getByRole('button', { name: close }))
      const title = await screen.findByRole('heading', { name: 'What do you want to read?' })
      expect(document.activeElement).toBe(title)
    }
  })

  it('gives no two landmarks the same name', async () => {
    sessionStorage.setItem('rag.document', JSON.stringify({ ...stored, overview }))
    mockApi({ '/health': healthy, '/ask': () => json(answer) })
    render(<App />)
    await askQuestion()
    await screen.findByRole('heading', { name: 'Answer' })
    expect(screen.getAllByRole('heading', { name: 'Sources' })).toHaveLength(2)
    expect(screen.queryByRole('region', { name: 'Sources' })).toBeNull()
  })

  it('keeps the document across a reload', async () => {
    sessionStorage.setItem('rag.document', JSON.stringify({ id: uploaded.document_id, filename: 'kept.md', chunks: 2 }))
    mockApi({ '/health': healthy })
    render(<App />)
    expect(await screen.findByLabelText('Your question about kept.md')).toBeTruthy()
  })

  it('keeps the document when deleting fails or is cancelled', async () => {
    const fetchMock = mockApi({
      '/health': healthy,
      [`/documents/${stored.id}`]: () => json({ detail: 'Document storage is unavailable right now.' }, 503),
    })
    render(<App />)
    await screen.findByText(READY)
    vi.stubGlobal('confirm', () => false)
    fireEvent.click(screen.getByRole('button', { name: 'Delete document' }))
    expect(fetchMock).toHaveBeenCalledTimes(1)
    vi.stubGlobal('confirm', () => true)
    fireEvent.click(screen.getByRole('button', { name: 'Delete document' }))
    expect(await screen.findByText(/The document was not deleted/)).toBeTruthy()
    expect(screen.getByText('notes.md')).toBeTruthy()
    expect(sessionStorage.getItem('rag.document')).not.toBeNull()
  })

  it('shows the size limit message for a 413', async () => {
    sessionStorage.clear()
    mockApi({ '/health': healthy, '/documents': () => json({ detail: 'The file is larger than 50 MB.' }, 413) })
    render(<App />)
    await uploadFile()
    expect(await screen.findByText('The file was not accepted: The file is larger than 50 MB. (Error 413)')).toBeTruthy()
    expect(screen.getByRole('button', { name: /Drop a document or image here/ })).toBeTruthy()
  })

  it('shows reading progress, carries on after a reload and can be cancelled', async () => {
    sessionStorage.clear()
    const reading = { ...uploaded, status: 'reading', done: 210, total: 500, chunks: 0 }
    const fetchMock = mockApi({
      '/health': healthy,
      '/documents': accepted,
      [documentPath]: (_url, init) => (init?.method === 'DELETE' ? new Response(null, { status: 204 }) : json(reading)),
    })
    render(<App />)
    await uploadFile()
    expect(await screen.findByText('210 of 500 sections')).toBeTruthy()

    cleanup()
    render(<App />)
    expect(await screen.findByText('210 of 500 sections')).toBeTruthy()
    fireEvent.click(screen.getByRole('button', { name: 'Cancel' }))
    expect(await screen.findByRole('button', { name: /Drop a document or image here/ })).toBeTruthy()
    expect(fetchMock.mock.calls.at(-1)?.[1]?.method).toBe('DELETE')
    expect(sessionStorage.getItem('rag.reading')).toBeNull()
  })

  it('keeps one progress request open at a time and says what it has seen', async () => {
    sessionStorage.clear()
    const asked: (string | null)[] = []
    let answer: (response: Response) => void = () => {}
    mockApi({
      '/health': healthy,
      '/documents': accepted,
      [documentPath]: (url) => {
        asked.push(url.searchParams.get('seen'))
        return new Promise<Response>((resolve) => (answer = resolve))
      },
    })
    const reading = { ...uploaded, status: 'reading', total: 90, chunks: 0 }
    render(<App />)
    await uploadFile()
    await waitFor(() => expect(asked).toEqual([null]))
    answer(json({ ...reading, done: 32, version: 2 }))
    expect(await screen.findByText('32 of 90 sections')).toBeTruthy()
    expect(screen.getByText(/Keep this page open/)).toBeTruthy()
    // The next request leaves at once: a timer would leave the server without CPU.
    await waitFor(() => expect(asked).toEqual([null, '2']), { timeout: 500 })
    answer(json({ ...reading, done: 64, version: 3 }))
    await waitFor(() => expect(asked).toEqual([null, '2', '3']), { timeout: 500 })
    answer(json(uploaded))
    expect(await screen.findByLabelText('Your question about notes.md')).toBeTruthy()
    expect(asked).toHaveLength(3)
  })

  it('does not flood a server that answers at once with nothing new', async () => {
    sessionStorage.clear()
    let calls = 0
    mockApi({
      '/health': healthy,
      '/documents': accepted,
      [documentPath]: () => {
        calls++
        return json({ ...uploaded, status: 'reading', done: 1, total: 9, version: 1 })
      },
    })
    render(<App />)
    await uploadFile()
    await screen.findByText('1 of 9 sections')
    await new Promise((r) => setTimeout(r, 300))
    expect(calls).toBe(2)
  })

  it('shows and applies the size limit the server gives', async () => {
    sessionStorage.clear()
    const fetchMock = mockApi({ '/health': () => json({ status: 'ok', max_upload_mb: 1 }) })
    render(<App />)
    await screen.findByText(READY)
    expect(screen.getByText(/WEBP, up to 1 MB\./)).toBeTruthy()
    const big = new File([new Uint8Array(1_000_001)], 'big.txt')
    fireEvent.change(screen.getByLabelText('Upload a document or image'), { target: { files: [big] } })
    expect(await screen.findByText('The file was not accepted: it is larger than 1 MB.')).toBeTruthy()
    expect(fetchMock).toHaveBeenCalledTimes(1)
  })

  it.each([
    [() => json({ ...uploaded, status: 'failed', error: 'Password-protected PDFs are not supported.' }), /Password-protected PDFs/],
    [() => json({ detail: 'This document was not found.' }, 404), /The server restarted before it finished/],
  ])('says why a document was not read (%#)', async (status, message) => {
    sessionStorage.clear()
    mockApi({ '/health': healthy, '/documents': accepted, [documentPath]: status })
    render(<App />)
    await uploadFile()
    expect(await screen.findByText(message)).toBeTruthy()
    expect(screen.getByRole('button', { name: /Drop a document or image here/ })).toBeTruthy()
  })

  it('asks for a new upload when the document has expired', async () => {
    sessionStorage.setItem('rag.document', JSON.stringify({ id: uploaded.document_id, filename: 'old.md', chunks: 2 }))
    mockApi({
      '/health': healthy,
      '/ask': () => json({ detail: 'This document was not found; it may have expired.' }, 404),
    })
    render(<App />)
    await screen.findByText(READY)
    fireEvent.change(screen.getByLabelText('Your question about old.md'), { target: { value: 'q' } })
    fireEvent.click(screen.getByRole('button', { name: 'Ask' }))
    expect(await screen.findByText(/has expired or was deleted/, { selector: 'p:not([role=status])' })).toBeTruthy()
    expect(screen.getByLabelText('Upload a document to ask a question')).toHaveProperty('disabled', true)
    expect(screen.queryByRole('button', { name: 'Try again' })).toBeNull()
    expect(sessionStorage.getItem('rag.document')).toBeNull()
  })

  it('shows the overview and asks a suggested question', async () => {
    sessionStorage.clear()
    const fetchMock = mockApi({
      '/health': healthy,
      '/documents': accepted,
      [documentPath]: () => json({ ...uploaded, overview }),
      '/ask': () => json(answer),
    })
    render(<App />)
    await uploadFile()
    const panel = await screen.findByRole('region', { name: 'About this document' })
    expect(within(panel).getAllByRole('link', { name: 'Source 1' })[0].getAttribute('href')).toBe('#overview-source-1')
    expect(document.getElementById('overview-source-1')?.textContent).toContain('blue folder')

    fireEvent.click(screen.getByRole('button', { name: 'Where is the code?' }))
    await screen.findByRole('heading', { name: 'Answer' })
    expect(JSON.parse(String(fetchMock.mock.calls[3][1]?.body))).toEqual({
      question: 'Where is the code?',
      document_id: uploaded.document_id,
    })
  })

  it('shows the preview of a cited image and says when images were skipped', async () => {
    sessionStorage.clear()
    const image = `/documents/${uploaded.document_id}/images/1`
    mockApi({
      '/health': healthy,
      '/documents': accepted,
      [documentPath]: () => json({ ...uploaded, images_skipped: 2 }),
      '/ask': () => json({ ...answer, citations: [{ ...answer.citations[0], heading: 'page 1, image 1', image }] }),
    })
    render(<App />)
    await uploadFile()
    expect(await screen.findByText(/Images that could not be read: 2\./)).toBeTruthy()
    expect(screen.getByText(/images are sent to OpenRouter/)).toBeTruthy()
    typeAndAsk('what is pictured?')
    await screen.findByRole('heading', { name: 'Answer' })
    const preview = document.querySelector<HTMLImageElement>('img.preview')!
    expect(preview.getAttribute('src')).toBe(`http://api.test${image}`)
    expect(preview.alt).toContain('page 1, image 1')
    const description = screen.getByText('What the AI read in this image').closest('details')!
    expect(description.open).toBe(false)
    expect(description.textContent).toContain('passage one')
    fireEvent.error(preview)
    expect(preview.hidden).toBe(true)
  })

  it('sends the last turns with a follow-up, keeps them across a reload, and New chat closes the document', async () => {
    const bodies: { question: string; history?: unknown[] }[] = []
    mockApi({
      '/health': healthy,
      '/ask': (_url, init) => {
        bodies.push(JSON.parse(String(init?.body)))
        return json({ ...answer, text: `reply ${bodies.length} ` + 'x'.repeat(3000) })
      },
    })
    render(<App />)
    await screen.findByText(READY)
    for (let i = 1; i <= 6; i++) {
      typeAndAsk(`q${i}`)
      await screen.findByText(new RegExp(`^reply ${i} `))
    }
    expect(bodies[0].history).toBeUndefined()
    expect(bodies[5].history).toHaveLength(4)
    expect(bodies[5].history![0]).toEqual({ question: 'q2', answer: ('reply 2 ' + 'x'.repeat(3000)).slice(0, 2000) })
    expect(screen.getAllByRole('heading', { name: 'Answer' })).toHaveLength(6)

    cleanup()
    render(<App />)
    expect(screen.getAllByRole('heading', { name: 'Answer' })).toHaveLength(6)
    fireEvent.click(screen.getByRole('button', { name: 'New chat' }))
    expect(screen.queryByRole('heading', { name: 'Answer' })).toBeNull()
    expect(screen.queryByRole('heading', { name: 'About this document' })).toBeNull()
    expect(screen.getByRole('heading', { name: 'What do you want to read?' })).toBeTruthy()

    cleanup()
    render(<App />)
    expect(screen.queryByRole('heading', { name: 'Chatting with' })).toBeNull()
    expect(screen.getByRole<HTMLButtonElement>('button', { name: 'New chat' }).disabled).toBe(true)
  })
})
