import type { ReactNode } from 'react'
import type { AskResponse, Citation, SearchHit } from './api'

// Model output is untrusted: it is split into React text nodes only, never parsed as HTML.
// Handles what answers actually contain: [n] citation markers, `code` and ``` fences.
function withCitations(text: string, known: Set<number>, key: string): ReactNode[] {
  return text.split(/(\[\d+\])/).map((part, i) => {
    const n = Number(part.slice(1, -1))
    if (/^\[\d+\]$/.test(part) && known.has(n)) {
      return (
        <a key={`${key}-${i}`} className="cite" aria-label={`Source ${n}`} href={`#source-${n}`} onClick={() => openSource(n)}>
          {n}
        </a>
      )
    }
    return part
  })
}

// The docs reference example files with `{* path *}` lines; that code is not in the corpus,
// so show a plain note instead of the raw marker. Display only: the stored chunk is unchanged.
const passage = (text: string) => text.replace(/^\{\*.*\*\}[ \t]*$/gm, '[code example not included]')

function openSource(n: number) {
  const el = document.getElementById(`source-${n}`)
  if (el instanceof HTMLDetailsElement) el.open = true
}

export function AnswerText({ text, citations }: { text: string; citations: Citation[] }) {
  const known = new Set(citations.map((c) => c.n))
  const blocks = text.split(/```[\w-]*\n?([\s\S]*?)```/)
  return (
    <div className="answer-text">
      {blocks.map((block, i) =>
        i % 2 === 1 ? (
          <pre key={i}>
            <code>{block}</code>
          </pre>
        ) : (
          <p key={i}>
            {block
              .split(/`([^`\n]+)`/)
              .map((part, j) =>
                j % 2 === 1 ? <code key={j}>{part}</code> : withCitations(part, known, `${i}-${j}`),
              )}
          </p>
        ),
      )}
    </div>
  )
}

function Meta({ data }: { data: AskResponse }) {
  return (
    <p className="meta">
      <span>{data.seconds.toFixed(1)} s</span>
      <span>{data.tokens.toLocaleString()} tokens</span>
      {data.cost !== null && <span>${data.cost.toFixed(4)}</span>}
    </p>
  )
}

export function Answer({ data }: { data: AskResponse }) {
  if (!data.found) {
    return (
      <article className="answer refusal">
        <h2>Not in the docs</h2>
        <p>{data.text}</p>
        <p className="hint">
          This is deliberate: when the retrieved passages do not support an answer, it refuses instead of
          guessing. Try rephrasing, or switch to search to see the closest passages.
        </p>
        <Meta data={data} />
      </article>
    )
  }
  return (
    <article className="answer">
      <h2>Answer</h2>
      <AnswerText text={data.text} citations={data.citations} />
      <Meta data={data} />
      {data.citations.length > 0 && (
        <section aria-labelledby="sources-title">
          <h3 id="sources-title">Sources</h3>
          <ol className="sources">
            {data.citations.map((c) => (
              <li key={c.n}>
                <details id={`source-${c.n}`} className="card">
                  <summary>
                    <span className="num">
                      {c.n}
                    </span>
                    <span className="card-title">{c.heading || c.source}</span>
                    <span className="path">{c.source}</span>
                  </summary>
                  <pre className="passage">{passage(c.text)}</pre>
                </details>
              </li>
            ))}
          </ol>
        </section>
      )}
    </article>
  )
}

export function SearchResults({ hits }: { hits: SearchHit[] }) {
  if (hits.length === 0) {
    return (
      <article className="answer">
        <h2>No passages found</h2>
        <p>Try other words, for example the name of the feature or the class you want to use.</p>
      </article>
    )
  }
  return (
    <article className="answer">
      <h2>Top {hits.length} passages</h2>
      <ol className="sources">
        {hits.map((h, i) => (
          <li key={h.id}>
            <details className="card" open={i === 0}>
              <summary>
                <span className="num">
                  {i + 1}
                </span>
                <span className="card-title">{h.heading || h.source}</span>
                {/* Rank only: reranker scores are raw logits, not a 0-1 confidence. */}
                <span className="path">{h.source}</span>
              </summary>
              <pre className="passage">{passage(h.text)}</pre>
            </details>
          </li>
        ))}
      </ol>
    </article>
  )
}
