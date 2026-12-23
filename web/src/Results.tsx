import type { ReactNode } from 'react'
import type { AskResponse, Citation, SearchHit } from './api'

// Model output is untrusted: it is split into React text nodes only, never parsed as HTML.
// Handles what answers actually contain: [n] citation markers, `code` and ``` fences.
// `prefix` keeps source anchors unique when several answers are on the page.
function withCitations(text: string, known: Set<number>, key: string, prefix: string): ReactNode[] {
  return text.split(/(\[\d+\])/).map((part, i) => {
    const n = Number(part.slice(1, -1))
    if (/^\[\d+\]$/.test(part) && known.has(n)) {
      return (
        <a key={`${key}-${i}`} className="cite" aria-label={`Source ${n}`} href={`#${prefix}-source-${n}`} onClick={() => openSource(`${prefix}-source-${n}`)}>
          {n}
        </a>
      )
    }
    return part
  })
}

// PDFs have no headings, so a source is named by how it starts.
const snippet = (text: string) => text.trim().split(/\s+/).slice(0, 7).join(' ')

// The docs reference example files with `{* path *}` lines; that code is not in the corpus,
// so show a plain note instead of the raw marker. Display only: the stored chunk is unchanged.
const passage = (text: string) => text.replace(/^\{\*.*\*\}[ \t]*$/gm, '[code example not included]')

function openSource(id: string) {
  const el = document.getElementById(id)
  if (el instanceof HTMLDetailsElement) el.open = true
}

type TextProps = { text: string; citations: Citation[]; prefix: string }

export function AnswerText({ text, citations, prefix }: TextProps) {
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
                j % 2 === 1 ? <code key={j}>{part}</code> : withCitations(part, known, `${i}-${j}`, prefix),
              )}
          </p>
        ),
      )}
    </div>
  )
}

export function Sources({ citations, prefix }: { citations: Citation[]; prefix: string }) {
  if (citations.length === 0) return null
  return (
    <section aria-labelledby={`${prefix}-sources-title`}>
      <h3 id={`${prefix}-sources-title`}>Sources</h3>
      <ol className="sources">
        {citations.map((c) => (
          <li key={c.n}>
            <details id={`${prefix}-source-${c.n}`} className="card">
              <summary>
                <span className="num">
                  {c.n}
                </span>
                <span className="card-title">{c.heading || snippet(c.text)}</span>
                <span className="path">{c.source}</span>
              </summary>
              <pre className="passage">{passage(c.text)}</pre>
            </details>
          </li>
        ))}
      </ol>
    </section>
  )
}

export function Answer({ data, prefix }: { data: AskResponse; prefix: string }) {
  if (!data.found) {
    return (
      <article className="answer refusal">
        <h2>Not in the document</h2>
        <p>{data.text}</p>
      </article>
    )
  }
  return (
    <article className="answer">
      <h2 className="visually-hidden">Answer</h2>
      <AnswerText text={data.text} citations={data.citations} prefix={prefix} />
      <Sources citations={data.citations} prefix={prefix} />
    </article>
  )
}

export function SearchResults({ hits }: { hits: SearchHit[] }) {
  if (hits.length === 0) {
    return (
      <article className="answer">
        <h2>No passages found</h2>
        <p>Try other words from the document.</p>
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
                <span className="card-title">{h.heading || snippet(h.text)}</span>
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
