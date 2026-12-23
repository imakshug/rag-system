import type { ReactNode } from 'react'
import { imageUrl } from './api'
import type { AskResponse, Citation, SearchHit } from './api'

// Model output is untrusted: it is split into React text nodes only, never parsed as HTML.
// Handles what answers actually contain: [n] citation markers, **bold**, `code`, ``` fences,
// lists and headings.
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

function inline(text: string, known: Set<number>, key: string, prefix: string): ReactNode[] {
  return text.split(/(`[^`\n]+`|\*\*(?=\S)[^\n]+?(?<=\S)\*\*)/).map((part, i) => {
    const id = `${key}-${i}`
    if (i % 2 === 0) return withCitations(part, known, id, prefix)
    if (part.startsWith('`')) return <code key={id}>{part.slice(1, -1)}</code>
    return <strong key={id}>{inline(part.slice(2, -2), known, id, prefix)}</strong>
  })
}

type Block = { kind: 'p' | 'h' | 'ul' | 'ol'; start: number; items: string[] }

const LIST_ITEM = /^\s*(?:[-*\u2022]|(\d+)[.)])\s+(.*)$/
const HEADING = /^#{1,6}\s+(.*)$/

function toBlocks(text: string): Block[] {
  const blocks: Block[] = []
  let gap = true // a blank line, or the start
  for (const line of text.split('\n')) {
    const last = blocks.at(-1)
    const item = LIST_ITEM.exec(line)
    const heading = HEADING.exec(line)
    if (!line.trim()) {
      gap = true
      continue
    }
    if (item) {
      const kind = item[1] ? 'ol' : 'ul'
      if (last?.kind === kind) last.items.push(item[2])
      else blocks.push({ kind, start: Number(item[1] ?? 1), items: [item[2]] })
    } else if (heading) {
      blocks.push({ kind: 'h', start: 1, items: [heading[1]] })
    } else if (last && last.kind !== 'h' && (!gap || (last.kind !== 'p' && /^\s/.test(line)))) {
      last.items[last.items.length - 1] += `\n${line.trim()}` // the same paragraph or item goes on
    } else {
      blocks.push({ kind: 'p', start: 1, items: [line] })
    }
    gap = false
  }
  return blocks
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

// A preview that cannot be loaded (document expired or deleted) is hidden, not shown broken.
function Preview({ path, label }: { path: string; label: string }) {
  return (
    <img
      className="preview"
      src={imageUrl(path)}
      alt={`Image from ${label}`}
      loading="lazy"
      onError={(e) => (e.currentTarget.hidden = true)}
    />
  )
}

// A picture is its own evidence; the description that was searched stays one click away.
function Evidence({ text, image, label }: { text: string; image?: string | null; label: string }) {
  const body = <pre className="passage">{passage(text)}</pre>
  if (!image) return body
  return (
    <>
      <Preview path={image} label={label} />
      <details className="read-text">
        <summary>What the AI read in this image</summary>
        {body}
      </details>
    </>
  )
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
          toBlocks(block).map(({ kind, start, items }, j) => {
            const key = `${i}-${j}`
            if (kind === 'p') return <p key={key}>{inline(items[0], known, key, prefix)}</p>
            if (kind === 'h') {
              return (
                <p key={key}>
                  <strong>{inline(items[0], known, key, prefix)}</strong>
                </p>
              )
            }
            const List = kind
            return (
              <List key={key} start={kind === 'ol' ? start : undefined}>
                {items.map((item, n) => (
                  <li key={n}>{inline(item, known, `${key}-${n}`, prefix)}</li>
                ))}
              </List>
            )
          })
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
              <Evidence text={c.text} image={c.image} label={`${c.source}, ${c.heading}`} />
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
              <Evidence text={h.text} image={h.image} label={`${h.source}, ${h.heading}`} />
            </details>
          </li>
        ))}
      </ol>
    </article>
  )
}
