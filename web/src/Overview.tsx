import type { Overview } from './api'
import { AnswerText, Sources } from './Results'

type Props = {
  overview: Overview | null | undefined
  documentId: string
  onAsk: (question: string) => void
  disabled: boolean
}

export function OverviewPanel({ overview, documentId, onAsk, disabled }: Props) {
  return (
    <section className="overview answer" aria-labelledby="overview-title">
      <h2 id="overview-title">About this document</h2>
      {!overview ? (
        <p className="small">No overview is available for this document. You can still ask questions about it.</p>
      ) : (
        <>
          <AnswerText text={overview.about} citations={overview.citations} prefix="overview" />
          <ul className="topics" aria-label="Topics">
            {overview.topics.map((t, i) => (
              <li key={i}>{t}</li>
            ))}
          </ul>
          <AnswerText text={overview.summary} citations={overview.citations} prefix="overview" />
          <h3>Suggested questions</h3>
          <ul className="suggestions">
            {overview.questions.map((q, i) => (
              <li key={i}>
                <button type="button" className="chip" onClick={() => onAsk(q)} disabled={disabled}>
                  {q}
                </button>
              </li>
            ))}
          </ul>
          <Sources citations={overview.citations} prefix="overview" documentId={documentId} />
        </>
      )}
    </section>
  )
}
