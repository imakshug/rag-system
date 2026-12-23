// Numbers copied from README.md (measured results); keep them in sync with it.
export function About() {
  return (
    <aside className="about" aria-labelledby="about-title">
      <h2 id="about-title">How it works</h2>
      <ol className="steps">
        <li>Your question is matched against 1,358 passages from 155 FastAPI doc pages, by meaning and by keywords.</li>
        <li>A local reranker keeps the five best passages.</li>
        <li>The model answers only from those passages and cites them; citations are checked against what was retrieved.</li>
        <li>If the passages do not support an answer, it refuses instead of guessing.</li>
      </ol>

      <h2>Measured results</h2>
      <dl className="stats">
        <div>
          <dt>Recall@5, held-out</dt>
          <dd>0.800</dd>
          <dd className="note">12 of 15 questions found the right passage</dd>
        </div>
        <div>
          <dt>MRR, held-out</dt>
          <dd>0.586</dd>
        </div>
        <div>
          <dt>Unanswerable questions refused</dt>
          <dd>12 / 12</dd>
        </div>
        <div>
          <dt>Per answer</dt>
          <dd>about 9.5 s</dd>
          <dd className="note">about $0.0002</dd>
        </div>
      </dl>
      <p className="small">
        Settings were tuned on 35 dev questions, then checked once on 15 held-out ones. Small samples: one
        question moves Recall@5 by about 7 points.{' '}
        <a href="https://github.com/imakshug/rag-system#results">Full results</a>
      </p>
    </aside>
  )
}
