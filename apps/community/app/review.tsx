"use client";

import { useState } from "react";
import { API, api, Account, deleteDraft, Detail, message, statuses } from "./client";

export function ItemDetail({ account, item, onDone }: {
  account: Account; item: Detail; onDone: () => void;
}) {
  const [page, setPage] = useState(1);
  const [text, setText] = useState(item.content?.text ?? "");
  const [translation, setTranslation] = useState(item.content?.translation ?? "");
  const [pages, setPages] = useState<string[]>(Array(item.attachment?.pages ?? 0).fill(""));
  const [decision, setDecision] = useState("approve");
  const [note, setNote] = useState("");
  const [confirmedLanguage, setConfirmedLanguage] = useState(false);
  const [busy, setBusy] = useState(false);
  const [confirmWithdraw, setConfirmWithdraw] = useState(false);
  const [feedback, setFeedback] = useState("");
  const [error, setError] = useState("");
  const canReview = account.role === "reviewer"
    ? ["submitted", "in_review"].includes(item.status)
      && !item.reviews?.some(vote => vote.reviewer === account.id && vote.version === item.version)
    : account.role === "adjudicator" && item.status === "adjudication";
  const fileUrl = `${API}/items/${item.id}/file`;
  const document = item.kind === "document";

  async function act(action: "review" | "withdraw") {
    setBusy(true); setFeedback(""); setError("");
    const approving = decision === "approve";
    try {
      const payload = action === "review"
        ? { version: item.version, decision, note, text: approving && !document ? text : "",
          translation: approving && !document ? translation : "", pages: approving && document ? pages : [],
          language_confirmed: approving && confirmedLanguage }
        : { version: item.version };
      const result = await api<{ status: string }>(`/items/${item.id}/${action}`, "POST", payload);
      if (action === "withdraw") {
        try { await deleteDraft(item.id); } catch { /* The server withdrawal already succeeded. */ }
      }
      setFeedback(statuses[result.status]);
      onDone();
    } catch (problem) { setError(message(problem)); }
    finally { setBusy(false); }
  }

  return <div className="stack">
    {item.content && <section className="stack">
      <h3>Submitted material</h3>
      <p className="wrap">{item.content.provenance}</p>
      {item.content.text && <p className="native wrap" lang={item.language}>{item.content.text}</p>}
      {item.content.translation && <p className="wrap" lang={item.content.target_language === "hin" ? "hi" : "en"}>{item.content.translation}</p>}
      {item.attachment && (document ? <div className="stack">
        <label>Document page<select value={page} onChange={event => setPage(Number(event.target.value))}>
          {pages.map((_, i) => <option key={i} value={i + 1}>Page {i + 1}</option>)}
        </select></label>
        {/* The FastAPI preview is same-origin and requires the review session cookie. */}
        <img className="preview" src={`${fileUrl}?page=${page}`} alt={`Submitted document, page ${page}`} />
      </div> : <audio controls preload="metadata" src={fileUrl} aria-label="Submitted audio" />)}
      <p><small>Consent {item.consent?.policy} · Training {item.consent?.training ? "permitted" : "not permitted"}</small></p>
    </section>}
    {canReview && <form className="stack" onSubmit={event => { event.preventDefault(); void act("review"); }}>
      <fieldset disabled={busy}>
        <legend>{account.role === "adjudicator" ? "Adjudicate disagreement" : "Independent review"}</legend>
        <p>{account.role === "adjudicator"
          ? "Compare both decisions in the audit history and record the final decision."
          : "Verify the language and source context. Judge the material independently and explain your decision."}</p>
        <label>Decision<select value={decision} onChange={event => setDecision(event.target.value)}>
          <option value="approve">Approve</option><option value="correct">Request correction</option><option value="reject">Reject</option>
        </select></label>
        {decision === "approve" && (document ? <>
          <label>Corrected OCR transcription · page {page}
            <textarea lang={item.language} className="native" maxLength={4000} value={pages[page - 1] ?? ""}
              onChange={event => setPages(pages.map((value, i) => i === page - 1 ? event.target.value : value))} />
          </label>
          <small>Use the page selector to fill each page. Leave genuinely blank pages empty.</small>
        </> : <>
          <label>{item.kind === "pronunciation" ? "Validated word or phrase" : "Validated native text or transcription"}
            <textarea lang={item.language} className="native" required maxLength={4000} value={text} onChange={event => setText(event.target.value)} />
          </label>
          {item.kind === "translation" && <label>Validated translation
            <textarea required maxLength={4000} value={translation} onChange={event => setTranslation(event.target.value)} />
          </label>}
        </>)}
        {decision === "approve" && <label className="check">
          <input type="checkbox" required checked={confirmedLanguage} onChange={event => setConfirmedLanguage(event.target.checked)} />
          I verified the stated language using the material and its source context.
        </label>}
        <label>Reason or correction instructions<textarea required maxLength={1000} value={note} onChange={event => setNote(event.target.value)} /></label>
        <button>Record decision</button>
      </fieldset>
    </form>}
    {item.annotation && <section className="stack">
      <h3>Final annotation</h3>
      {item.annotation.text && <p className="native wrap" lang={item.language}>{item.annotation.text}</p>}
      {item.annotation.translation && <p className="wrap">{item.annotation.translation}</p>}
      {item.annotation.pages?.map((value, index) => <div key={index}>
        <h4>Page {index + 1}</h4><p className="native wrap" lang={item.language}>{value || "Blank page"}</p>
      </div>)}
    </section>}
    {(!!item.history?.length || !!item.reviews?.length) && <details open={account.role === "adjudicator" && canReview}>
      <summary>Audit history</summary>
      <ul>
        {item.reviews?.map((vote, i) => {
          const label = vote.decision === "correct" ? "Correction requested" : vote.decision === "approve" ? "Approved" : "Rejected";
          const annotation = JSON.parse(vote.annotation) as NonNullable<Detail["annotation"]>;
          return <li key={i}><strong>{label}, revision {vote.version}</strong>
            <p className="wrap">{vote.note}</p>
            {account.role !== "contributor" && annotation.text && <p className="native wrap" lang={item.language}>{annotation.text}</p>}
            {account.role !== "contributor" && annotation.translation && <p className="wrap">{annotation.translation}</p>}
            {account.role !== "contributor" && annotation.pages?.map((value, index) =>
              <p className="native wrap" lang={item.language} key={index}>Page {index + 1} · {value}</p>)}
          </li>;
        })}
        {item.history?.map((entry, i) => <li key={`event-${i}`}>
          {entry.action.replaceAll("_", " ")} · {statuses[entry.status]} · {new Date(entry.recorded).toLocaleString()}
        </li>)}
      </ul>
    </details>}
    {account.role === "contributor" && item.status !== "withdrawn" && <section className="stack">
      {confirmWithdraw ? <>
        <p>Withdraw this contribution and remove the project-held text and attachment? This cannot be undone.</p>
        <div className="actions"><button className="danger" disabled={busy} onClick={() => void act("withdraw")}>Confirm withdrawal</button>
          <button className="secondary" disabled={busy} onClick={() => setConfirmWithdraw(false)}>Cancel</button></div>
      </> : <div><button className="secondary" onClick={() => setConfirmWithdraw(true)}>Withdraw contribution</button></div>}
    </section>}
    {feedback && <p role="status">{feedback}</p>}{error && <p role="alert">{error}</p>}
  </div>;
}

export function Exports() {
  const [result, setResult] = useState<{ id: string; records: number } | null>(null);
  const [history, setHistory] = useState<{ seq: number; contribution: string; recorded: string; exports: string[] }[] | null>(null);
  const [next, setNext] = useState<number | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  async function run(exporting: boolean, after = 0) {
    setBusy(true); setError("");
    try {
      if (exporting) setResult(await api("/exports", "POST"));
      else {
        const page = await api<{ items: NonNullable<typeof history>; next: number | null }>(`/revocations?after=${after}`);
        setHistory(after ? [...history ?? [], ...page.items] : page.items);
        setNext(page.next);
      }
    } catch (problem) { setError(message(problem)); }
    finally { setBusy(false); }
  }

  return <section className="stack">
    <h2>Dataset manifests</h2>
    <p>Export approved records with private training consent for your assigned languages.</p>
    <div className="actions">
      <button disabled={busy} onClick={() => void run(true)}>Create JSONL manifest</button>
      <button className="secondary" disabled={busy} onClick={() => void run(false)}>Check withdrawals</button>
    </div>
    {result && <p role="status">{result.records} records · <a href={`${API}/exports/${result.id}`}>Download manifest</a></p>}
    {history && <section><h3>Withdrawals</h3>
      {history.length ? <ul>{history.map(row => <li className="wrap" key={row.seq}>
        {row.contribution} · {new Date(row.recorded).toLocaleString()}
        {!!row.exports.length && <p>Revoked manifests · {row.exports.join(", ")}</p>}
      </li>)}</ul> : <p>No withdrawals for your assigned languages.</p>}
      {next !== null && <button disabled={busy} onClick={() => void run(false, next)}>More withdrawals</button>}
    </section>}
    {error && <p role="alert">{error}</p>}
  </section>;
}
