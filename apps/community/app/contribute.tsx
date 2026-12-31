"use client";

import { useEffect, useState } from "react";
import {
  api, Account, Content, Detail, Draft, Item, Kind, kinds, Language, languages, message,
  Policy, savedDrafts, saveDraft, deleteDraft, sendDraft,
} from "./client";
import { Recorder } from "./recorder";

const empty: Content = { language: "lep", kind: "audio", text: "", translation: "", target_language: null, provenance: "" };

export function ContributionForm({ account, policy, original, onDone }: {
  account: Account; policy: Policy; original?: Detail; onDone: () => void;
}) {
  const [content, setContent] = useState(original?.content ?? empty);
  const [accepted, setAccepted] = useState(false);
  const [training, setTraining] = useState(false);
  const [file, setFile] = useState<Blob | null>(null);
  const [filename, setFilename] = useState("");
  const [id] = useState(() => original?.id ?? crypto.randomUUID());
  const [pending, setPending] = useState<Draft | null>(null);
  const [revision, setRevision] = useState<number | null>(null);
  const [busy, setBusy] = useState(false);
  const [notice, setNotice] = useState("");
  const [error, setError] = useState("");
  const audio = content.kind === "audio" || content.kind === "pronunciation";
  const document = content.kind === "document";
  const textRequired = ["text", "translation", "pronunciation"].includes(content.kind);

  function choose(blob: Blob | null, name: string) {
    if (blob && blob.size > 12 * 1024 * 1024) { setError("The file exceeds 12 MiB."); return; }
    setFile(blob); setFilename(name); setError("");
  }

  async function perform(offline: boolean) {
    setBusy(true);
    setNotice(""); setError("");
    try {
      if (!accepted) throw new Error("Read and accept the consent before continuing.");
      if ((audio || document) && !file && !original?.attachment) throw new Error("Add a recording or upload a file.");
      const payload = pending ?? {
        id, content, file, filename, owner: account.id,
        consent: { version: policy.version, accepted: true as const, training },
      };
      if (offline) {
        const drafts = await savedDrafts(account.id);
        if (drafts.length >= 5 && !drafts.some(draft => draft.id === id)) throw new Error("Delete or send one of your five device drafts.");
        await saveDraft(payload);
        setNotice("Saved on this device. Send it from Device drafts when you are online.");
        onDone();
      } else {
        setPending(payload);
        if (original) {
          const version = revision ?? (await api<Item>(`/items/${id}/revise`, "POST", {
            version: original.version, content, consent: payload.consent,
          })).version;
          setRevision(version);
          if (file) await api(`/items/${id}/attachment`, "PUT", file, version);
          await api(`/items/${id}/submit`, "POST", { version });
        } else {
          await sendDraft(payload);
          try { await deleteDraft(id); } catch { /* Server submission already succeeded. */ }
        }
        setNotice("Contribution submitted for review.");
        onDone();
      }
    } catch (problem) {
      setError(message(problem));
    } finally {
      setBusy(false);
    }
  }

  return <form className="stack" onSubmit={event => { event.preventDefault(); void perform(false); }}>
    <fieldset disabled={busy || !!pending}>
      <legend>Contribution details</legend>
      <div className="fields">
        <label>Language<select value={content.language} disabled={!!original} onChange={e => setContent({ ...content, language: e.target.value as Language })}>
          {Object.entries(languages).map(([key, name]) => <option key={key} value={key}>{name}</option>)}
        </select></label>
        <label>Contribution type<select value={content.kind} disabled={!!original} onChange={e => {
          setFile(null); setFilename("");
          setContent({ ...content, kind: e.target.value as Kind, translation: "", target_language: null });
        }}>
          {Object.entries(kinds).map(([key, name]) => <option key={key} value={key}>{name}</option>)}
        </select></label>
      </div>
      <label>Source and context <small>Describe when or where you created it, or identify the source and permission. Leave out private contact details.</small>
        <textarea required maxLength={1000} value={content.provenance} onChange={e => setContent({ ...content, provenance: e.target.value })} />
      </label>
      {!document && <label>{content.kind === "pronunciation" ? "Word or phrase spoken" : audio ? "Transcript (optional)" : "Native text"}
        <textarea className="native" lang={content.language} required={textRequired} maxLength={4000} value={content.text}
          onChange={e => setContent({ ...content, text: e.target.value })} />
      </label>}
      {content.kind === "translation" && <>
        <label>Translation language<select required value={content.target_language ?? ""} onChange={e => setContent({ ...content, target_language: e.target.value as Content["target_language"] })}>
          <option value="">Choose a language</option><option value="eng">English</option><option value="hin">Hindi</option>
        </select></label>
        <label>Translation<textarea required maxLength={4000} value={content.translation} onChange={e => setContent({ ...content, translation: e.target.value })} /></label>
      </>}
    </fieldset>
    <fieldset disabled={busy || !!pending}>
      <legend>Informed consent</legend>
      <p>{policy.notice}</p>
      <label className="check"><input required type="checkbox" checked={accepted} onChange={e => {
        setAccepted(e.target.checked);
        if (!e.target.checked) { setFile(null); setFilename(""); setTraining(false); }
      }} /> I agree to contribute under this consent.</label>
      <label className="check"><input type="checkbox" checked={training} disabled={!accepted} onChange={e => setTraining(e.target.checked)} /> Allow private model training with this contribution (optional).</label>
    </fieldset>
    {(audio || document) && accepted && <fieldset disabled={busy || !!pending}>
      <legend>{audio ? "Record or upload audio" : "Upload a document"}</legend>
      {audio && <Recorder selected={file} onRecording={choose} />}
      <label>{audio ? "Audio file" : "Document file"} <small>{audio ? "WAV, MP3, Ogg, WebM or M4A/MP4. Up to three minutes and 12 MiB." : "PDF, PNG, JPEG or WebP. Up to 12 MiB."}</small>
        <input type="file" accept={audio ? ".wav,.mp3,.ogg,.webm,.m4a,.mp4,audio/*" : ".pdf,.png,.jpg,.jpeg,.webp"} onChange={e => {
          const selection = e.target.files?.[0];
          choose(selection ?? null, selection?.name ?? "");
        }} />
      </label>
      {filename ? <p>{filename}</p> : original?.attachment && <p>The current attachment stays with this revision unless you replace it.</p>}
    </fieldset>}
    <div className="actions">
      <button disabled={busy}>{busy ? "Working…" : pending ? "Retry submission" : "Submit for review"}</button>
      {!original && <button type="submit" className="secondary" disabled={busy} onClick={event => {
        const form = event.currentTarget.form;
        event.preventDefault();
        if (form?.reportValidity()) void perform(true);
      }}>Save on this device</button>}
    </div>
    {!original && <small>Save a draft only on a private device. Drafts store text and files in this browser and can be sent or deleted from Device drafts.</small>}
    {notice && <p role="status">{notice}</p>}{error && <p role="alert">{error}</p>}
  </form>;
}

export function DeviceDrafts({ account, onDone }: { account: Account; onDone: () => void }) {
  const [drafts, setDrafts] = useState<Draft[]>([]);
  const [feedback, setFeedback] = useState("");
  const [busy, setBusy] = useState(false);
  useEffect(() => { savedDrafts(account.id).then(setDrafts).catch(error => setFeedback(message(error))); }, [account.id]);

  async function change(draft: Draft, send: boolean) {
    setBusy(true); setFeedback("");
    try {
      if (send) await sendDraft(draft);
      await deleteDraft(draft.id);
      setDrafts(await savedDrafts(account.id));
      setFeedback(send ? "Contribution submitted for review." : "Device draft deleted.");
      if (send) onDone();
    } catch (error) { setFeedback(message(error)); }
    finally { setBusy(false); }
  }

  return <section className="stack">
    <h2>Device drafts</h2>
    {!drafts.length && <p>No drafts are saved on this device.</p>}
    {drafts.map(draft => <article key={draft.id} className="entry">
      <div><strong>{kinds[draft.content.kind]}</strong> · {languages[draft.content.language]}
        <p>{draft.filename || draft.content.text.slice(0, 80)}</p></div>
      <div className="actions"><button disabled={busy} onClick={() => void change(draft, true)}>Send</button>
        <button className="secondary" disabled={busy} onClick={() => void change(draft, false)}>Delete device draft</button></div>
    </article>)}
    {feedback && <p role="status">{feedback}</p>}
  </section>;
}
