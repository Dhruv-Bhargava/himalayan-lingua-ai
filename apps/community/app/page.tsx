"use client";

import { FormEvent, useCallback, useEffect, useState } from "react";
import { Account, api, Detail, Item, kinds, languages, message, Policy, statuses } from "./client";
import { ContributionForm, DeviceDrafts } from "./contribute";
import { Exports, ItemDetail } from "./review";

type View = "items" | "new" | "drafts" | "exports" | "detail" | "revise";

export default function Community() {
  const [account, setAccount] = useState<Account | null>(null);
  const [policy, setPolicy] = useState<Policy | null>(null);
  const [items, setItems] = useState<Item[]>([]);
  const [detail, setDetail] = useState<Detail | null>(null);
  const [next, setNext] = useState<number | null>(null);
  const [view, setView] = useState<View>("items");
  const [registering, setRegistering] = useState(false);
  const [loading, setLoading] = useState(true);
  const [busy, setBusy] = useState(false);
  const [offline, setOffline] = useState(false);
  const [feedback, setFeedback] = useState("");
  const [error, setError] = useState("");

  const list = useCallback(async (offset = 0) => {
    const result = await api<{ items: Item[]; next: number | null }>(`/items?offset=${offset}`);
    setItems(current => offset ? [...current, ...result.items] : result.items);
    setNext(result.next);
  }, []);

  useEffect(() => {
    let active = true;
    const connectivity = () => setOffline(!navigator.onLine);
    connectivity();
    window.addEventListener("online", connectivity);
    window.addEventListener("offline", connectivity);
    Promise.allSettled([api<Account>("/session"), api<Policy>("/policy")]).then(([sessionResult, consentResult]) => {
      if (!active) return;
      if (sessionResult.status === "fulfilled") {
        setAccount(sessionResult.value);
        list().catch(problem => setError(message(problem)));
      }
      if (consentResult.status === "fulfilled") setPolicy(consentResult.value);
      else setError("Cannot reach the community service. Check the connection and reload.");
      setLoading(false);
    });
    return () => { active = false; window.removeEventListener("online", connectivity); window.removeEventListener("offline", connectivity); };
  }, [list]);

  async function signIn(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setBusy(true); setError("");
    const form = new FormData(event.currentTarget);
    const credentials = { username: form.get("username"), password: form.get("password") };
    try {
      if (registering) await api("/register", "POST", credentials);
      await api("/login", "POST", credentials);
      const signedIn = await api<Account>("/session");
      setPolicy(await api<Policy>("/policy"));
      setAccount(signedIn);
      setView("items");
      await list();
    } catch (problem) { setError(message(problem)); }
    finally { setBusy(false); }
  }

  async function signOut() {
    setBusy(true); setError("");
    try {
      await api("/logout", "POST");
      setAccount(null); setDetail(null); setItems([]); setFeedback(""); setRegistering(false);
    } catch (problem) { setError(message(problem)); }
    finally { setBusy(false); }
  }

  async function open(id: string) {
    setError(""); setBusy(true); setFeedback("");
    try { setDetail(await api<Detail>(`/items/${id}`)); setView("detail"); }
    catch (problem) { setError(message(problem)); }
    finally { setBusy(false); }
  }

  function navigate(destination: View) {
    setView(destination); setError(""); setFeedback("");
    if (destination === "items") list().catch(problem => setError(message(problem)));
  }

  const contributor = account?.role === "contributor";
  const nav = (destination: View, name: string) =>
    <button className="nav" aria-current={view === destination ? "page" : undefined} onClick={() => navigate(destination)}>{name}</button>;

  return <>
    <a className="skip" href="#content">Skip to content</a>
    <header className="top"><div className="shell bar">
      <div><span className="project">Himalayan Lingua AI</span><h1>Community contributions</h1></div>
      {account && <div className="account"><span>{account.username} · {account.role}</span>
        <button className="secondary" disabled={busy} onClick={() => void signOut()}>Sign out</button></div>}
    </div></header>
    <main className="shell stack" id="content">
      {offline && <p role="status" className="banner">Offline. An open contribution form can save a draft on this device.</p>}
      {loading ? <p role="status">Loading…</p> : account ? <>
        <nav aria-label="Community workspace" className="tabs">
          {nav("items", contributor ? "My contributions" : "Review queue")}
          {contributor && nav("new", "New contribution")}
          {contributor && nav("drafts", "Device drafts")}
          {account.role === "adjudicator" && nav("exports", "Dataset manifests")}
        </nav>
        {feedback && <p role="status" className="banner">{feedback}</p>}
        {view === "items" && <section className="stack">
          <h2>{contributor ? "My contributions" : "Review queue"}</h2>
          {!contributor && <p>Assigned languages · {account.languages.map(lang => languages[lang]).join(", ")}</p>}
          {items.length ? <ul className="items">{items.map(item => <li key={item.id}>
            <button className="entry" disabled={busy} onClick={() => void open(item.id)}>
              <strong>{kinds[item.kind]}</strong><span>{languages[item.language]}</span>
              <span className="status">{statuses[item.status]}</span>
              <small>{new Date(item.updated).toLocaleDateString()}</small>
            </button>
          </li>)}</ul> : <p>{contributor ? "You have no contributions yet." : "There are no contributions in your review queue."}</p>}
          {next !== null && <div><button className="secondary" onClick={() => list(next).catch(problem => setError(message(problem)))}>More contributions</button></div>}
        </section>}
        {view === "new" && contributor && policy && <section className="stack">
          <h2>New contribution</h2>
          <ContributionForm key="new" account={account} policy={policy} onDone={() => {
            navigate("items"); setFeedback("Contribution saved. Check My contributions or Device drafts.");
          }} />
        </section>}
        {view === "drafts" && contributor && <DeviceDrafts account={account} onDone={() => list().catch(() => {})} />}
        {view === "exports" && account.role === "adjudicator" && <Exports />}
        {view === "detail" && detail && <section className="stack">
          <div><button className="secondary" onClick={() => navigate("items")}>Back to list</button></div>
          <h2>{kinds[detail.kind]} · {languages[detail.language]}</h2>
          <p className="status">{statuses[detail.status]} · Revision {detail.version}</p>
          {contributor && ["needs_correction", "draft"].includes(detail.status) &&
            <div><button onClick={() => setView("revise")}>{detail.status === "draft" ? "Continue draft" : "Make corrections"}</button></div>}
          <ItemDetail key={`${detail.id}:${detail.version}:${detail.status}`} account={account} item={detail}
            onDone={() => { void open(detail.id); void list().catch(() => {}); }} />
        </section>}
        {view === "revise" && detail && policy && <section className="stack">
          <div><button className="secondary" onClick={() => setView("detail")}>Back to contribution</button></div>
          <h2>Update contribution</h2>
          <ContributionForm key={detail.id} account={account} policy={policy} original={detail} onDone={() => {
            void open(detail.id); void list().catch(() => {});
          }} />
        </section>}
      </> : <section className="signin stack">
        <h2>{registering ? "Create a contributor account" : "Sign in"}</h2>
        <p>Contribute Lepcha and Bhutia recordings, text, translations, pronunciations, and documents.</p>
        <form className="stack" onSubmit={signIn}>
          <label>Username<input name="username" required autoComplete="username" maxLength={40} /></label>
          <label>Password<input name="password" type="password" required minLength={12} maxLength={128}
            autoComplete={registering ? "new-password" : "current-password"} /></label>
          <div className="actions"><button disabled={busy}>{registering ? "Create account" : "Sign in"}</button>
            {policy?.open_signup && <button type="button" className="secondary" onClick={() => { setRegistering(!registering); setError(""); }}>
              {registering ? "Back to sign in" : "Create a contributor account"}
            </button>}</div>
        </form>
      </section>}
      {error && <p role="alert" className="banner error">{error}</p>}
    </main>
  </>;
}
