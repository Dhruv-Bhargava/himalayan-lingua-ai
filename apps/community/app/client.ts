export const API = "/community/api";
export const languages = { lep: "Lepcha", sip: "Bhutia / Drenjongke" };
export const kinds = {
  audio: "Speech recording", text: "Native text", translation: "Translation",
  document: "Document for OCR", pronunciation: "Pronunciation recording",
};
export const statuses: Record<string, string> = {
  draft: "Draft", submitted: "Awaiting review", in_review: "In review",
  adjudication: "Awaiting adjudication", needs_correction: "Correction requested",
  approved: "Approved", rejected: "Rejected", withdrawn: "Withdrawn",
};

export type Language = keyof typeof languages;
export type Kind = keyof typeof kinds;
export type Role = "contributor" | "reviewer" | "adjudicator";
export type Account = { id: string; username: string; role: Role; languages: Language[] };
export type Content = {
  language: Language; kind: Kind; text: string; translation: string;
  target_language: "eng" | "hin" | null; provenance: string;
};
export type Policy = { version: string; notice: string; open_signup: boolean };
export type Draft = {
  id: string; owner: string; content: Content; file: Blob | null; filename: string;
  consent: { version: string; accepted: true; training: boolean };
};
export type Item = {
  id: string; language: Language; kind: Kind; status: string; version: number;
  created: string; updated: string;
};
export type Detail = Item & {
  content: Content | null;
  attachment: { mime: string; bytes: number; pages?: number; seconds?: number } | null;
  annotation: { text?: string; translation?: string; pages?: string[] } | null;
  consent?: { policy: string; training: boolean; accepted: string };
  history?: { version: number; action: string; status: string; recorded: string }[];
  reviews?: { reviewer?: string; decision: string; note: string; version: number; recorded: string; annotation: string }[];
};

export async function api<T>(path: string, method = "GET", data?: unknown, version?: number): Promise<T> {
  const headers: HeadersInit = { "X-Community-Request": "1" };
  let body: string | Blob | undefined;
  if (data instanceof Blob) {
    body = data;
    headers["Content-Type"] = "application/octet-stream";
    headers["X-Draft-Version"] = String(version);
  } else if (data !== undefined) {
    body = JSON.stringify(data);
    headers["Content-Type"] = "application/json";
  }
  const response = await fetch(API + path, { method, body, headers, cache: "no-store" });
  if (!response.ok) {
    const error = await response.json().catch(() => ({}));
    throw new Error(typeof error.detail === "string" ? error.detail : `Request failed (${response.status})`);
  }
  return response.status === 204 ? undefined as T : response.json();
}

export function message(error: unknown) {
  return error instanceof Error ? error.message : "Something went wrong. Try again.";
}

function database(): Promise<IDBDatabase> {
  return new Promise((resolve, reject) => {
    const request = indexedDB.open("hla-community-drafts", 1);
    request.onupgradeneeded = () => {
      request.result.createObjectStore("drafts", { keyPath: "id" }).createIndex("owner", "owner");
    };
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(request.error);
  });
}

async function local<T>(mode: IDBTransactionMode, run: (store: IDBObjectStore) => IDBRequest<T>) {
  const db = await database();
  try {
    return await new Promise<T>((resolve, reject) => {
      const tx = db.transaction("drafts", mode);
      const request = run(tx.objectStore("drafts"));
      tx.oncomplete = () => resolve(request.result);
      tx.onabort = () => reject(tx.error);
      tx.onerror = () => reject(tx.error);
    });
  } finally {
    db.close();
  }
}

export const savedDrafts = (owner: string) => local<Draft[]>("readonly", store => store.index("owner").getAll(owner));
export const saveDraft = (draft: Draft) => local("readwrite", store => store.put(draft));
export const deleteDraft = (id: string) => local("readwrite", store => store.delete(id));

export async function sendDraft(draft: Draft) {
  const { id, content, consent, file } = draft;
  const item = await api<Item>("/items", "POST", { id, content, consent });
  if (item.status === "draft") {
    if (file) await api(`/items/${id}/attachment`, "PUT", file, item.version);
    await api(`/items/${id}/submit`, "POST", { version: item.version });
  }
}
