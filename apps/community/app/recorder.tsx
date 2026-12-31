"use client";

import { useEffect, useRef, useState } from "react";
import { message } from "./client";

export function Recorder({ selected, onRecording }: {
  selected: Blob | null; onRecording: (file: Blob, name: string) => void;
}) {
  const recorder = useRef<MediaRecorder | null>(null);
  const stream = useRef<MediaStream | null>(null);
  const timer = useRef<ReturnType<typeof setInterval> | null>(null);
  const mounted = useRef(false);
  const [active, setActive] = useState(false);
  const [elapsed, setElapsed] = useState(0);
  const [error, setError] = useState("");
  const [url, setUrl] = useState("");
  const [waiting, setWaiting] = useState(false);

  useEffect(() => {
    mounted.current = true;
    return () => {
      mounted.current = false;
      if (timer.current) clearInterval(timer.current);
      stream.current?.getTracks().forEach(track => track.stop());
    };
  }, []);
  useEffect(() => {
    if (!selected) { setUrl(""); return; }
    const object = URL.createObjectURL(selected);
    setUrl(object);
    return () => URL.revokeObjectURL(object);
  }, [selected]);

  async function start() {
    setError("");
    setWaiting(true);
    try {
      if (!navigator.mediaDevices?.getUserMedia || !window.MediaRecorder) {
        throw new Error("Recording needs a supported browser on localhost or HTTPS. You can upload a file.");
      }
      const tracks = await navigator.mediaDevices.getUserMedia({ audio: true });
      if (!mounted.current) { tracks.getTracks().forEach(track => track.stop()); return; }
      stream.current = tracks;
      const supported = ["audio/webm;codecs=opus", "audio/mp4", "audio/ogg;codecs=opus"]
        .find(type => MediaRecorder.isTypeSupported(type));
      const device = new MediaRecorder(tracks, supported ? { mimeType: supported } : undefined);
      recorder.current = device;
      const pieces: Blob[] = [];
      let bytes = 0;
      let failed = false;
      device.ondataavailable = event => {
        if (event.data.size === 0 || failed) return;
        bytes += event.data.size;
        if (bytes > 12 * 1024 * 1024) {
          failed = true;
          if (device.state === "recording") device.stop();
          if (mounted.current) setError("The recording exceeded 12 MiB. Try a shorter recording.");
        } else {
          pieces.push(event.data);
        }
      };
      device.onerror = () => {
        failed = true;
        tracks.getTracks().forEach(track => track.stop());
        if (timer.current) clearInterval(timer.current);
        if (mounted.current) { setActive(false); setError("The recording failed. Try again or upload a file."); }
      };
      device.onstop = () => {
        tracks.getTracks().forEach(track => track.stop());
        if (timer.current) clearInterval(timer.current);
        if (!mounted.current) return;
        setActive(false);
        if (failed || !pieces.length) return;
        const type = device.mimeType.split(";")[0];
        const extension = type.includes("mp4") ? "m4a" : type.includes("ogg") ? "ogg" : "webm";
        onRecording(new Blob(pieces, { type }), `recording.${extension}`);
      };
      device.start(1000);
      setActive(true);
      setElapsed(0);
      const started = Date.now();
      timer.current = setInterval(() => {
        const seconds = Math.floor((Date.now() - started) / 1000);
        if (seconds >= 175 && device.state === "recording") device.stop();
        setElapsed(seconds);
      }, 1000);
    } catch (problem) {
      stream.current?.getTracks().forEach(track => track.stop());
      if (mounted.current) setError(message(problem));
    } finally {
      if (mounted.current) setWaiting(false);
    }
  }

  return <div className="record">
    {active
      ? <button type="button" onClick={() => recorder.current?.stop()}>Stop recording · {elapsed}s</button>
      : <button type="button" className="secondary" disabled={waiting} onClick={start}>{waiting ? "Waiting for microphone…" : "Start recording"}</button>}
    {error && <p role="alert">{error}</p>}
    {url && <audio controls src={url} aria-label="Preview your recording" />}
  </div>;
}
