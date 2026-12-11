// Nota: paste a link or pick an audio file, get piano sheet music as a PDF.
// One page: the form on top, the jobs below (polled while any is working).
import { html, render, useEffect, useRef, useState } from './vendor/preact-htm.js';

const LANG_KEY = 'nota.lang';
const lang = localStorage.getItem(LANG_KEY) === 'tr' ? 'tr' : 'en';
const locale = lang === 'tr' ? 'tr-TR' : 'en-GB';
let strings = {};
const t = (key, ...args) => (strings[key] ?? key).replace(/\{(\d)\}/g, (_, i) => String(args[i] ?? ''));

class ApiError extends Error {
  constructor(code, status = 0) {
    super(code);
    this.code = code;
    this.status = status;
  }
}

async function api(path, options = {}) {
  let res;
  try {
    res = await fetch(`api/${path}`, options);
  } catch {
    throw new ApiError('network');
  }
  if (!res.ok) {
    let code = 'unknown';
    try {
      code = (await res.json()).error || code;
    } catch {}
    throw new ApiError(code, res.status);
  }
  return res.status === 204 ? null : res.json();
}

/** POST a form with upload progress (fetch cannot report it). */
function postForm(path, form, onProgress) {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open('POST', `api/${path}`);
    xhr.upload.onprogress = (e) => e.lengthComputable && onProgress(e.loaded / e.total);
    xhr.onerror = () => reject(new ApiError('network'));
    xhr.onload = () => {
      let body = null;
      try {
        body = JSON.parse(xhr.responseText);
      } catch {}
      if (xhr.status >= 200 && xhr.status < 300) resolve(body);
      else reject(new ApiError(body?.error || 'unknown', xhr.status));
    };
    xhr.send(form);
  });
}

function errorText(code, detail, config) {
  const key = `error_${code}`;
  if (code === 'too_long') return t(key, config?.maxMinutes ?? '');
  if (code === 'too_big') return t(key, config?.maxUploadMb ?? '');
  return key in strings ? t(key) : t('error_unknown');
}

const duration = (seconds) => {
  seconds = Math.max(0, Math.round(seconds));
  const m = Math.floor(seconds / 60);
  const s = String(seconds % 60).padStart(2, '0');
  return `${m}:${s}`;
};
// "F# minor" -> "Fa diyez minör" in Turkish; English stays as the server writes it.
const NOTE_TR = { C: 'Do', D: 'Re', E: 'Mi', F: 'Fa', G: 'Sol', A: 'La', B: 'Si' };
const keyText = (key) => {
  const m = /^([A-G])([#b]?) (major|minor)$/.exec(key || '');
  if (lang !== 'tr' || !m) return key;
  const accidental = m[2] === '#' ? ' diyez' : m[2] === 'b' ? ' bemol' : '';
  return `${NOTE_TR[m[1]]}${accidental} ${m[3] === 'major' ? 'majör' : 'minör'}`;
};
const roughly = (seconds) => (seconds < 60 ? duration(seconds) : `${Math.round(seconds / 60)} min`);
const dateText = (iso) => new Intl.DateTimeFormat(locale, { day: 'numeric', month: 'short', hour: '2-digit', minute: '2-digit' }).format(new Date(iso));

// ---------------------------------------------------------------------------
// Icons (stroke icons, 24px grid)

const Icon = ({ d, size = 20 }) => html`<svg class="icon" width=${size} height=${size} viewBox="0 0 24 24" aria-hidden="true">
  ${d.map((p) => html`<path d=${p} />`)}
</svg>`;
const icons = {
  link: ['M10 14a4 4 0 0 0 5.66 0l3-3a4 4 0 0 0-5.66-5.66l-1 1', 'M14 10a4 4 0 0 0-5.66 0l-3 3a4 4 0 0 0 5.66 5.66l1-1'],
  file: ['M9 18V6l10-2v12', 'M9 18a3 3 0 1 1-3-3 3 3 0 0 1 3 3Z', 'M19 16a3 3 0 1 1-3-3 3 3 0 0 1 3 3Z'],
  trash: ['M4 7h16', 'M10 11v6', 'M14 11v6', 'M6 7l1 12a2 2 0 0 0 2 2h6a2 2 0 0 0 2-2l1-12', 'M9 7V4h6v3'],
  retry: ['M4 12a8 8 0 0 1 14-5.3L20 9', 'M20 4v5h-5', 'M20 12a8 8 0 0 1-14 5.3L4 15', 'M4 20v-5h5'],
  pdf: ['M14 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8Z', 'M14 3v5h5', 'M9 13h6', 'M9 17h6'],
  down: ['M12 4v12', 'M7 11l5 5 5-5', 'M5 20h14'],
};

// ---------------------------------------------------------------------------
// New sheet form

function NewSheet({ config, onCreated }) {
  const [source, setSource] = useState('link');
  const [url, setUrl] = useState('');
  const [file, setFile] = useState(null);
  const [mode, setMode] = useState('melody');
  const [busy, setBusy] = useState(false);
  const [upload, setUpload] = useState(null);
  const [error, setError] = useState('');
  const fileInput = useRef(null);
  const canPaste = !!navigator.clipboard?.readText;

  const paste = async () => {
    try {
      const text = (await navigator.clipboard.readText()).trim();
      if (text) setUrl(text);
    } catch {}
  };

  const submit = async (e) => {
    e.preventDefault();
    setError('');
    const form = new FormData();
    form.append('mode', mode);
    form.append('lang', lang);
    if (source === 'link') {
      if (!url.trim()) return setError(errorText('url_or_file'));
      form.append('url', url.trim());
    } else {
      if (!file) return setError(errorText('url_or_file'));
      if (config && file.size > config.maxUploadMb * 1024 * 1024) return setError(errorText('too_big', '', config));
      form.append('file', file, file.name);
    }
    setBusy(true);
    try {
      const job = await postForm('jobs', form, (f) => setUpload(f));
      setUrl('');
      setFile(null);
      onCreated(job);
    } catch (err) {
      setError(errorText(err.code, '', config));
    } finally {
      setBusy(false);
      setUpload(null);
    }
  };

  return html`<form class="card new" onSubmit=${submit}>
    <h2>${t('newSheet')}</h2>
    <div class="segmented" role="tablist">
      ${[
        ['link', t('sourceLink'), icons.link],
        ['file', t('sourceFile'), icons.file],
      ].map(
        ([key, label, icon]) => html`<button type="button" role="tab" aria-selected=${source === key}
          class=${source === key ? 'on' : ''} onClick=${() => setSource(key)}><${Icon} d=${icon} size=${18} />${label}</button>`,
      )}
    </div>

    ${source === 'link'
      ? html`<div class="field-row">
          <input type="url" inputmode="url" autocomplete="off" autocapitalize="off" spellcheck="false"
            placeholder=${t('linkPlaceholder')} value=${url} onInput=${(e) => setUrl(e.target.value)} />
          ${canPaste && html`<button type="button" class="ghost" onClick=${paste}>${t('paste')}</button>`}
        </div>`
      : html`<div class="file-pick">
          <input ref=${fileInput} type="file" accept="audio/*,video/*,.mp3,.m4a,.wav,.flac,.ogg,.opus,.aac" hidden
            onChange=${(e) => setFile(e.target.files[0] || null)} />
          <button type="button" class=${file ? 'file chosen' : 'file'} onClick=${() => fileInput.current.click()}>
            <${Icon} d=${icons.file} />
            <span>${file ? file.name : t('chooseFile')}</span>
            ${file && html`<small>${t('changeFile')}</small>`}
          </button>
        </div>`}

    <div class="modes">
      ${[
        ['melody', t('modeMelody'), t('modeMelodyHint')],
        ['cover', t('modeCover'), t('modeCoverHint')],
        ['transcribe', t('modeTranscribe'), t('modeTranscribeHint')],
      ].map(
        ([key, label, hint]) => html`<label class=${mode === key ? 'mode on' : 'mode'}>
          <input type="radio" name="mode" value=${key} checked=${mode === key} onChange=${() => setMode(key)} />
          <strong>${label}</strong>
          <span>${hint}</span>
        </label>`,
      )}
    </div>

    ${error && html`<p class="error" role="alert">${error}</p>`}
    <button type="submit" class="primary" disabled=${busy}>
      ${busy ? (upload != null && upload < 1 ? `${t('sending')} ${Math.round(upload * 100)}%` : t('sending')) : t('make')}
    </button>
  </form>`;
}

// ---------------------------------------------------------------------------
// Saving files
//
// In the iPhone home screen app a link to a file leaves the app on a blank page
// with no way back. So files are fetched here and handed to the share sheet
// (Save to Files, AirDrop, WhatsApp...). Browsers that cannot share files get
// a plain download link.

const shareFiles = (() => {
  try {
    return !!navigator.canShare?.({ files: [new File(['x'], 'x.m4a', { type: 'audio/mp4' })] });
  } catch {
    return false;
  }
})();

/** The file name the server would give, from the job's title. */
const fileName = (job, ext) => `${(job.title || '').replace(/[\\/:*?"<>|\u0000-\u001f]+/g, ' ').trim().slice(0, 120) || 'sheet'}.${ext}`;

function SaveButton({ href, name, type, label, preload = false }) {
  const [state, setState] = useState('idle'); // idle, loading, ready (loaded, waiting for a tap)
  const file = useRef(null);
  const loading = useRef(null);

  const load = () => {
    loading.current ||= fetch(href)
      .then((res) => {
        if (!res.ok) throw new ApiError('unknown', res.status);
        return res.blob();
      })
      .then((blob) => (file.current = new File([blob], name, { type })))
      .catch((err) => {
        loading.current = null;
        throw err;
      });
    return loading.current;
  };

  useEffect(() => {
    if (preload && shareFiles) load().catch(() => {});
  }, [preload]);

  if (!shareFiles) {
    return html`<a class="button ghost small" href=${href} download=${name}><${Icon} d=${icons.down} size=${16} />${label}</a>`;
  }

  const click = async () => {
    const waited = !file.current;
    if (waited) {
      setState('loading');
      try {
        await load();
      } catch {
        setState('idle');
        alert(t('error_network'));
        return;
      }
    }
    try {
      await navigator.share({ files: [file.current] });
      setState('idle');
    } catch (err) {
      // Loading took longer than the tap may open the share sheet: one more tap does it.
      if (err.name === 'NotAllowedError' && waited) setState('ready');
      else {
        setState('idle');
        if (err.name !== 'AbortError') alert(t('error_unknown'));
      }
    }
  };

  return html`<button type="button" class=${state === 'ready' ? 'primary small' : 'ghost small'} disabled=${state === 'loading'} onClick=${click}>
    <${Icon} d=${icons.down} size=${16} />${state === 'loading' ? t('preparing') : state === 'ready' ? t('tapToSave') : label}
  </button>`;
}

// ---------------------------------------------------------------------------
// Jobs

function Progress({ job, clock }) {
  const nowSec = Date.now() / 1000 + clock;
  const elapsed = job.stage_started ? nowSec - job.stage_started : 0;
  let fraction = null;
  let left = null;
  if (job.progress != null) fraction = job.progress;
  else if (job.estimate && job.stage_started) {
    fraction = Math.min(0.95, elapsed / job.estimate);
    left = Math.max(0, job.estimate - elapsed);
  }
  const label = job.status === 'queued' ? t('queued') : job.stage ? t(`stage_${job.stage}`) : t('starting');
  return html`<div class="progress">
    <div class="progress-text">
      <span>${label}</span>
      ${job.status === 'running' && job.stage_started &&
      html`<span class="muted">${left != null && left > 5 ? t('aboutLeft', roughly(left)) : t('elapsed', duration(elapsed))}</span>`}
    </div>
    <div class=${fraction == null ? 'bar busy' : 'bar'}>
      <div style=${fraction == null ? '' : `width:${Math.max(2, fraction * 100)}%`}></div>
    </div>
  </div>`;
}

function JobCard({ job, clock, config, onChange }) {
  const [played, setPlayed] = useState(false);
  const [editing, setEditing] = useState(false);
  const name = job.title || job.filename || job.url || '...';
  const active = job.status === 'queued' || job.status === 'running';
  const base = `api/jobs/${job.id}`;

  const remove = async () => {
    if (!confirm(active ? t('confirmCancel') : t('confirmDelete'))) return;
    try {
      await api(`jobs/${job.id}`, { method: 'DELETE' });
    } catch {}
    onChange();
  };
  const retry = async () => {
    try {
      await api(`jobs/${job.id}/retry`, { method: 'POST' });
    } catch (err) {
      alert(errorText(err.code, '', config));
    }
    onChange();
  };

  const facts = [
    { melody: t('modeMelody'), cover: t('modeCover'), transcribe: t('modeTranscribe') }[job.mode],
    job.status === 'done' && job.pages ? (job.pages === 1 ? t('page') : t('pages', job.pages)) : null,
    job.status === 'done' && job.key ? keyText(job.key) : null,
    job.status === 'done' && job.bpm ? t('bpm', job.bpm) : null,
  ].filter(Boolean);

  return html`<li class=${`card job ${job.status}`}>
    <div class="job-head">
      <div class="job-title">
        <strong>${name}</strong>
        <span class="muted">${facts.join(' · ')}</span>
      </div>
      <button class="icon-button" title=${active ? t('cancel') : t('delete')} aria-label=${active ? t('cancel') : t('delete')} onClick=${remove}>
        <${Icon} d=${icons.trash} />
      </button>
    </div>
    ${active && html`<${Progress} job=${job} clock=${clock} />`}
    ${job.status === 'failed' &&
    html`<div class="failed">
      <p class="error">${errorText(job.error, job.detail, config)}</p>
      ${job.detail && html`<p class="detail">${job.detail}</p>`}
      <button class="ghost" onClick=${retry}><${Icon} d=${icons.retry} size=${18} />${t('retry')}</button>
    </div>`}
    ${job.status === 'done' &&
    html`<div class="result">
      <a class="button primary" href=${`${base}/pdf`} target="_blank" rel="noopener"><${Icon} d=${icons.pdf} size=${18} />${t('openPdf')}</a>
      ${job.audio &&
      html`<div class="listen">
        <div class="listen-head">
          <span>${t('listen')}</span>
          <${SaveButton} href=${`${base}/audio`} name=${fileName(job, 'm4a')} type="audio/mp4" label=${t('download')} preload=${played} />
        </div>
        <audio controls preload="none" src=${`${base}/audio`} onPlay=${() => setPlayed(true)}></audio>
      </div>`}
      <details class="more" onToggle=${(e) => e.target.open && setEditing(true)}>
        <summary>${t('forEditing')}</summary>
        <p class="muted">${t('editHint')}</p>
        <div class="downloads">
          <${SaveButton} href=${`${base}/musicxml`} name=${fileName(job, 'musicxml')} type="application/vnd.recordare.musicxml+xml" label=${t('musicxml')} preload=${editing} />
          <${SaveButton} href=${`${base}/midi`} name=${fileName(job, 'mid')} type="audio/midi" label=${t('midi')} preload=${editing} />
        </div>
      </details>
    </div>`}
    <div class="when muted">${dateText(job.created)}</div>
  </li>`;
}

// ---------------------------------------------------------------------------
// App

function App() {
  const [config, setConfig] = useState(null);
  const [jobs, setJobs] = useState(null);
  const [clock, setClock] = useState(0); // server time minus device time, in seconds
  const [offline, setOffline] = useState(false);
  const [, tick] = useState(0);
  const timer = useRef(null);

  const load = async () => {
    clearTimeout(timer.current);
    let busy = false;
    try {
      const data = await api('jobs');
      setJobs(data.jobs);
      setClock(data.now - Date.now() / 1000);
      setOffline(false);
      busy = data.jobs.some((j) => j.status === 'queued' || j.status === 'running');
    } catch {
      setOffline(true);
    }
    if (document.visibilityState === 'visible') timer.current = setTimeout(load, busy ? 2000 : 20000);
  };

  useEffect(() => {
    api('config').then(setConfig).catch(() => {});
    load();
    const onVisible = () => document.visibilityState === 'visible' && load();
    document.addEventListener('visibilitychange', onVisible);
    const second = setInterval(() => tick((n) => n + 1), 1000); // keeps elapsed times moving
    return () => {
      document.removeEventListener('visibilitychange', onVisible);
      clearInterval(second);
      clearTimeout(timer.current);
    };
  }, []);

  const switchLanguage = () => {
    localStorage.setItem(LANG_KEY, lang === 'tr' ? 'en' : 'tr');
    location.reload();
  };

  return html`<main>
    <header>
      <div class="brand">
        <img src="icons/icon.svg" alt="" width="40" height="40" />
        <div>
          <h1>${t('appName')}</h1>
          <p class="muted">${t('tagline')}</p>
        </div>
      </div>
      <button class="ghost small" onClick=${switchLanguage}>${t('language')}</button>
    </header>

    <${NewSheet} config=${config} onCreated=${(job) => {
      setJobs((list) => [job, ...(list || [])]);
      load();
    }} />

    <section>
      <h2>${t('sheets')}</h2>
      ${offline && html`<p class="error">${t('error_network')}</p>`}
      ${jobs && jobs.length === 0 && html`<p class="muted empty">${t('empty')}</p>`}
      <ul class="jobs">
        ${(jobs || []).map((job) => html`<${JobCard} key=${job.id} job=${job} clock=${clock} config=${config} onChange=${load} />`)}
      </ul>
    </section>
  </main>`;
}

async function start() {
  document.documentElement.lang = lang;
  strings = await (await fetch(`strings/${lang}.json`)).json();
  document.title = t('appName');
  render(html`<${App} />`, document.getElementById('app'));
}

start();
