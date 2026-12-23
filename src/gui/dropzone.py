"""Drag & drop of files and folders onto parts of the page.

Browsers do not reveal where a dropped file lives on disk, so dropped files are uploaded to the machine
running MRS-Sim (the same machine when it runs locally) and used from there:

    fitting_parameters.mat files / folders -> dataset/uploads/<batch>/<dropped name>/...
    basis sets                              -> src/basis_sets/uploaded/<file name>

Any element becomes a drop target with ``drop_target(element, kind, on_drop)``. Folders are walked
recursively in the browser and only matching files are sent.
"""
import re
import secrets
import time
from pathlib import Path

from fastapi import HTTPException, Request
from nicegui import app, ui

from .state import BASIS_DIR, REPO

UPLOAD_ROOT = REPO / 'dataset' / 'uploads'
KINDS = {  # kind -> (pattern for dropped files, pattern for files inside dropped folders or '' to ignore folders)
    'fits': (r'\.mat$', r'(fitting_parameters|desc-fitparams.*)\.mat$'),
    'basis': (r'\.mat$', ''),
}

JS = r'''
<script>
(() => {
  if (window.__mrsDrop) return; window.__mrsDrop = true;
  const zoneOf = (e) => e.target.closest ? e.target.closest('[data-drop]') : null;
  const clear = () => document.querySelectorAll('.drop-hover').forEach(z => z.classList.remove('drop-hover'));
  const isFiles = (e) => e.dataTransfer && Array.from(e.dataTransfer.types || []).includes('Files');
  document.addEventListener('dragover', (e) => {
    if (!isFiles(e)) return;
    e.preventDefault();                       // never let the browser open a dropped file
    const z = zoneOf(e); clear();
    if (z) { z.classList.add('drop-hover'); e.dataTransfer.dropEffect = 'copy'; }
    else e.dataTransfer.dropEffect = 'none';
  });
  document.addEventListener('dragleave', (e) => { if (!e.relatedTarget) clear(); });
  const readAll = (reader) => new Promise((res, rej) => {
    const out = []; const next = () => reader.readEntries(b => { if (!b.length) res(out); else { out.push(...b); next(); } }, rej);
    next();
  });
  const fileOf = (entry) => new Promise((res, rej) => entry.file(res, rej));
  async function walk(entry, path, reDir, out) {
    if (entry.isFile) { if (reDir.test(entry.name)) out.push([path + entry.name, await fileOf(entry)]); return; }
    for (const c of await readAll(entry.createReader())) await walk(c, path + entry.name + '/', reDir, out);
  }
  document.addEventListener('drop', async (e) => {
    if (!isFiles(e)) return;
    e.preventDefault(); clear();
    const z = zoneOf(e); if (!z) return;
    const kind = z.dataset.drop, reFile = new RegExp(z.dataset.accept, 'i');
    const reDir = z.dataset.acceptDir ? new RegExp(z.dataset.acceptDir, 'i') : null;
    const items = Array.from(e.dataTransfer.items || []).filter(i => i.kind === 'file');
    const entries = items.map(i => (i.webkitGetAsEntry && i.webkitGetAsEntry()) || {plain: i.getAsFile()});
    const roots = [], files = [], skipped = [];
    for (const en of entries) {
      if (en.plain) {                          // no file-system entry (e.g. some browsers): plain file only
        if (en.plain && reFile.test(en.plain.name)) { roots.push({name: en.plain.name, dir: false}); files.push([en.plain.name, en.plain]); }
        else if (en.plain) skipped.push(en.plain.name);
      } else if (en.isDirectory) {
        if (!reDir) { skipped.push(en.name + '/'); continue; }
        const found = []; await walk(en, '', reDir, found);
        if (found.length) { roots.push({name: en.name, dir: true}); files.push(...found); } else skipped.push(en.name + '/');
      } else if (reFile.test(en.name)) { roots.push({name: en.name, dir: false}); files.push([en.name, await fileOf(en)]); }
      else skipped.push(en.name);
    }
    z.dispatchEvent(new CustomEvent('mrs-drop-start', {detail: {n: files.length, skipped}}));
    if (!files.length) { z.dispatchEvent(new CustomEvent('mrs-drop', {detail: {batch: null, roots, skipped, failed: []}})); return; }
    const r = await fetch('/gui-upload/batch?kind=' + kind, {method: 'POST'});
    const batch = (await r.json()).batch, failed = [];
    for (const [rel, f] of files) {
      const q = new URLSearchParams({kind, batch, rel});
      try { const u = await fetch('/gui-upload?' + q, {method: 'POST', body: f}); if (!u.ok) failed.push(rel); }
      catch (err) { failed.push(rel); }
    }
    z.dispatchEvent(new CustomEvent('mrs-drop', {detail: {batch, roots, skipped, failed}}));
  });
})();
</script>
<style>
[data-drop] { transition: outline-color .1s; outline: 2px dashed transparent; outline-offset: 3px; }
[data-drop].drop-hover { outline-color: var(--accent); background-color: color-mix(in srgb, var(--accent) 8%, transparent); }
</style>
'''


def _safe_rel(rel: str) -> Path:
    parts = [p for p in re.split(r'[\\/]+', rel) if p not in ('', '.')]
    if not parts or any(p == '..' for p in parts):
        raise HTTPException(400, 'bad path')
    return Path(*parts)


def _dest(kind: str, batch: str, rel: str) -> Path:
    if kind not in KINDS or not re.fullmatch(r'[\w-]+', batch or ''):
        raise HTTPException(400, 'bad request')
    r = _safe_rel(rel)
    if kind == 'basis':
        return BASIS_DIR / 'uploaded' / r.name
    return UPLOAD_ROOT / batch / r


def register():
    """Add the upload endpoints (call once before ui.run)."""
    @app.post('/gui-upload/batch')
    async def new_batch(kind: str):
        if kind not in KINDS:
            raise HTTPException(400, 'bad kind')
        return {'batch': time.strftime('%Y%m%d-%H%M%S-') + secrets.token_hex(3)}

    @app.post('/gui-upload')
    async def upload(request: Request, kind: str, batch: str, rel: str):
        dest = _dest(kind, batch, rel)
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(dest.name + '.part')
        with open(tmp, 'wb') as fh:
            async for chunk in request.stream():
                fh.write(chunk)
        tmp.replace(dest)
        return {'ok': True}


def install():
    """Add the drop handling script to the current page."""
    ui.add_body_html(JS)


def drop_target(element, kind: str, on_drop):
    """Make ``element`` accept dropped files of ``kind``; on_drop(paths: list[Path]) gets the uploaded copies
    (one per dropped file or folder)."""
    accept, accept_dir = KINDS[kind]
    element._props['data-drop'] = kind
    element._props['data-accept'] = accept
    if accept_dir:
        element._props['data-accept-dir'] = accept_dir
    element.update()

    def started(e):
        d = _detail(e)
        if d.get('n'):
            ui.notify(f"Copying {d['n']} file{'s' if d['n'] != 1 else ''}…", type='ongoing', timeout=1500)

    async def done(e):
        d = _detail(e)
        if d.get('skipped'):
            ui.notify('Ignored: ' + ', '.join(d['skipped'][:6]) + (' …' if len(d['skipped']) > 6 else ''), type='warning')
        if d.get('failed'):
            ui.notify(f"{len(d['failed'])} file(s) could not be copied.", type='negative')
        if not d.get('batch'):
            return
        paths = []
        for r in d.get('roots', []):
            paths.append(_dest(kind, d['batch'], r['name']))
        res = on_drop(paths)
        if hasattr(res, '__await__'):
            await res

    element.on('mrs-drop-start', started, ['detail'])
    element.on('mrs-drop', done, ['detail'])
    return element


def _detail(e) -> dict:
    a = e.args
    if isinstance(a, dict):
        return a.get('detail', a) or {}
    return {}
