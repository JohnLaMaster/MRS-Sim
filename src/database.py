"""
The in vivo NMR database (Database/README.md): a published Google Sheet with metabolite chemical shifts,
couplings, T2 values and concentrations from several sources, plus a Citations sheet.

MRS-Sim works from a copy in the repository (Database/snapshot/), refreshed with ``sync()`` (the GUI's
"Sync" button, or ``python -m src.database --sync``). The sheets are read by their layout, not by fixed
column numbers, so new rows, metabolites and sources ("... [n]" in a header) are picked up without code
changes:

* the metabolite sheet has three header rows: section ("Literature", "Values for 3T", "Recommendations"),
  quantity with its source in brackets ("Chemical Shift (ppm) [8]", "T2 [ms] ± STD [11]"), and sub-columns
  ("Low"/"High", regions such as "OCC", or blank for the ± column after a region);
* a row with a name in the first column starts a metabolite; the rows below it are its moieties;
* "－" marks a value a source does not give (shown as missing, never as zero);
* the Citations sheet lists "nucleus, number, reference" rows; DOIs in the reference text are resolved
  to BibTeX at sync time (doi.org), so BibTeX export works offline afterwards.
"""
import argparse
import csv
import html
import io
import json
import re
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DB_DIR = REPO / 'Database'
SNAP = DB_DIR / 'snapshot'
MISSING = {'', '－', '-', '—', 'n.a.', 'na', 'NA'}

SHEET_KEYS = [  # README link title (lower case, substring) -> file name
    ('metabolite descriptions', 'metabolites'), ('nuisance', 'nuisance'), ('scalar coupling', 'coupling'),
    ('t2 and concentration', 't2conc'), ('abbreviations', 'abbreviations'), ('citations', 'citations'),
]
# Quantities offered with a source choice, recognised from the header text
QUANTITIES = [  # key, header test, label, unit
    ('shift', 'chemical shift', 'Chemical shift', 'ppm'),
    ('mult', 'multiplicity', 'Multiplicity', ''),
    ('J', 'scalar coupling', 'J coupling', 'Hz'),
    ('T2', 't2', 'T2', 'ms'),
    ('conc', 'concentration', 'Concentration', 'mM'),
]
# References MRS-Sim adds itself (resolved at sync time like the database's)
BUILTIN_REFS = {
    'mrssim': {'doi': '10.1002/nbm.70130', 'label': 'MRS-Sim', 'why': 'Simulator'},
    'synmrs': {'doi': '10.1002/nbm.70427', 'label': 'Synthetic Data in MRS', 'why': 'MRSsynMRS report'},
    'osprey': {'doi': '10.1016/j.jneumeth.2020.108827', 'label': 'Osprey',
               'why': 'Spectral fitting · Fitted parameter distributions'},
    'augmentrum': {'doi': None, 'label': 'Augmentrum', 'why': 'Gaussian-copula sampling',
                   'bibtex': '@unpublished{LaMaster_Augmentrum,\n  author = {LaMaster, John and others},\n'
                             '  title  = {Augmentrum},\n  note   = {In preparation; replace with the published '
                             'reference},\n  year   = {2027}\n}'},
}


# ---------------------------------------------------------------------------- sync
def sheet_links(readme: Path = DB_DIR / 'README.md') -> list:
    """[(key, title, csv_url, html_url)] from the README's links."""
    out = []
    for title, url in re.findall(r'\[([^\]]+)\]\((https://docs\.google\.com/spreadsheets/[^)]+)\)', readme.read_text()):
        key = next((k for t, k in SHEET_KEYS if t in title.lower()), None)
        if not key:
            continue
        gid = re.search(r'gid=(\d+)', url)
        base = url.split('/pubhtml')[0] + '/pub'
        out.append((key, title, f'{base}?gid={gid.group(1)}&single=true&output=csv' if gid else url, url))
    return out


def _get(url, accept=None, timeout=30) -> bytes:
    req = urllib.request.Request(url, headers={'User-Agent': 'MRS-Sim database sync',
                                               **({'Accept': accept} if accept else {})})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


DOI_RE = re.compile(r'10\.\d{4,9}/\S+')   # old Wiley DOIs contain ()<>;: so stop only at white space


def find_doi(text: str):
    m = DOI_RE.search(text or '')
    return m.group(0).rstrip('.,') if m else None


def fetch_bibtex(doi: str) -> str:
    url = 'https://doi.org/' + urllib.parse.quote(doi, safe='/:()')
    return tidy_bibtex(_get(url, accept='application/x-bibtex', timeout=20).decode('utf-8'))


def _ascii(s: str) -> str:
    return re.sub(r'[^A-Za-z0-9]', '', unicodedata.normalize('NFKD', s).encode('ascii', 'ignore').decode())


def cite_key(bibtex: str, text: str = '') -> str:
    """'Surname_Year' from the entry's first author and year (falls back to the sheet's reference text)."""
    f = dict(_split_fields(bibtex[bibtex.find(',') + 1:bibtex.rfind('}')])) if bibtex else {}
    if re.match(r'\s*(doi|https?:)', text or '', re.I):   # the sheet gives only a DOI
        text = ''
    author = f.get('author') or text
    surname = author.split(',')[0].split(' and ')[0].strip()
    if ',' not in author and ' and ' not in author and ' ' in surname:   # "Karl Landheer" -> Landheer
        surname = surname.split()[-1]
    year = re.search(r'(19|20)\d\d', f.get('year') or text or '')
    return f"{_ascii(surname) or 'ref'}_{year.group(0) if year else 'nd'}"


def text_bibtex(key: str, text: str) -> str:
    """BibTeX from an APA-like reference without a DOI: 'Authors (Year). Title. Rest.'"""
    m = re.match(r'(?P<a>.+?)\s*\((?P<y>\d{4})\)\.\s*(?P<t>[^.]+(?:\.\s*(?:Second|Third|\w+) Edition)?)\.\s*(?P<r>.*)',
                 text)
    if m and re.search(r'\.\s+\w{3,}', m['a']):   # the title went into the authors
        m = None
    if not m:   # "Author. Title. (Year). Rest."
        m = re.match(r'(?P<a>[^.]+)\.\s+(?P<t>.+?)\.?\s*\((?P<y>\d{4})\)\.?\s*(?P<r>.*)', text)
    if not m:
        return f'@misc{{{key},\n  note = {{{text}}}\n}}'
    authors = ' and '.join(a.strip() for a in re.split(r',\s*(?:&\s*)?(?=[^,]+,\s*[A-Z]\.)|\s*&\s*', m['a'])
                           if a.strip())
    rest = m['r'].strip().rstrip('.')
    kind = ('book' if re.search(r'Wiley|Press|Springer|Elsevier', rest) else
            'unpublished' if re.search(r'unpublished', rest, re.I) else 'misc')
    pub = 'publisher' if kind == 'book' else 'note'
    return (f'@{kind}{{{key},\n  author = {{{authors}}},\n  title = {{{m["t"].strip()}}},\n'
            f'  year = {{{m["y"]}}},\n  {pub} = {{{rest}}}\n}}')


def _split_fields(body: str) -> list:
    """'a={x}, b=2' -> [('a', 'x'), ('b', '2')], brace-aware."""
    fields, i, n = [], 0, len(body)
    while i < n:
        m = re.compile(r'\s*,?\s*([\w-]+)\s*=\s*').match(body, i)
        if not m:
            break
        name, i = m.group(1), m.end()
        if i < n and body[i] == '{':
            depth, j = 0, i
            while j < n:
                depth += body[j] == '{'
                depth -= body[j] == '}'
                j += 1
                if depth == 0:
                    break
            value, i = body[i + 1:j - 1], j
        else:
            j = i
            while j < n and body[j] not in ',}':
                j += 1
            value, i = body[i:j].strip(), j
        fields.append((name, value))
    return fields


def tidy_bibtex(raw: str, key: str = None) -> str:
    """One field per line, HTML entities and tags removed; optionally a new key."""
    raw = html.unescape(re.sub(r'</?(sub|sup|i|b)>', '', raw.strip()))
    raw = raw.translate({0x2010: '-', 0x2011: '-', 0x2012: '-', 0x00A0: ' '})   # Crossref hyphens break pdflatex
    m = re.match(r'@(\w+)\s*\{\s*([^,]+),(.*)\}\s*$', raw, re.S)
    if not m:
        return raw
    kind, old, body = m.groups()
    fields = _split_fields(body)
    width = max((len(f) for f, _ in fields), default=0)
    lines = [f'@{kind}{{{key or old.strip()},']
    lines += [f'  {f:<{width}} = {{{v}}},' for f, v in fields]
    lines[-1] = lines[-1].rstrip(',')
    return '\n'.join(lines + ['}'])


def bib_key(bibtex: str) -> str:
    m = re.match(r'@\w+\{([^,]+),', bibtex.strip())
    return m.group(1) if m else ''


def _doi_of(bibtex: str):
    m = re.search(r'^\s*doi\s*=\s*\{([^}]+)\}', bibtex, re.I | re.M)
    return m.group(1).strip().lower() if m else None


def sync(log=print, refresh=False) -> dict:
    """Download every sheet and resolve the DOIs not resolved before (all of them with refresh=True);
    write Database/snapshot/. Returns the meta record."""
    SNAP.mkdir(parents=True, exist_ok=True)
    meta = {'synced': time.strftime('%Y-%m-%d %H:%M'), 'sheets': {}, 'citations': {}, 'builtin': {}}
    for key, title, csv_url, html_url in sheet_links():
        log(f'downloading {title}')
        data = _get(csv_url)
        (SNAP / f'{key}.csv').write_bytes(data)
        meta['sheets'][key] = {'title': title, 'url': html_url,
                               'rows': sum(1 for _ in csv.reader(io.StringIO(data.decode('utf-8'))))}
        if key == 'metabolites':
            try:
                meta['sheets'][key]['name_lines'] = sheet_name_lines(html_url, data.decode('utf-8'))
            except Exception as e:  # noqa: BLE001  (the names are then broken at their double spaces only)
                log(f'metabolite name line breaks not read: {e}')
    bib = []
    cites = parse_citations()

    known = {} if refresh else {_doi_of(b): b for b in bibliography().values() if _doi_of(b)}

    def resolve(c):
        if not c['doi']:
            return None, None
        if c['doi'].lower() in known:   # resolved at an earlier sync: DOI metadata does not change
            return known[c['doi'].lower()], None
        for attempt in range(4):
            try:
                return fetch_bibtex(c['doi']), None
            except urllib.error.HTTPError as e:
                if e.code != 429 or attempt == 3:
                    return None, f'[{c["n"]}] DOI {c["doi"]}: {e}'
                time.sleep(2 ** attempt + 1)   # doi.org rate limit
            except Exception as e:  # noqa: BLE001
                return None, f'[{c["n"]}] DOI {c["doi"]}: {e}'

    todo = [c for c in cites if c['doi'] and c['doi'].lower() not in known]
    log(f'resolving {len(todo)} new DOIs' + (f' ({len(known)} known)' if known else ''))
    with ThreadPoolExecutor(3) as ex:
        resolved = list(ex.map(resolve, cites))
    for c, (b, err) in zip(cites, resolved):
        if err:
            log(err)
        key = f'db{c["slug"]}_{cite_key(b, c["text"])}'
        if b:
            b = tidy_bibtex(b, key)
        elif c['doi'] and re.match(r'\s*(doi|https?:)', c['text'], re.I):   # unresolved: retried next sync
            b = f'@misc{{{key},\n  doi = {{{c["doi"]}}},\n  url = {{https://doi.org/{c["doi"]}}}\n}}'
        else:   # no DOI (book, unpublished)
            b = text_bibtex(key, c['text'])
        bib.append(b)
        meta['citations'][c['n']] = {'nucleus': c['nucleus'], 'text': c['text'], 'doi': c['doi'], 'key': key}
    for k, r in BUILTIN_REFS.items():
        b = r.get('bibtex')
        if r.get('doi') and not refresh and r['doi'].lower() in known:   # keep the snapshot's entry
            b = known[r['doi'].lower()]
        elif r.get('doi'):
            try:
                b = fetch_bibtex(r['doi'])
                b = tidy_bibtex(b, cite_key(b))
            except Exception as e:  # noqa: BLE001
                log(f'{r["label"]}: {e}')
        if b:
            bib.append(b)
            meta['builtin'][k] = bib_key(b)
    # JTL 29.12.26: entries already in references.bib are kept verbatim and in their order, so hand edits
    # survive a sync (with refresh=False); only entries with new keys are appended
    old = {} if refresh else bibliography()
    new = {bib_key(b): b for b in bib}
    bib = list(old.values()) + [b for k, b in new.items() if k not in old]
    (SNAP / 'references.bib').write_text('\n\n'.join(bib) + '\n')
    (SNAP / 'meta.json').write_text(json.dumps(meta, indent=1, ensure_ascii=False))
    load.cache = None
    log(f'synced {len(meta["sheets"])} sheets and {len(bib)} references')
    return meta


# ---------------------------------------------------------------------------- name line breaks
# The sheet's name column wraps (column width, Times New Roman bold 11 pt); runs of spaces and "- " are how the
# names are laid out there. The CSV export has no line breaks, so at sync time the wrap is reproduced from the
# published HTML's column width with Times New Roman (or the metric-compatible Liberation Serif) and stored in
# meta.json; other machines then need no fonts.
SERIF_BOLD = ['/usr/share/fonts/truetype/msttcorefonts/timesbd.ttf', '/usr/share/fonts/truetype/liberation2/LiberationSerif-Bold.ttf',
              '/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf', '/Library/Fonts/Times New Roman Bold.ttf',
              '/System/Library/Fonts/Supplemental/Times New Roman Bold.ttf', 'C:/Windows/Fonts/timesbd.ttf']


def _measure(size_pt: float):
    try:
        from PIL import ImageFont
        path = next(p for p in SERIF_BOLD if Path(p).exists())
        f = ImageFont.truetype(path, size=round(size_pt * 96 / 72 * 4))
        return lambda t: f.getlength(t) / 4
    except Exception:  # noqa: BLE001  (no font: about 0.52 em per character)
        return lambda t: len(t) * size_pt * 96 / 72 * 0.52


def wrap_name(text: str, width_px: float = None, measure=None) -> list:
    """Lines of a name as the sheet shows it: a run of two or more spaces is a line break; each part is then
    word-wrapped to the column width ("Glycerophospho- choline" breaks after the hyphen when it does not fit)."""
    parts = [p.strip() for p in re.split(r'\s{2,}', text.strip()) if p.strip()]
    if not width_px or measure is None:
        return parts
    lines = []
    for part in parts:
        cur = ''
        for word in part.split(' '):
            if cur and measure(cur + ' ' + word) > width_px:
                lines.append(cur)
                cur = word
            else:
                cur = f'{cur} {word}' if cur else word
        if cur:
            lines.append(cur)
    return lines


def sheet_name_lines(html_url: str, csv_text: str) -> dict:
    """{name: [lines]} for the metabolite sheet, from its published column width and font."""
    base = html_url.split('/pubhtml')[0]
    gid = re.search(r'gid=(\d+)', html_url)
    page = _get(f'{base}/pubhtml/sheet?headers=false&gid={gid.group(1)}').decode('utf-8')
    widths = [int(w) for w in re.findall(r'<col style="width:(\d+)px;"', page)]
    first = re.search(r'<td class="(s\d+)"[^>]*>N-acetylaspartate', page) or re.search(r'<td class="(s\d+)"[^>]*rowspan', page)
    size, pad = 11.0, 6
    if first:
        css = re.search(r'\.' + first.group(1) + r'\{([^}]*)\}', page)
        if css:
            m = re.search(r'font-size:([\d.]+)pt', css.group(1))
            size = float(m.group(1)) if m else size
            p = re.search(r'padding:\s*\d+px\s+(\d+)px\s+\d+px\s+(\d+)px', css.group(1))
            pad = int(p.group(1)) + int(p.group(2)) if p else pad
    width = (widths[0] if widths else 161) - pad - 1
    measure = _measure(size)
    names = {r[0] for r in list(csv.reader(io.StringIO(csv_text)))[3:] if r and r[0].strip()}
    return {n: wrap_name(n, width, measure) for n in names}


# ---------------------------------------------------------------------------- parsing
def _rows(key: str) -> list:
    p = SNAP / f'{key}.csv'
    if not p.exists():
        return []
    with open(p, newline='', encoding='utf-8') as f:
        return list(csv.reader(f))


def _num(v):
    """First number in a cell, or None ('0.5 (total)' -> 0.5; '－' -> None)."""
    if v is None or v.strip() in MISSING:
        return None
    m = re.search(r'[-−]?\d+(?:\.\d+)?', v.replace(',', '.'))
    return float(m.group(0).replace('−', '-')) if m else None


def _clean(v):
    v = (v or '').strip()
    return None if v in MISSING else re.sub(r'\s+', ' ', v)


def parse_citations() -> list:
    out = []
    rows = _rows('citations')
    # JTL 30.12.26: an optional column headed "B0" (e.g. "B0 [T]") gives the field strength of a source's values
    b0_col = next((j for r in rows[:3] for j, x in enumerate(r) if re.match(r'^\s*B0\b', x or '')), None)
    for r in rows:
        if len(r) < 3 or not re.match(r'^\d+(\+\d+)?$', (r[1] or '').strip()):
            continue
        n = r[1].strip()
        parent = next((o for o in out if o['n'] == n.split('+')[0]), None)   # 12+2 inherits 12's nucleus
        b0 = re.search(r'\d+(\.\d+)?', r[b0_col]) if b0_col is not None and b0_col < len(r) else None
        out.append({'n': n, 'slug': n.replace('+', 'p'),
                    'nucleus': r[0].strip() or (parent['nucleus'] if parent else None),
                    'text': r[2].strip(), 'doi': find_doi(r[2]),
                    'b0': float(b0.group()) if b0 else (parent or {}).get('b0')})
    return out


def variant_b0(v: dict):
    """The field strength (T) of a variant's values from the Citations sheet's B0 column, or None."""
    src = (v or {}).get('source') or ''
    if not src or src.startswith('rec'):
        return None
    cites = {c['n']: c for c in load()['citations']}
    vals = {cites[n]['b0'] for n in source_refs(src) if n in cites and cites[n].get('b0')}
    return vals.pop() if len(vals) == 1 else None


def _source_of(header: str):
    """'T2 [ms] ± STD [11]' -> ('T2 [ms] ± STD', '11'); a unit in brackets is not a source."""
    m = re.match(r'^(.*?)\s*\[([\d+\-, ]+)\]\s*$', header.strip())
    return (m.group(1).strip(), m.group(2).replace(' ', '')) if m else (header.strip(), None)


def metabolite_columns(rows) -> list:
    """One descriptor per column: {i, section, quantity, key, source, sub}."""
    sec_row, q_row, sub_row = rows[0], rows[1], rows[2]
    cols, section, quantity = [], '', ''
    for i in range(len(q_row)):
        section = sec_row[i].strip() or section
        if q_row[i].strip():
            quantity = q_row[i].strip()
        base, source = _source_of(quantity)
        key = next((k for k, test, *_ in QUANTITIES if base.lower().startswith(test)), None)
        if section.lower().startswith('recommend'):
            source = 'rec' + ('' if base.lower().strip() in ('t2 [ms]', 'concentrations [mm]') else
                              ' ' + base.split('－')[-1].strip().lower())
            key = key if base.lower().startswith(('t2', 'concentration')) else None
        if section.lower().startswith('recommend') and re.match(r'^[\d.]+x$', base):   # '0.5x' Low, '2x' High
            scale = [q_row[j].strip() for j in range(i - 1, i + 2) if 0 <= j < len(q_row)
                     and re.match(r'^[\d.]+x$', q_row[j].strip())]
            source, key = 'rec ' + '–'.join(x.replace('x', '×') for x in scale), 'conc'
        sub = sub_row[i].strip()
        if not sub and cols and cols[-1]['quantity'] == quantity and '±' in quantity and cols[-1]['sub']:
            sub = cols[-1]['sub'] + ' sd'
        cols.append({'i': i, 'section': section, 'quantity': quantity, 'key': key, 'source': source, 'sub': sub})
    return cols


def _variants(cols) -> dict:
    """{quantity key: [variant]}; a variant is one source (and region) with value / low / high / sd columns."""
    out = {}
    for c in cols:
        if not c['key'] or c['i'] < 4 and c['key'] != 'shift':
            continue
        sub = c['sub']
        region = None if sub.lower() in ('low', 'high', '') or sub.endswith(' sd') else sub
        if sub.endswith(' sd'):
            region = sub[:-3]
        vid = f"{c['source'] or '-'}{'/' + region if region else ''}"
        lst = out.setdefault(c['key'], [])
        v = next((x for x in lst if x['id'] == vid), None)
        if v is None:
            label = ('Recommended' + c['source'][3:]) if (c['source'] or '').startswith('rec') else f"[{c['source']}]"
            v = {'id': vid, 'source': c['source'], 'region': region, 'label': label + (f' {region}' if region else ''),
                 'cols': {}}
            lst.append(v)
        role = 'low' if sub.lower() == 'low' else 'high' if sub.lower() == 'high' else 'sd' if sub.endswith(' sd') else 'value'
        v['cols'][role] = c['i']
    return out


def source_refs(source: str, key: str = None) -> list:
    """Citation numbers behind a source tag: '2-3' -> ['2', '3'], '12+' -> ['12', '12+1', '12+2'], '11' -> ['11'].
    A recommendation ('rec ...') cites the literature it was derived from: every numbered source of the
    same quantity."""
    if not source:
        return []
    if source.startswith('rec'):
        out = []
        for v in load()['variants'].get(key, []) if key else []:
            if not (v['source'] or '').startswith('rec'):
                out += [r for r in source_refs(v['source']) if r not in out]
        return out
    nums = [c['n'] for c in load()['citations']]
    if source.endswith('+'):
        return [n for n in nums if n == source[:-1] or n.startswith(source)]
    m = re.match(r'^(\d+)-(\d+)$', source)
    if m:
        return [str(k) for k in range(int(m[1]), int(m[2]) + 1)]
    return [x for x in re.split(r'[,\s]+', source) if x]


def cite_refs(source: str, key: str = None) -> list:
    """The citations a value sent to the simulation carries: its source's citation numbers, except for a
    recommendation, which is MRS-Sim's own (published with MRS-Sim: cited as 'mrssim', not as the literature
    it was derived from)."""
    return ['mrssim'] if (source or '').startswith('rec') else source_refs(source, key)


def cite_author_year(n: str):
    """('Govindaraju', '2000') for citation number n. The year comes from the resolved BibTeX entry when there
    is one (else the sheet's text); the surname from the sheet's text when it starts with 'Surname, X.' (keeps
    diacritics), else from the BibTeX author list."""
    c = (load()['meta'].get('citations') or {}).get(n)
    if not c:
        return None
    text = c.get('text') or ''
    entry = bibliography().get(c.get('key') or '', '')
    f = {k.lower(): v for k, v in _split_fields(entry[entry.find(',') + 1:entry.rfind('}')])} if entry else {}
    year = (f.get('year') or '').strip()
    if not year:
        m = re.search(r'\((\d{4})\)', text) or re.search(r'\b(?:19|20)\d\d\b', text)
        year = (m.group(1) if m and m.lastindex else m.group(0)) if m else 'n.d.'
    m = re.match(r'\s*([^\d,(]+?),\s', text)
    if m and not text.lower().startswith(('doi', 'http')):
        surname = m.group(1).strip()
    elif f.get('author'):
        surname = f['author'].split(' and ')[0].split(',')[0].strip()
    else:
        surname = (c.get('key') or 'ref').split('_')[1] if '_' in (c.get('key') or '') else 'ref'
    return surname, year


def source_name(source: str, key: str = None) -> str:
    """'4-5' -> 'Govindaraju 2015, 2000'; '2' -> 'De Graaf 2007'; 'rec …' -> 'Recommended …'.
    Authors with several sources get one name and the years: 'Surname Year1, Year2'."""
    if not source:
        return ''
    if source.startswith('rec'):
        return 'Recommended' + source[3:]
    return refs_name(source_refs(source, key)) or f'[{source}]'


def refs_name(refs) -> str:
    """Citation numbers -> 'Govindaraju 2000, 2015; Tkáč 2017' (one name per author, years ascending)."""
    by = {}
    for n in refs:
        if n == 'mrssim':
            by.setdefault('MRS-Sim recommended', [])
            continue
        ay = cite_author_year(n)
        if ay and ay[1] not in by.setdefault(ay[0], []):
            by[ay[0]].append(ay[1])
    return '; '.join(f'{a} {", ".join(sorted(y))}'.strip() for a, y in by.items())


def variant_name(v: dict, key: str = None) -> str:
    """Display name of a source column: 'Wyss 2018 · PVWM', 'Gudmundson 2023', 'Recommended mean'."""
    name = source_name(v.get('source'), key)
    return f'{name} · {v["region"]}' if v.get('region') else name


def parse_metabolites() -> dict:
    rows = _rows('metabolites')
    if len(rows) < 4:
        return {'metabolites': [], 'variants': {}}
    cols = metabolite_columns(rows)
    variants = _variants(cols)
    q_moiety = next((c['i'] for c in cols if c['quantity'].lower().startswith('group')), 3)
    q_inter = next((c['i'] for c in cols if c['quantity'].lower().startswith('interaction')), None)
    mets, cur, legend = [], None, {}
    meta_p = SNAP / 'meta.json'
    name_lines = (json.loads(meta_p.read_text()).get('sheets', {}).get('metabolites', {}).get('name_lines') or {}) \
        if meta_p.exists() else {}
    for r in rows[3:]:
        r = r + [''] * (len(cols) - len(r))
        cells = [x.strip() for x in r if x.strip() and x.strip() not in MISSING]
        if not cells:
            continue
        if not any(x.strip() for x in r[:4]) and not any(_num(x) is not None for x in cells):
            # notes below the table ("Abbreviations", "PVWM | periventricular white matter"), not a moiety
            if len(cells) == 2:
                legend[cells[0]] = cells[1]
            continue
        if r[0].strip():
            name = re.sub(r'\s+', ' ', r[0]).strip()
            lines = name_lines.get(r[0]) or wrap_name(r[0])
            cur = {'name': name, 'lines': lines, 'abbr': _clean(r[1]) or name, 'moieties': [], 'row': r}
            mets.append(cur)
        if cur is None:
            continue
        group = _clean(r[q_moiety])
        if group:   # "Refer to GlcA below" (the glucose mixture's rows point at the anomers) -> "GlcA"
            group = re.sub(r'^refer to\s+(\S+)\s+below$', r'\1', group, flags=re.I)
        cur['moieties'].append({'group': group, 'interaction': _clean(r[q_inter]) if q_inter else None,
                                'row': r})
    return {'metabolites': mets, 'variants': variants, 'columns': cols, 'legend': legend}


def cell(row, variant, as_text=True):
    """Display text of one variant in one row: '2.008', '263 ± 43', '2.74 – 23.04'."""
    c = variant['cols']
    g = lambda k: _clean(row[c[k]]) if k in c and c[k] < len(row) else None  # noqa: E731
    if 'low' in c or 'high' in c:
        lo, hi = g('low'), g('high')
        if lo is None and hi is None:
            return None
        return f'{lo or "?"} – {hi or "?"}'
    v = g('value')
    if v is None:
        return None
    return f'{v} ± {g("sd")}' if g('sd') else v


def value_range(row, variant):
    """(low, high, typical) numbers for Uniform/Fixed defaults, or None."""
    c = variant['cols']
    n = lambda k: _num(row[c[k]]) if k in c and c[k] < len(row) else None  # noqa: E731
    if 'low' in c or 'high' in c:
        lo, hi = n('low'), n('high')
        if lo is None or hi is None:
            return None
        return lo, hi, (lo + hi) / 2
    v = n('value')
    if v is None:
        return None
    sd = n('sd')
    return (v - sd, v + sd, v) if sd else (v, v, v)


def parse_generic(key: str) -> dict:
    """Any sheet as columns + rows (header rows merged) for display."""
    rows = [r for r in _rows(key) if any(x.strip() for x in r)]
    if not rows:
        return {'columns': [], 'rows': []}
    # header rows: leading rows until one whose first cell looks like data (a name) after a header
    nhead = 1
    for k in range(1, min(4, len(rows))):
        first = rows[k][0].strip()
        if first and not any(ch.isdigit() for ch in first[:1]) and k >= 1 and rows[k - 1][0].strip() == '':
            break
        if rows[k][0].strip() == '' and any(x.strip() for x in rows[k][1:]) and k < 3 and key != 'citations':
            nhead = k + 1
    width = max(len(r) for r in rows)
    heads = []
    last = [''] * nhead
    for i in range(width):
        parts = []
        for h in range(nhead):
            v = rows[h][i].strip() if i < len(rows[h]) else ''
            if v:
                last[h] = v
            parts.append(v or (last[h] if h < nhead - 1 else ''))
        heads.append(' · '.join(p for p in parts if p) or f'col {i + 1}')
    body = [[(r[i].strip() if i < len(r) else '') for i in range(width)] for r in rows[nhead:]]
    keep = [i for i in range(width) if any(b[i] for b in body)]
    return {'columns': [heads[i] for i in keep], 'rows': [[b[i] for i in keep] for b in body]}


def abbreviations() -> dict:
    """lower-case name or abbreviation -> MRS-Sim name."""
    out = {}
    for r in _rows('abbreviations')[1:]:
        if len(r) >= 3 and r[2].strip():
            for k in (r[0], r[1], r[2]):
                if k.strip():
                    out[re.sub(r'[\s\-]', '', k.strip().lower())] = r[2].strip()
    return out


# Names that mean the same metabolite in the database, its abbreviations sheet, Gudmundson 2023, Osprey / FID-A /
# LCModel basis sets and MRS-Sim. Fragments of a split basis function (Cr391 / CrNo391, PCr393 / PCrNo393) are
# not listed: one database concentration cannot be sent to two components.
ALIASES = [
    ['Ch', 'Cho', 'fCho', 'Choline', 'FreeCho'],
    ['PCh', 'PCho', 'PC', 'Phosphocholine', 'Phosphorylcholine'],
    ['GPC', 'GPCho', 'Glycerophosphocholine'],
    ['Cr', 'Cre', 'Creatine'],
    ['PCr', 'PCre', 'Phosphocreatine'],
    ['mI', 'm-Ins', 'mIns', 'Ins', 'Myo', 'myo-Inositol'],
    ['sI', 's-Ins', 'sIns', 'Scy', 'Scyllo', 'scyllo-Inositol'],
    ['2HG', '2-HG', 'twohg', 'aHG', 'alpha-Hydroxyglutarate', '2-Hydroxyglutarate'],
    ['Ace', 'Act', 'Acetate'],
    ['Asc', 'Ascorbate', 'Ascorbic Acid'],
    ['Hom', 'HCar', 'Homocarnosine'],
    ['PA', 'Phe', 'PAl', 'Phenyl', 'Phenylalanine'],
    ['Try', 'Trp', 'Tryptophan'],
    ['Tyr', 'Tyros', 'Tyrosine'],
    ['Glyce', 'Glyc', 'Glycerol'],
    ['Eth', 'EA', 'Ethanolamine'],
    ['Cth', 'Cystat', 'Cystathionine', 'Cystathione'],
    ['GlcA', 'Glca', 'alpha-Glucose'],
    ['GlcB', 'Glcb', 'beta-Glucose'],
    ['Water', 'H2O'],
]
_norm = lambda s: re.sub(r'[\s\-_]', '', (s or '').lower())  # noqa: E731
ALIAS = {_norm(a): g for g in ALIASES for a in g}


def show_abbr(abbr: str) -> str:
    """An abbreviation as the GUI shows it: m-Ins, s-Ins -> mIns, sIns (the sheet's spelling stays the key)."""
    return {'m-Ins': 'mIns', 's-Ins': 'sIns'}.get(abbr, abbr)


def aliases(*names) -> list:
    """Every name equivalent to any of names (the names themselves first)."""
    out = [n for n in names if n]
    for n in names:
        out += [a for a in ALIAS.get(_norm(n), []) if a not in out]
    return out


def mrssim_name(met: dict, components=()) -> str:
    """The MRS-Sim / basis-set name of a database metabolite, matched against the basis components (by its
    abbreviation, name, the abbreviations sheet and ALIASES). Not in the basis set: the usual MRS-Sim name."""
    abbr = abbreviations()
    comps = {_norm(c): c for c in components}
    cands = [met['abbr'], met['name']]
    cands += [abbr[_norm(c)] for c in cands if _norm(c) in abbr]
    for c in aliases(*cands):
        if _norm(c) in comps:
            return comps[_norm(c)]
    for c in cands[2:] + aliases(met['abbr'])[1:2]:   # the sheet's abbreviation, else the first alias
        return c
    return met['abbr']


def load() -> dict:
    """Parsed snapshot, cached until the next sync."""
    stamp = (SNAP / 'meta.json').stat().st_mtime if (SNAP / 'meta.json').exists() else None
    if getattr(load, 'cache', None) and load.cache[0] == stamp:
        return load.cache[1]
    meta = json.loads((SNAP / 'meta.json').read_text()) if stamp else {'sheets': {}, 'citations': {}, 'builtin': {}}
    data = {'meta': meta, **parse_metabolites(), 'citations': parse_citations()}
    load.cache = (stamp, data)
    return data


load.cache = None


def bibliography() -> dict:
    """BibTeX entries of the snapshot by key."""
    p = SNAP / 'references.bib'
    if not p.exists():
        return {}
    out = {}
    for chunk in re.split(r'\n(?=@)', p.read_text().strip()):
        k = bib_key(chunk)
        if k:
            out[k] = chunk.strip()
    return out


# ---------------------------------------------------------------------------- simulation use
BASIS_PREBROADENING = 1.0   # s^-1, as in src/engine.py: every basis FID is multiplied by exp(-1 t)
H_COUNT = {'CH3': 3, 'CH2': 2, 'NH2': 2, 'NH3': 3, 'CH': 1, 'NH': 1, 'OH': 1}


def protons(group: str) -> int:
    """Protons of a moiety label for stick heights: '²CH₃' -> 3, '³CH₂' -> 2, 'N(CH₃)₃' -> 9."""
    g = unicodedata.normalize('NFKC', group or '')   # subscripts -> digits
    g = re.sub(r'^\d+', '', g)                       # leading position number
    m = re.match(r'^N\(CH(\d?)\)(\d)', g)
    if m:
        return int(m[1] or 1) * int(m[2])
    for k in sorted(H_COUNT, key=len, reverse=True):
        if k in g:
            return H_COUNT[k]
    return 1


def d_from_T2(T2_ms: float) -> float:
    """Lorentzian d [s^-1] for a T2 (or T2*) in ms: exp(-t/T2) = exp(-(d + pre-broadening) t)."""
    return max(1000.0 / T2_ms - BASIS_PREBROADENING, 0.0)


# Short title headers of database sources in the reference list, by 'Author year' (refs_name). Sources with the
# same header are listed as one entry ('De Graaf 2007, 2019'); sources without one are headed by author and year.
REF_TITLES = {
    'De Graaf 2007': 'In Vivo NMR Spectroscopy',
    'De Graaf 2019': 'In Vivo NMR Spectroscopy',
    'Gudmundson 2023': 'Meta-Analysis Database',
    'Govindaraju 2000': 'Brain Metabolite Shifts and Couplings',
    'Govindaraju 2015': 'Brain Metabolite Shifts and Couplings',
    'Tkáč 2017': 'Refined CMRR NMR Parameters',
    'Wyss 2018': 'Metabolite T2 at 3 T',
    'Landheer 2019': 'MARSS Basis Simulator',
    'Near 2013': 'Unedited GABA at 3 T',
    'Wermter 2017': 'Temperature-Dependent Chemical Shifts',
    'Choi 2012': '2HG in IDH-Mutant Gliomas',
    'Choi 2013': 'Citrate in Brain Tumors',
    'Branzoli 2019': 'Cystathionine in Brain Tumors',
    'Hamilton 2010': 'Liver Fat Spectrum',
    'Jung 1997': 'ATP ³¹P J-Couplings',
    'Deelchand 2015': '³¹P LCModel Quantification',
    'Santos-Díaz 2020': '³¹P MRS Methods Review',
    'Ren 2015': '31P-MRS of Healthy Human Brain',
    'Valkovič 2017': '³¹P MRS of Muscle and Liver',
}
WHAT_PLURAL = {'concentration': 'concentrations'}
CITED_QUANTITIES = ('concentration', 'conc', 'T2', 'T1')


def reference_rows(refs: list) -> list:
    """references_for's entries grouped for display: [{title, sub, keys, selected, bibtex}]. A database source
    reads 'In Vivo NMR Spectroscopy' / 'De Graaf 2007, 2019 · Database: concentrations'."""
    rows = {}
    for r in refs:
        title = REF_TITLES.get(r.get('author_year'), r['label']) if r.get('cite') else r['label']
        row = rows.setdefault(title, {'title': title, 'keys': [], 'cites': [], 'what': [], 'why': r['why'],
                                      'selected': True, 'bibtex': []})
        row['keys'].append(r['key'])
        row['bibtex'].append(r['bibtex'])
        row['selected'] = row['selected'] and r['selected']
        if r.get('cite'):
            row['cites'].append(r['cite'])
            row['what'] += [w for w in r['what'] if w not in row['what']]
    for row in rows.values():
        if row['cites']:
            row['sub'] = f"{refs_name(row['cites'])} · Database: " + \
                ', '.join(WHAT_PLURAL.get(w, w) for w in sorted(row['what']))
        else:
            ay = bib_author_year(row['bibtex'][0])
            row['sub'] = f"{ay} · {row['why']}" if ay else row['why']
    return list(rows.values())


def bib_author_year(bibtex: str) -> str:
    """'LaMaster 2025' from a BibTeX entry (first author's surname and the year; 'in preparation' for an
    @unpublished entry)."""
    f = {k.lower(): v for k, v in _split_fields(bibtex[bibtex.find(',') + 1:bibtex.rfind('}')])}
    first = re.split(r'\s+and\s+', f.get('author', '').strip('{} '))[0]
    name = first.split(',')[0].strip(' {}') if ',' in first else (first.split() or [''])[-1].strip('{}')
    year = '(in preparation)' if bibtex.lstrip().lower().startswith('@unpublished') else f.get('year', '').strip('{} ')
    return f'{name} {year}'.strip()


def references_for(cfg: dict, report: bool = False) -> list:
    """The references a config's dataset should cite: [{key, label, why, bibtex, auto}].
    MRS-Sim always; the synthetic-data reporting paper with the MRSsynMRS report; Augmentrum (and Osprey for the fitted distributions) with a copula; every database
    source behind a value sent from the Database tab (cfg['sampling']['provenance'])."""
    meta = load()['meta']
    bib = bibliography()
    builtin = meta.get('builtin', {})
    out = []

    def add(key, label, why, **kw):
        if key and key in bib and all(o['key'] != key for o in out):
            out.append({'key': key, 'label': label, 'why': why, 'bibtex': bib[key], **kw})
    add(builtin.get('mrssim'), 'MRS-Sim', BUILTIN_REFS['mrssim']['why'])
    if report:
        add(builtin.get('synmrs'), 'Synthetic Data in MRS', BUILTIN_REFS['synmrs']['why'])
    s = cfg.get('sampling') or {}
    if s.get('copula'):
        add(builtin.get('augmentrum'), 'Augmentrum', BUILTIN_REFS['augmentrum']['why'])
        add(builtin.get('osprey'), 'Osprey', BUILTIN_REFS['osprey']['why'])
    used = {}
    for label, p in (s.get('provenance') or {}).items():
        # only the sources of sampled values (concentration, T2, T1); spin-system definitions (shifts, J) are the
        # basis set's, which is not simulated here
        if label in (s.get('parameters') or {}) and p.get('what', p.get('quantity')) in CITED_QUANTITIES:
            for n in p.get('refs', []):
                if n == 'mrssim':   # a recommended value: MRS-Sim, cited above
                    continue
                used.setdefault(n, set()).add(p.get('what', p.get('quantity', '')))
    cites = meta.get('citations', {})
    for n in sorted(used, key=lambda x: [int(k) for k in x.split('+')]):
        c = cites.get(n)
        if c:
            add(c['key'], refs_name([n]) or c['key'], 'database: ' + ', '.join(sorted(used[n])),
                cite=n, author_year=refs_name([n]), what=sorted(used[n]))
    excl = set((cfg.get('report') or {}).get('references_exclude') or [])
    for o in out:
        o['selected'] = o['key'] not in excl or o['key'] == builtin.get('mrssim')
    return out


def write_bib(cfg: dict, path, report: bool = False) -> int:
    refs = [r for r in references_for(cfg, report) if r['selected']]
    Path(path).write_text('\n\n'.join(r['bibtex'] for r in refs) + '\n')
    return len(refs)


def main():
    ap = argparse.ArgumentParser(description='In vivo NMR database snapshot')
    ap.add_argument('--sync', action='store_true', help='download the sheets and resolve new DOIs')
    ap.add_argument('--refresh', action='store_true', help='with --sync: resolve every DOI again')
    a = ap.parse_args()
    if a.sync:
        sync(refresh=a.refresh)
    d = load()
    print(f"{len(d['metabolites'])} metabolites; quantities: " +
          ', '.join(f"{k} ({len(v)} sources)" for k, v in d['variants'].items()))


if __name__ == '__main__':
    main()
