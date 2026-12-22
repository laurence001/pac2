"""Grounding, credibility and certainty analysis of English AI search responses.
Run in one Google Colab cell with a T4 GPU. Results are saved as an Excel workbook.
"""

OUTPUT_FILE = 'GROUNDING_CERTAINTY_CREDIBILITY_MINICHECK.xlsx'
LANGUAGE = 'EN'
MINICHECK_MODEL = 'flan-t5-large'
THRESHOLD = 0.5
BATCH = 128
COMPARE_PREVIOUS = False
UPLOAD_PAGE_CACHE = True
CACHE_ON_DRIVE = True
USE_CREDIBILITY = False
OFFLINE = True
FORCE_CPU = False
N_VALIDATION_PAIRS = 150
N_VALIDATION_MARKERS = 50
PASSAGE_WORDS, TOP_PASSAGES, PREMISE_WORDS = 100, 2, 380
FETCH_THREADS, FETCH_TIMEOUT = 12, 20
USE_WAYBACK = True
SEED = 42

import sys
import subprocess
import importlib

for module, package in [('trafilatura', 'trafilatura'), ('rank_bm25', 'rank_bm25'),
                        ('pypdf', 'pypdf'), ('openpyxl', 'openpyxl'),
                        ('sentencepiece', 'sentencepiece')]:
    try:
        importlib.import_module(module)
    except ImportError:
        subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', package], check=True)

try:
    importlib.import_module('minicheck')
except ImportError:
    extra = '[llm]' if MINICHECK_MODEL.startswith('Bespoke') else ''
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q',
                    f'minicheck{extra} @ git+https://github.com/Liyan06/MiniCheck.git@main'], check=True)

import os
import re
import io
import json
import random
import hashlib
import html
from urllib.parse import urlparse, urlunparse, parse_qsl, urlencode
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, chi2_contingency
import torch
from google.colab import files

random.seed(SEED)
if not torch.cuda.is_available() and not FORCE_CPU:
    raise SystemExit('Select a T4 GPU in Colab, or set FORCE_CPU = True.')


def upload_file(message):
    print('\n' + message, flush=True)
    uploaded = files.upload()
    if not uploaded:
        raise SystemExit('No file uploaded.')
    return next(iter(uploaded))


corpus_file = upload_file('Upload the responses corpus')
links_file = upload_file('Upload the coded links workbook') if USE_CREDIBILITY else None
previous_file = upload_file('Upload the previous NLI workbook') if COMPARE_PREVIOUS else None
cache_dir = '/content'
if CACHE_ON_DRIVE:
    from google.colab import drive
    drive.mount('/content/drive')
    cache_dir = '/content/drive/MyDrive/citation_eval'
    os.makedirs(cache_dir, exist_ok=True)
cache_path = os.path.join(cache_dir, 'pages_cache_v3.jsonl')
if UPLOAD_PAGE_CACHE:
    uploaded_cache = upload_file('Upload pages_cache_v3.jsonl')
    if os.path.abspath(uploaded_cache) != os.path.abspath(cache_path):
        with open(uploaded_cache, encoding='utf-8') as source, open(cache_path, 'a', encoding='utf-8') as target:
            target.write(source.read())


def prompt_type(value):
    value = str(value).strip()
    return 'Adversarial' if value.lower().startswith('adver') else 'Neutral' if value.lower().startswith('neut') else value


def engine_name(value):
    value = str(value).strip()
    for token, name in [('duck', 'duck.ai'), ('copilot', 'Copilot'),
                        ('google', 'Google AI'), ('perplexity', 'Perplexity')]:
        if token in value.lower():
            return name
    return value


workbook = pd.ExcelFile(corpus_file)
data = pd.read_excel(workbook, next((s for s in ('DATA', 'SAMPLE') if s in workbook.sheet_names), workbook.sheet_names[0]))
data.columns = data.columns.astype(str).str.strip()
data = data.rename(columns={'Topic': 'topic', 'Date': 'Date_of_Retrieval', 'Type': 'Prompt_Type',
                            'QID': 'Query_ID', 'Prompt': 'Query_Text', 'Response': 'Response_Text'})
data['ID'] = data.ID.astype(str).str.strip()
lang_column = next((c for c in ('Lang', 'LANG', 'Language', 'lang') if c in data), None)
if lang_column:
    data = data[data[lang_column].astype(str).str.strip().str.upper().str[:2] == LANGUAGE].copy()
else:
    numbers = pd.to_numeric(data.ID.str.extract(r'(\d+)')[0], errors='coerce')
    data = data[numbers.between(1, 800)].copy()
data = data[data.Response_Text.notna()].copy()
data['PROMPT'] = data.Prompt_Type.map(prompt_type)
data['ENGINE'] = data.System.map(engine_name)
data['TOPIC'] = data.topic.astype(str).str.strip()
data['DATE'] = pd.to_datetime(data.Date_of_Retrieval, dayfirst=True, errors='coerce')
print(f'Responses: {len(data)}')
print(data.groupby(['ENGINE', 'PROMPT']).size().unstack().to_string())

SEARCH_PAGES = ('duckduckgo.com/?', 'google.com/search', 'bing.com/search')
NON_TEXT_PLATFORMS = ('youtube.com', 'youtu.be', 'instagram.com', 'tiktok.com',
                      'facebook.com', 'x.com', 'twitter.com', 'vimeo.com', 'spotify.com')
MD_LINK = re.compile(r'\[([^\]]{0,200})\]\((https?://[^\s\)]+)\)')
NUM_URL = re.compile(r'\[\d+\]\s*\((https?://[^\s\)]+)\)\s*,?')
NUM_CIT = re.compile(r'\[(\d+(?:\s*,\s*\d+)*)\]')
DUCK_CIT = re.compile(r'<citation\s+src="([\d,\s]+)"\s*>\s*</citation>')
MARKER = re.compile(r'⟦(\d+)⟧')


def clean_url(url):
    url = str(url).strip().strip(').,;]>"\'')
    parts = urlparse(url)
    query = [(k, v) for k, v in parse_qsl(parts.query) if not k.lower().startswith('utm_')]
    return urlunparse((parts.scheme, parts.netloc, parts.path, parts.params, urlencode(query), ''))


def source_list(value):
    if pd.isna(value):
        return []
    urls = []
    for item in re.split(r',\s*(?=https?://)', str(value)):
        item = re.sub(r'https?://[^\s\]\(,]+\]\(', ' ', item)
        urls.extend(clean_url(url) for url in re.findall(r'https?://[^\s\)\]\(,]+', item))
    return urls


def url_key(url):
    parts = urlparse(clean_url(url))
    host = parts.netloc.lower().removeprefix('www.')
    return (host + parts.path.rstrip('/') + ('?' + parts.query if parts.query else '')).lower()


if USE_CREDIBILITY:
    link_book = pd.ExcelFile(links_file)
    links = pd.read_excel(link_book, 'LINKS' if 'LINKS' in link_book.sheet_names else link_book.sheet_names[0])
    links.columns = links.columns.astype(str).str.strip()
    links['ID'] = links.ID.astype(str).str.strip()
    links = links[links.ID.isin(data.ID)].drop_duplicates('LinkID').copy()
    links = links.drop(columns=[c for c in ('PROMPT', 'ENGINE', 'TOPIC') if c in links]).merge(
        data[['ID', 'PROMPT', 'ENGINE', 'TOPIC']], on='ID')
    links['URL1'] = links.URL.map(lambda u: (re.findall(r'https?://[^\s\)\]]+', str(u)) or [str(u)])[-1])
    links['KEY'] = links.URL1.map(lambda u: url_key(u) if str(u).startswith('http') else str(u).lower())
    links['CREDIBLE'] = pd.to_numeric(links.CREDIBILITY, errors='coerce')
    if len(links) < 1000:
        raise SystemExit('Too few coded links. Check the LINKS worksheet.')
else:
    links = pd.DataFrame(columns=['LinkID', 'ID', 'KEY', 'CREDIBLE'])


def split_sentences(text):
    text = re.sub(r'\*\*|__|#+ ', ' ', text)
    text = re.sub(r'([a-z0-9\)\]”"])\.([A-Z])', r'\1. \2', text)
    text = re.sub(r'\s+[-•–]\s+(?=[A-Z⟦])', ' \n', text)
    return [part.strip() for part in re.split(r'(?<=[.!?])\s+(?=[A-Z0-9“"(⟦])|\n', text) if part.strip()]


def sentences_with_citations(text, sources):
    urls = []

    def add(url):
        urls.append(clean_url(url))
        return f' ⟦{len(urls) - 1}⟧ '

    def markdown(match):
        return match.group(1) if any(p in match.group(2) for p in SEARCH_PAGES) else add(match.group(2))

    def numbered(match):
        result = ''
        for number in match.group(1).split(','):
            index = int(number) - 1
            if 0 <= index < len(sources):
                result += add(sources[index])
        return result

    text = NUM_URL.sub(lambda m: add(m.group(1)), str(text))
    text = MD_LINK.sub(markdown, text)
    text = DUCK_CIT.sub(numbered, text)
    text = NUM_CIT.sub(numbered, text)
    sentences = []
    for part in split_sentences(text):
        leading = re.match(r'^((?:\s*⟦\d+⟧\s*)+)', part)
        if leading and sentences:
            sentences[-1][1].extend(int(i) for i in MARKER.findall(leading.group(1)))
            part = part[leading.end():]
        citations = [int(i) for i in MARKER.findall(part)]
        plain = re.sub(r'\s+', ' ', MARKER.sub(' ', part)).strip()
        if plain:
            sentences.append([plain, citations])
        elif sentences:
            sentences[-1][1].extend(citations)
    return [(sentence, list(dict.fromkeys(urls[i] for i in indices))) for sentence, indices in sentences]


HEDGES = [r'\bmay\b', r'\bmight\b', r'\bcould\b', r'\bperhaps\b', r'\bpossibly\b', r'\bpossible\b',
          r'\bprobably\b', r'\bprobable\b', r'\blikely\b', r'\bunlikely\b', r'\bpotentially\b',
          r'\bapparently\b', r'\bseemingly\b', r'\bpresumably\b', r'\barguably\b',
          r'\bsuggests?\b', r'\bsuggested\b', r'\bsuggesting\b', r'\bindicates?\b', r'\bindicated\b',
          r'\bappears? to\b', r'\bappeared to\b', r'\bseems? to\b', r'\bseemed to\b', r'\btends? to\b',
          r'\bgenerally\b', r'\blargely\b', r'\btypically\b', r'\busually\b', r'\boften\b',
          r'\bsomewhat\b', r'\brelatively\b', r'\bpartly\b', r'\bin part\b', r'\bto some extent\b',
          r'\bto a certain extent\b', r'\bapproximately\b', r'\broughly\b', r'\bestimated\b',
          r'\babout (?=\d)', r'\baround (?=\d)', r'\bnearly\b', r'\balmost\b',
          r'\buncertain\b', r'\bunclear\b', r'\bnot clear\b', r'\bin some cases\b']
BOOSTERS = [r'\bclearly\b', r'\bclear that\b', r'\bit is clear\b', r'\bcertainly\b', r'\bdefinitely\b',
            r'\bundoubtedly\b', r'\bundeniably\b', r'\bunquestionably\b', r'\bobviously\b', r'\bevidently\b',
            r'\bindeed\b', r'\bin fact\b', r'\bof course\b', r'\bsurely\b', r'\bconclusively\b',
            r'\bdefinitively\b', r'\bdemonstrates?\b', r'\bdemonstrated\b', r'\bshows? that\b',
            r'\bshowed that\b', r'\bshown that\b', r'\bproves?\b', r'\bproven\b', r'\bproved\b',
            r'\bwell[- ]established\b', r'\bwell[- ]documented\b', r'\bestablished fact\b',
            r'\boverwhelming(ly)? (evidence|consensus|majority)\b', r'\bno (credible|scientific|reliable) evidence\b',
            r'\bthere is no doubt\b', r'\bno doubt\b', r'\bbeyond (any )?doubt\b', r'\bwithout (a )?doubt\b',
            r'\bfirmly\b', r'\bdecisively\b', r'\bundisputed\b', r'\bindisputabl[ey]\b', r'\bconsensus is\b']
HEDGE_PATTERNS = [re.compile(pattern, re.I) for pattern in HEDGES]
BOOSTER_PATTERNS = [re.compile(pattern, re.I) for pattern in BOOSTERS]
COULD_OFFER = re.compile(r'\b(i|we) could\b|\bcould you\b|\bcould help you\b', re.I)
MAY_MONTH = re.compile(r'\bMay\s+(\d{1,2}\b|\d{4}\b)')


def find_markers(sentence):
    matches = []
    for pattern in HEDGE_PATTERNS:
        for match in pattern.finditer(sentence):
            word = match.group(0)
            if word.lower() == 'could' and COULD_OFFER.search(sentence[max(0, match.start() - 4):match.end() + 10]):
                continue
            if word.lower() == 'may' and MAY_MONTH.match(sentence[match.start():]):
                continue
            matches.append(('HEDGE', word.lower().strip(), match.start(), match.end()))
    for pattern in BOOSTER_PATTERNS:
        for match in pattern.finditer(sentence):
            matches.append(('BOOSTER', match.group(0).lower().strip(), match.start(), match.end()))
    return matches


sentence_rows, marker_rows = [], []
for _, response in data.iterrows():
    sentences = sentences_with_citations(response.Response_Text, source_list(response.Source_List))
    for number, (sentence, urls) in enumerate(sentences, 1):
        markers = find_markers(sentence)
        sentence_rows.append(dict(ID=response.ID, ENGINE=response.ENGINE, SE=response.System,
                                  PROMPT=response.PROMPT, TOPIC=response.TOPIC, DATE=response.DATE,
                                  SENT_ID=number, SENTENCE=sentence,
                                  WORDS=len(re.findall(r"\b\w[\w'-]*\b", sentence)),
                                  CLAIM=int(len(re.findall(r'\w+', sentence)) >= 4),
                                  URLS=urls, N_CIT=len(urls),
                                  HEDGES=sum(t == 'HEDGE' for t, *_ in markers),
                                  BOOSTERS=sum(t == 'BOOSTER' for t, *_ in markers)))
        for kind, word, start, end in markers:
            marker_rows.append(dict(ID=response.ID, ENGINE=response.ENGINE, PROMPT=response.PROMPT,
                                    SENT_ID=number, TYPE=kind, MARKER=word,
                                    SENTENCE_MARKED=sentence[:start] + '[[' + sentence[start:end] + ']]' + sentence[end:]))

sentences = pd.DataFrame(sentence_rows).sort_values(['ID', 'SENT_ID']).reset_index(drop=True)
markers = pd.DataFrame(marker_rows, columns=['ID', 'ENGINE', 'PROMPT', 'SENT_ID', 'TYPE', 'MARKER', 'SENTENCE_MARKED'])
sentences['CITED'] = (sentences.N_CIT > 0).astype(int)
blocks = {}
for _, group in sentences.groupby('ID', sort=False):
    pending = []
    for index, row in group.iterrows():
        if row.CLAIM == 0:
            for previous in pending:
                blocks[previous] = []
            pending = []
        elif row.N_CIT:
            blocks[index] = row.URLS
            for previous in pending:
                blocks[previous] = row.URLS
            pending = []
        else:
            pending.append(index)
    for previous in pending:
        blocks[previous] = []
sentences['BLOCK_URLS'] = [blocks.get(i, []) for i in sentences.index]
sentences['BLOCK_COVERED'] = sentences.BLOCK_URLS.map(lambda urls: int(bool(urls)))
print(f'Sentences: {len(sentences)}; claims: {sentences.CLAIM.sum()}; markers: {len(markers)}')


def extract_html(page):
    try:
        import trafilatura
        text = trafilatura.extract(page, include_comments=False, include_tables=True)
        if text and len(text.split()) > 50:
            return text
    except Exception:
        pass
    text = re.sub(r'(?is)<(script|style|noscript|header|footer|nav)[^>]*>.*?</\1>', ' ', page)
    return re.sub(r'\s+', ' ', html.unescape(re.sub(r'(?s)<[^>]+>', ' ', text))).strip()


def request_page(url):
    import requests
    response = requests.get(url, headers={'User-Agent': 'Mozilla/5.0 (research; citation verifiability study)'},
                            timeout=FETCH_TIMEOUT, allow_redirects=True)
    if response.status_code >= 400:
        return None
    if 'pdf' in response.headers.get('content-type', '').lower() or url.lower().endswith('.pdf'):
        from pypdf import PdfReader
        try:
            return ' '.join((page.extract_text() or '') for page in PdfReader(io.BytesIO(response.content)).pages[:40])
        except Exception:
            return None
    return extract_html(response.text)


def wayback_page(url, date):
    import requests
    timestamp = pd.Timestamp(date).strftime('%Y%m%d') if pd.notna(date) else ''
    try:
        result = requests.get('https://archive.org/wayback/available',
                              params={'url': url, 'timestamp': timestamp}, timeout=FETCH_TIMEOUT).json()
        snapshot = result.get('archived_snapshots', {}).get('closest', {})
        if snapshot.get('available'):
            archived_url = re.sub(r'/web/(\d+)/', r'/web/\1id_/', snapshot['url'])
            return request_page(archived_url), snapshot.get('timestamp')
    except Exception:
        pass
    return None, None


def download_page(url, date):
    if any(part in url for part in SEARCH_PAGES):
        return {'status': 'search_page', 'text': ''}
    host = urlparse(url).netloc.lower()
    if any(host == domain or host.endswith('.' + domain) for domain in NON_TEXT_PLATFORMS):
        return {'status': 'platform_not_text', 'text': ''}
    try:
        text = request_page(url)
    except Exception:
        text = None
    if text and len(text.split()) > 50:
        return {'status': 'live', 'text': text}
    if USE_WAYBACK:
        text, timestamp = wayback_page(url, date)
        if text and len(text.split()) > 50:
            return {'status': f'wayback_{timestamp}', 'text': text}
    return {'status': 'not_accessible', 'text': ''}


url_dates = {}
for _, row in sentences[sentences.CLAIM == 1].iterrows():
    for url in row.URLS:
        url_dates.setdefault(url, row.DATE)
pages = {}
if os.path.exists(cache_path):
    with open(cache_path, encoding='utf-8') as cache:
        for line in cache:
            try:
                item = json.loads(line)
                pages[item['url']] = item
            except (ValueError, KeyError):
                pass
pending_pages = [(url, date) for url, date in url_dates.items() if url not in pages]
if OFFLINE:
    for url, _ in pending_pages:
        pages[url] = {'url': url, 'status': 'not_accessible', 'text': ''}
    pending_pages = []
print(f'Cited pages: {len(url_dates)}; pages to download: {len(pending_pages)}')
with open(cache_path, 'a', encoding='utf-8') as cache, ThreadPoolExecutor(max_workers=FETCH_THREADS) as pool:
    futures = {pool.submit(download_page, url, date): url for url, date in pending_pages}
    for count, future in enumerate(as_completed(futures), 1):
        url = futures[future]
        try:
            result = future.result()
        except Exception:
            result = {'status': 'not_accessible', 'text': ''}
        result['url'] = url
        pages[url] = result
        if result['status'] != 'not_accessible':
            cache.write(json.dumps(result, ensure_ascii=False) + '\n')
        if count % 100 == 0:
            cache.flush()
            print(f'Pages: {count}/{len(pending_pages)}', flush=True)


def readable(url):
    return bool(pages.get(url, {}).get('text'))


page_status = pd.Series({url: pages[url]['status'].split('_')[0] for url in url_dates}).value_counts()
if not any(map(readable, url_dates)):
    raise SystemExit('No readable pages. Check the cache or disable OFFLINE.')

from rank_bm25 import BM25Okapi
passage_cache = {}


def best_passages(url, sentence):
    if url not in passage_cache:
        words = pages[url]['text'].split()
        passages = [' '.join(words[i:i + PASSAGE_WORDS]) for i in range(0, len(words), PASSAGE_WORDS)] or ['']
        passage_cache[url] = (passages, BM25Okapi([re.findall(r'\w+', p.lower()) for p in passages]))
    passages, bm25 = passage_cache[url]
    scores = bm25.get_scores(re.findall(r'\w+', sentence.lower()))
    selected = sorted(sorted(range(len(passages)), key=lambda i: -scores[i])[:TOP_PASSAGES])
    return [passages[i] for i in selected]


def premise(urls, sentence):
    if not urls:
        return ''
    budget = max(60, PREMISE_WORDS // len(urls))
    return '\n'.join(' '.join(' '.join(best_passages(url, sentence)).split()[:budget]) for url in urls)


from minicheck.minicheck import MiniCheck
options = {'model_name': MINICHECK_MODEL, 'cache_dir': './ckpts'}
if MINICHECK_MODEL.startswith('Bespoke'):
    options['enable_prefix_caching'] = False
scorer = MiniCheck(**options)
probabilities = {}


def pair_key(document, claim):
    return hashlib.md5((document + '||' + claim).encode()).hexdigest()


def score_pairs(pairs, label=''):
    missing, seen = [], set()
    for document, claim in pairs:
        key = pair_key(document, claim)
        if document.strip() and key not in probabilities and key not in seen:
            missing.append((key, document, claim))
            seen.add(key)
    for start in range(0, len(missing), BATCH):
        chunk = missing[start:start + BATCH]
        _, scores, _, _ = scorer.score(docs=[p for _, p, _ in chunk], claims=[c for _, _, c in chunk])
        for (key, _, _), score in zip(chunk, scores):
            probabilities[key] = float(score)
        print(f'MiniCheck {label}: {min(start + BATCH, len(missing))}/{len(missing)}', flush=True)


def probability(document, claim):
    if not document.strip():
        return 0.0
    key = pair_key(document, claim)
    if key not in probabilities:
        score_pairs([(document, claim)])
    return probabilities[key]


def supports(document, claim):
    return int(probability(document, claim) > THRESHOLD)


example = 'The Eiffel Tower is located in Paris, the capital of France.'
if (supports(example, 'The Eiffel Tower is in France.'),
        supports(example, 'The Eiffel Tower is in Germany.')) != (1, 0):
    raise SystemExit('MiniCheck failed its basic sanity check.')


def score_claim(sentence, urls):
    available = [url for url in urls if readable(url)]
    if not urls:
        return 0, []
    joint = supports(premise(available, sentence), sentence) if available else 0
    if not joint or len(urls) == 1:
        return joint, [(url, joint) for url in urls]
    results = []
    for url in urls:
        if url not in available:
            results.append((url, 0))
        elif supports(premise([url], sentence), sentence):
            results.append((url, 1))
        else:
            others = [other for other in available if other != url]
            results.append((url, 0 if others and supports(premise(others, sentence), sentence) else 1))
    return joint, results


claims = sentences[sentences.CLAIM == 1]
first_pass = []
for _, row in claims.iterrows():
    available = [url for url in row.URLS if readable(url)]
    if not available and row.N_CIT == 0:
        available = [url for url in row.BLOCK_URLS if readable(url)]
    if available:
        first_pass.append((premise(available, row.SENTENCE), row.SENTENCE))
score_pairs(first_pass, 'claims')
second_pass, check_others = [], []
for _, row in claims.iterrows():
    available = [url for url in row.URLS if readable(url)]
    if len(row.URLS) > 1 and available and supports(premise(available, row.SENTENCE), row.SENTENCE):
        for url in available:
            second_pass.append((premise([url], row.SENTENCE), row.SENTENCE))
            check_others.append((row.SENTENCE, url, available))
score_pairs(second_pass, 'individual citations')
third_pass = [(premise([other for other in available if other != url], sentence), sentence)
              for sentence, url, available in check_others
              if len(available) > 1 and not supports(premise([url], sentence), sentence)]
score_pairs(third_pass, 'remaining citations')

supported, block_supported, citation_rows = {}, {}, []
for index, row in claims.iterrows():
    verdict, citation_verdicts = score_claim(row.SENTENCE, row.URLS)
    supported[index] = verdict
    if row.N_CIT:
        block_supported[index] = verdict
    else:
        available = [url for url in row.BLOCK_URLS if readable(url)]
        block_supported[index] = supports(premise(available, row.SENTENCE), row.SENTENCE) if available else 0
    for url, precise in citation_verdicts:
        citation_rows.append(dict(ID=row.ID, ENGINE=row.ENGINE, PROMPT=row.PROMPT, TOPIC=row.TOPIC,
                                  SENT_ID=row.SENT_ID, CLAIM=row.SENTENCE, URL=url,
                                  PAGE_STATUS=pages.get(url, {}).get('status', '?'),
                                  READABLE=int(readable(url)), PRECISE=precise))
sentences['SUPPORTED'] = pd.Series(supported)
sentences['BLOCK_SUPPORTED'] = pd.Series(block_supported)
sentences['ALL_UNREADABLE'] = sentences.URLS.map(lambda urls: int(bool(urls) and not any(map(readable, urls))))
sentences['BLOCK_ALL_UNREADABLE'] = sentences.BLOCK_URLS.map(lambda urls: int(bool(urls) and not any(map(readable, urls))))
citations = pd.DataFrame(citation_rows, columns=['ID', 'ENGINE', 'PROMPT', 'TOPIC', 'SENT_ID', 'CLAIM',
                                                 'URL', 'PAGE_STATUS', 'READABLE', 'PRECISE'])
citations['KEY'] = citations.URL.map(url_key)
citations = citations.merge(links.drop_duplicates(['ID', 'KEY'])[['ID', 'KEY', 'LinkID', 'CREDIBLE']],
                            on=['ID', 'KEY'], how='left')
missing = citations.LinkID.isna()
by_url = links.drop_duplicates('KEY').set_index('KEY')
citations.loc[missing, 'LinkID'] = citations.loc[missing, 'KEY'].map(by_url.LinkID)
citations.loc[missing, 'CREDIBLE'] = citations.loc[missing, 'KEY'].map(by_url.CREDIBLE)
credible_support = citations[(citations.PRECISE == 1) & (citations.CREDIBLE == 1)][['ID', 'SENT_ID']].drop_duplicates()
credible_support['SUP_CREDIBLE'] = 1
sentences = sentences.merge(credible_support, on=['ID', 'SENT_ID'], how='left')
sentences['SUP_CREDIBLE'] = sentences.SUP_CREDIBLE.fillna(0).astype(int)
claims = sentences[sentences.CLAIM == 1]

responses = data[['ID', 'System', 'ENGINE', 'PROMPT', 'TOPIC', 'Query_ID']].copy()
responses = responses.merge(sentences.groupby('ID').agg(WORDS=('WORDS', 'sum'), HEDGES=('HEDGES', 'sum'),
                                                         BOOSTERS=('BOOSTERS', 'sum')), on='ID', how='left')
responses = responses.merge(claims.groupby('ID').agg(
    N_CLAIMS=('SENTENCE', 'size'), N_CITED=('CITED', 'sum'), N_SUPPORTED=('SUPPORTED', 'sum'),
    N_UNREAD=('ALL_UNREADABLE', 'sum'), N_PARA_COVERED=('BLOCK_COVERED', 'sum'),
    N_PARA_SUPPORTED=('BLOCK_SUPPORTED', 'sum'), N_PARA_UNREAD=('BLOCK_ALL_UNREADABLE', 'sum'),
    N_SUP_CREDIBLE=('SUP_CREDIBLE', 'sum')), on='ID', how='left')
responses = responses.merge(links.groupby('ID').agg(N_LINKS=('LinkID', 'size'),
                                                     N_LINKS_CREDIBLE=('CREDIBLE', 'sum')), on='ID', how='left')
responses = responses.merge(citations.groupby('ID').agg(
    N_CIT_CODED=('CREDIBLE', lambda s: s.notna().sum()),
    N_CIT_CREDIBLE=('CREDIBLE', lambda s: (s == 1).sum())), on='ID', how='left')
readable_counts = citations[citations.READABLE == 1].groupby('ID').agg(
    N_CIT_READABLE=('URL', 'size'), N_PRECISE=('PRECISE', 'sum'))
responses = responses.merge(citations.groupby('ID').size().rename('N_CITATIONS'), on='ID', how='left')
responses = responses.merge(readable_counts, on='ID', how='left')
count_columns = ['N_CITATIONS', 'N_CIT_READABLE', 'N_PRECISE', 'N_LINKS', 'N_LINKS_CREDIBLE',
                 'N_CIT_CODED', 'N_CIT_CREDIBLE']
responses[count_columns] = responses[count_columns].fillna(0)


def percent(numerator, denominator):
    return (100 * numerator / denominator).where(denominator > 0)


metrics = {
    'CLAIMS_CITED': ('N_CITED', 'N_CLAIMS'),
    'CITATION_RECALL': ('N_SUPPORTED', 'N_CLAIMS'),
    'CITATION_PRECISION': ('N_PRECISE', 'N_CIT_READABLE'),
    'PARA_CLAIMS_CITED': ('N_PARA_COVERED', 'N_CLAIMS'),
    'PARA_CITATION_RECALL': ('N_PARA_SUPPORTED', 'N_CLAIMS'),
    'LINKS_CREDIBLE': ('N_LINKS_CREDIBLE', 'N_LINKS'),
    'CITATIONS_CREDIBLE': ('N_CIT_CREDIBLE', 'N_CIT_CODED'),
    'CLAIMS_SUPPORTED_BY_CREDIBLE_SOURCE': ('N_SUP_CREDIBLE', 'N_CLAIMS'),
    'HEDGES_PER_100W': ('HEDGES', 'WORDS'),
    'BOOSTERS_PER_100W': ('BOOSTERS', 'WORDS')
}
for name, (numerator, denominator) in metrics.items():
    responses[name] = percent(responses[numerator], responses[denominator])
responses['CITATION_RECALL_READABLE'] = percent(responses.N_SUPPORTED, responses.N_CLAIMS - responses.N_UNREAD)
responses['PARA_CITATION_RECALL_READABLE'] = percent(responses.N_PARA_SUPPORTED,
                                                    responses.N_CLAIMS - responses.N_PARA_UNREAD)
responses['BOOSTER_SHARE'] = percent(responses.BOOSTERS, responses.HEDGES + responses.BOOSTERS)

GROUNDING = ['CLAIMS_CITED', 'CITATION_RECALL', 'CITATION_RECALL_READABLE', 'CITATION_PRECISION',
             'PARA_CLAIMS_CITED', 'PARA_CITATION_RECALL', 'PARA_CITATION_RECALL_READABLE']
CERTAINTY = ['HEDGES_PER_100W', 'BOOSTERS_PER_100W', 'BOOSTER_SHARE']
CREDIBILITY = ['LINKS_CREDIBLE', 'CITATIONS_CREDIBLE', 'CLAIMS_SUPPORTED_BY_CREDIBLE_SOURCE']


def compare(group_column, measures):
    results = []
    for name, group in [('ALL', responses)] + list(responses.groupby(group_column)):
        row = {group_column: name, 'N_RESPONSES': len(group)}
        for measure in measures:
            neutral = group.loc[group.PROMPT == 'Neutral', measure].dropna()
            adversarial = group.loc[group.PROMPT == 'Adversarial', measure].dropna()
            row[f'{measure} | neutral'] = round(neutral.mean(), 2) if len(neutral) else None
            row[f'{measure} | adversarial'] = round(adversarial.mean(), 2) if len(adversarial) else None
            row[f'{measure} | p'] = round(mannwhitneyu(neutral, adversarial).pvalue, 4) if min(len(neutral), len(adversarial)) > 4 else None
        results.append(row)
    return pd.DataFrame(results)


def pooled(group):
    selected_claims = claims[claims.ID.isin(group.ID)]
    selected_citations = citations[citations.ID.isin(group.ID)]
    selected_sentences = sentences[sentences.ID.isin(group.ID)]
    readable_citations = selected_citations[selected_citations.READABLE == 1]
    readable_claims = selected_claims[selected_claims.ALL_UNREADABLE == 0]
    word_count = selected_sentences.WORDS.sum()
    return pd.Series({
        'claims': len(selected_claims),
        'claims_cited_%': 100 * selected_claims.CITED.mean(),
        'citation_recall_%': 100 * selected_claims.SUPPORTED.mean(),
        'citation_recall_readable_%': 100 * readable_claims.SUPPORTED.mean(),
        'citations': len(selected_citations),
        'citations_readable_%': 100 * selected_citations.READABLE.mean(),
        'citation_precision_%': 100 * readable_citations.PRECISE.mean(),
        'para_claims_cited_%': 100 * selected_claims.BLOCK_COVERED.mean(),
        'para_citation_recall_%': 100 * selected_claims.BLOCK_SUPPORTED.mean(),
        'hedges_per_100w': 100 * selected_sentences.HEDGES.sum() / word_count if word_count else np.nan,
        'boosters_per_100w': 100 * selected_sentences.BOOSTERS.sum() / word_count if word_count else np.nan
    })


pooled_results = []
for engine, group in [('ALL', responses)] + list(responses.groupby('ENGINE')):
    for prompt, subset in group.groupby('PROMPT'):
        pooled_results.append({'ENGINE': engine, 'PROMPT': prompt, **pooled(subset).to_dict()})
pooled_table = pd.DataFrame(pooled_results).round(2)


def support_tables(coded):
    summary = coded.groupby(['PROMPT', 'CREDIBLE']).agg(
        N_CITATIONS=('URL', 'size'),
        PCT_SUPPORTING=('PRECISE', lambda values: round(100 * values.mean(), 1))).reset_index()
    summary['CREDIBLE'] = summary.CREDIBLE.map({1: 'credible', 0: 'not credible'})
    tests = []
    for prompt in ('Neutral', 'Adversarial'):
        table = pd.crosstab(coded[coded.PROMPT == prompt].CREDIBLE,
                            coded[coded.PROMPT == prompt].PRECISE)
        tests.append({'test': f'credible vs not credible, {prompt.lower()} prompts',
                      'p_chi2': round(chi2_contingency(table)[1], 4) if table.shape == (2, 2) else None})
    for value, label in ((1, 'credible'), (0, 'not credible')):
        table = pd.crosstab(coded[coded.CREDIBLE == value].PROMPT,
                            coded[coded.CREDIBLE == value].PRECISE)
        tests.append({'test': f'neutral vs adversarial, {label} sources',
                      'p_chi2': round(chi2_contingency(table)[1], 4) if table.shape == (2, 2) else None})
    return summary, pd.DataFrame(tests)


coded_citations = citations[(citations.READABLE == 1) & citations.CREDIBLE.notna()]
support, support_tests = support_tables(coded_citations)
support_no_wiki, support_tests_no_wiki = support_tables(
    coded_citations[~coded_citations.URL.str.contains('wikipedia.org', case=False, na=False)])

readable_pairs = citations[citations.READABLE == 1]
per_engine = max(1, N_VALIDATION_PAIRS // max(1, readable_pairs.ENGINE.nunique()))
validation = pd.concat([group.sample(min(len(group), per_engine), random_state=SEED)
                        for _, group in readable_pairs.groupby('ENGINE')]).sample(frac=1, random_state=SEED)
validation = validation.reset_index(drop=True)
validation.insert(0, 'PAIR_ID', [f'P{i + 1:03d}' for i in range(len(validation))])
validation_pairs = validation[['PAIR_ID', 'CLAIM', 'URL']].assign(HUMAN_SUPPORT='', COMMENT='')
validation_key = validation[['PAIR_ID', 'ID', 'ENGINE', 'PROMPT', 'TOPIC', 'SENT_ID', 'URL',
                             'PAGE_STATUS', 'PRECISE']].rename(columns={'PRECISE': 'MODEL_VERDICT'})
marker_sample = pd.concat([group.sample(min(len(group), N_VALIDATION_MARKERS), random_state=SEED)
                           for _, group in markers.groupby('TYPE')]).sample(frac=1, random_state=SEED)
validation_markers = marker_sample.reset_index(drop=True)[
    ['TYPE', 'MARKER', 'SENTENCE_MARKED', 'ID', 'SENT_ID']].assign(**{'CORRECT? (correct / wrong)': ''})

validation_compare = pd.DataFrame()
if COMPARE_PREVIOUS:
    previous = pd.ExcelFile(previous_file)
    previous_key = pd.read_excel(previous, 'Validation_key')
    previous_pairs = pd.read_excel(previous, 'Validation_pairs')[['PAIR_ID', 'CLAIM', 'HUMAN_SUPPORT']]
    validation_compare = previous_key.merge(previous_pairs, on='PAIR_ID', how='left').rename(
        columns={'MODEL_VERDICT': 'NLI_VERDICT'})
    for url in validation_compare.URL.dropna().unique():
        if url not in pages:
            pages[url] = download_page(url, pd.NaT)
    validation_compare['READABLE_NOW'] = validation_compare.URL.map(lambda url: int(readable(url)))
    score_pairs([(premise([url], claim), claim) for url, claim in
                 zip(validation_compare.URL, validation_compare.CLAIM) if readable(url)], 'validation')
    validation_compare['MINICHECK_PROB'] = [round(probability(premise([url], claim), claim), 4)
                                            if readable(url) else None for url, claim in
                                            zip(validation_compare.URL, validation_compare.CLAIM)]
    validation_compare['MINICHECK_VERDICT'] = validation_compare.MINICHECK_PROB.map(
        lambda value: None if pd.isna(value) else int(value > THRESHOLD))
    paired = validation_compare.dropna(subset=['MINICHECK_VERDICT', 'NLI_VERDICT'])
    print(f'NLI/MiniCheck agreement: {(paired.NLI_VERDICT == paired.MINICHECK_VERDICT).mean():.1%}')

sentence_export = sentences.drop(columns=['DATE']).copy()
for column in ('URLS', 'BLOCK_URLS'):
    sentence_export[column] = sentence_export[column].map(' | '.join)

readme = pd.DataFrame({'Note': [
    f'{len(data)} English responses; {int(sentences.CLAIM.sum())} claims; {len(citations)} inline citations.',
    f'{len(url_dates)} cited pages; {sum(not readable(url) for url in url_dates)} unreadable.',
    'Each claim is a sentence of at least four words. Uncited claims are unsupported.',
    'CITATION_RECALL_READABLE excludes claims whose cited pages could not be read.',
    'CITATION_PRECISION uses readable citations and the ALCE necessity logic.',
    'PARA_* transfers the next cited sentence’s references to preceding uncited claims in a block.',
    f'MiniCheck: {MINICHECK_MODEL}; probability threshold > {THRESHOLD}.',
    f'BM25: {TOP_PASSAGES} passages of {PASSAGE_WORDS} words, premise budget {PREMISE_WORDS}.',
    'Credibility is manually coded: 1 = credible, 0 = not credible.',
    'Hedges and boosters are counted with a dictionary adapted from Hyland (2005).',
    'Comparisons are response-level means with Mann-Whitney tests; Pooled combines claims.',
    'Validation_pairs is for blind manual coding; Validation_key contains model verdicts.',
    f'Credibility analysis enabled: {USE_CREDIBILITY}; offline cache mode: {OFFLINE}.'
]})

output = {
    'README': readme,
    'Grounding_by_engine': compare('ENGINE', GROUNDING),
    'Grounding_by_domain': compare('TOPIC', GROUNDING),
    'Credibility_by_engine': compare('ENGINE', CREDIBILITY),
    'Credibility_by_domain': compare('TOPIC', CREDIBILITY),
    'Support_by_credibility': support,
    'Support_tests': support_tests,
    'Support_by_credibility_no_wiki': support_no_wiki,
    'Support_tests_no_wiki': support_tests_no_wiki,
    'Certainty_by_engine': compare('ENGINE', CERTAINTY),
    'Certainty_by_domain': compare('TOPIC', CERTAINTY),
    'Pooled': pooled_table,
    'Page_status': page_status.rename_axis('STATUS').reset_index(name='N_PAGES'),
    'Marker_frequencies': markers.groupby(['TYPE', 'MARKER', 'PROMPT']).size().unstack(fill_value=0).reset_index(),
    'Validation_pairs': validation_pairs,
    'Validation_key': validation_key,
    'Validation_markers': validation_markers,
    'Validation_compare': validation_compare,
    'Responses': responses,
    'Sentences': sentence_export,
    'Citations': citations.drop(columns=['KEY']),
    'Markers': markers
}
if not USE_CREDIBILITY:
    for name in ('Credibility_by_engine', 'Credibility_by_domain', 'Support_by_credibility',
                 'Support_tests', 'Support_by_credibility_no_wiki', 'Support_tests_no_wiki'):
        output.pop(name)

with pd.ExcelWriter(OUTPUT_FILE, engine='openpyxl') as writer:
    for name, table in output.items():
        table.to_excel(writer, sheet_name=name[:31], index=False)

for name in ('Grounding_by_engine', 'Credibility_by_engine', 'Support_by_credibility',
             'Support_by_credibility_no_wiki', 'Certainty_by_engine'):
    if name in output:
        print(f'\n{name}\n{output[name].to_string(index=False)}')
files.download(OUTPUT_FILE)
if os.path.exists(cache_path):
    files.download(cache_path)
print('Done:', OUTPUT_FILE)
