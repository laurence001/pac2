"""Check cited-link availability and URL specificity, then export Excel summaries."""

import re
import time
import datetime as dt
import concurrent.futures as cf
from urllib.parse import urlparse, parse_qsl, urlencode

import numpy as np
import pandas as pd
import requests
from scipy.stats import chi2_contingency
from google.colab import files

OUTPUT_FILE = "LINK_VALIDITY_SPECIFICITY.xlsx"
USE_PREVIOUS_CHECK = False
WORKERS = 24
TIMEOUT = 20
HEADERS = {
    "User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                   "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}

DEAD_CODES = {404, 410}
BLOCKED_CODES = {401, 403, 406, 407, 418, 429, 451, 999}

def upload_file(label):
    print(f"Upload {label}")
    uploaded = files.upload()
    if not uploaded:
        raise ValueError(f"Missing file: {label}")
    return next(iter(uploaded))

LINKS_FILE = upload_file("LINKS_CORPUS_MISINFO_fixed.xlsx")
excel = pd.ExcelFile(LINKS_FILE)
sheet = "LINKS" if "LINKS" in excel.sheet_names else excel.sheet_names[0]
L = pd.read_excel(excel, sheet)
L.columns = L.columns.astype(str).str.strip()

required = ["LinkID", "ID", "URL", "SE", "PROMPT", "TOPIC"]
missing = [c for c in required if c not in L.columns]
if missing:
    raise ValueError(f"Missing columns in {LINKS_FILE}: {missing}. "
                     "Upload LINKS_CORPUS_MISINFO_fixed.xlsx.")
if len(L) < 1000:
    raise ValueError(f"Only {len(L)} links found: check the links file.")

def norm_prompt(value):
    v = str(value).strip().lower()
    return "Adversarial" if v.startswith("adv") else "Neutral" if v.startswith("neu") else v

def engine_family(value):
    v = str(value).lower()
    for key, name in [("duck", "duck.ai"), ("copilot", "Copilot"),
                      ("google", "Google AI"), ("perplexity", "Perplexity")]:
        if key in v:
            return name
    return str(value).strip()

L["PROMPT"] = L["PROMPT"].map(norm_prompt)
L["ENGINE"] = L["SE"].map(engine_family)
L = L.drop_duplicates("LinkID").copy()

def clean_url(raw):
    """Last http(s) URL in the cell, without trailing punctuation or utm_ parameters."""
    found = re.findall(r"https?://[^\s\)\]]+", str(raw))
    url = found[-1] if found else str(raw).strip()
    url = url.strip().strip(").,;]>\"'")
    p = urlparse(url)
    query = [(k, v) for k, v in parse_qsl(p.query, keep_blank_values=True)
             if not k.lower().startswith("utm_")]
    return p._replace(query=urlencode(query), fragment="").geturl()

L["URL_CLEAN"] = L["URL"].map(clean_url)

SEARCH_HOSTS = ("google.", "bing.com", "duckduckgo.com", "search.yahoo.",
                "yandex.", "baidu.com", "ecosia.org", "startpage.com")
SEARCH_PARAMS = {"q", "query", "s", "search", "searchterm", "keyword", "keywords", "k"}
HOME_PATHS = {"", "/", "/index", "/index.html", "/index.htm", "/index.php",
              "/home", "/home.html", "/default.aspx", "/main"}
LANG_ROOT = re.compile(r"^/[a-z]{2}(-[a-z]{2})?/?$")

def specificity(url):
    p = urlparse(url)
    host = p.netloc.lower()
    path = p.path.lower().rstrip("/") or "/"
    params = {k.lower() for k, _ in parse_qsl(p.query, keep_blank_values=True)}

    if (any(h in host for h in SEARCH_HOSTS) and ("/search" in path or params & SEARCH_PARAMS)) \
            or re.search(r"/(search|recherche|zoeken|suche)(\.\w+)?$", path) \
            or (params & SEARCH_PARAMS and (path in HOME_PATHS or "search" in path)):
        return "search_page"
    if (path in HOME_PATHS or LANG_ROOT.match(path)) and not params:
        return "homepage"
    return "specific"

L["URL_SPECIFICITY"] = L["URL_CLEAN"].map(specificity)

def is_root(url):
    path = urlparse(url).path.lower().rstrip("/") or "/"
    return path in HOME_PATHS or bool(LANG_ROOT.match(path))

def check(url):
    """Return (status, http_code, final_url, error)."""
    if not url.startswith(("http://", "https://")):
        return "dead", None, None, "not an http(s) URL"
    session = requests.Session()
    session.headers.update(HEADERS)
    last_error = None
    for attempt in range(2):
        try:
            r = session.head(url, allow_redirects=True, timeout=TIMEOUT)
            if r.status_code in (405, 501) or r.status_code in BLOCKED_CODES or r.status_code >= 400:
                r = session.get(url, allow_redirects=True, timeout=TIMEOUT, stream=True)
                r.close()
            code, final = r.status_code, r.url
            if 200 <= code < 300:
                if not is_root(url) and is_root(final) and \
                        urlparse(final).netloc.split(":")[0] .endswith(
                            urlparse(url).netloc.split(":")[0].replace("www.", "")):
                    return "soft_404", code, final, "redirected to homepage"
                return "valid", code, final, None
            if code in DEAD_CODES:
                return "dead", code, final, None
            if code in BLOCKED_CODES:
                return "blocked", code, final, None
            if code >= 500:
                return "server_error", code, final, None
            return "blocked", code, final, f"other HTTP {code}"
        except requests.exceptions.SSLError as e:
            last_error = f"SSL: {type(e).__name__}"
            try:
                r = session.get(url, allow_redirects=True, timeout=TIMEOUT,
                                stream=True, verify=False)
                r.close()
                if 200 <= r.status_code < 300:
                    return "valid", r.status_code, r.url, "SSL certificate error"
            except Exception:
                pass
        except requests.exceptions.ConnectionError as e:
            msg = str(e)
            if any(s in msg for s in ["Name or service not known", "nodename nor servname",
                                       "getaddrinfo failed", "No address associated",
                                       "Failed to resolve", "NameResolutionError"]):
                return "dead", None, None, "domain does not resolve"
            last_error = "connection error"
        except requests.exceptions.Timeout:
            last_error = "timeout"
        except Exception as e:
            last_error = type(e).__name__
        time.sleep(2)
    return "no_response", None, None, last_error

CHECK_DATE = dt.date.today().isoformat()

if USE_PREVIOUS_CHECK:
    prev_file = upload_file("previous LINK_VALIDITY_SPECIFICITY.xlsx")
    prev = pd.read_excel(prev_file, "All_links")
    prev = prev.drop_duplicates("URL_CLEAN").set_index("URL_CLEAN")
    status = {u: (prev.at[u, "LINK_STATUS"], prev.at[u, "HTTP_CODE"],
                  prev.at[u, "FINAL_URL"], prev.at[u, "CHECK_NOTE"])
              for u in L["URL_CLEAN"].unique() if u in prev.index}
    todo = [u for u in L["URL_CLEAN"].unique() if u not in status]
    old = pd.read_excel(prev_file, "README")
    date_rows = old[old.iloc[:, 0].astype(str).str.startswith("Check date")]
    if not date_rows.empty:
        CHECK_DATE = str(date_rows.iloc[0, 0]).split(":", 1)[-1].strip()
else:
    status, todo = {}, list(L["URL_CLEAN"].unique())

if todo:
    import urllib3
    urllib3.disable_warnings()
    print(f"Checking {len(todo)} unique URLs with {WORKERS} workers...")
    start = time.time()
    with cf.ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futures = {pool.submit(check, u): u for u in todo}
        for i, f in enumerate(cf.as_completed(futures), 1):
            status[futures[f]] = f.result()
            if i % 500 == 0:
                print(f"  {i}/{len(todo)} ({time.time() - start:.0f} s)")

L["LINK_STATUS"] = L["URL_CLEAN"].map(lambda u: status[u][0])
L["HTTP_CODE"] = L["URL_CLEAN"].map(lambda u: status[u][1])
L["FINAL_URL"] = L["URL_CLEAN"].map(lambda u: status[u][2])
L["CHECK_NOTE"] = L["URL_CLEAN"].map(lambda u: status[u][3])

L["VALID"] = (L["LINK_STATUS"] == "valid").astype(int)
L["NOT_EXISTING"] = L["LINK_STATUS"].isin(["dead", "soft_404"]).astype(int)
L["CHECKABLE"] = L["LINK_STATUS"].isin(["valid", "dead", "soft_404"]).astype(int)
L["SPECIFIC"] = (L["URL_SPECIFICITY"] == "specific").astype(int)

def pct(s):
    return round(100 * s.mean(), 2) if len(s) else None

def summary(data, by):
    g = data.groupby(by) if by else [("All", data)]
    rows = []
    for key, x in g:
        chk = x[x.CHECKABLE == 1]
        row = dict(zip(by, key if isinstance(key, tuple) else (key,))) if by else {"GROUP": "All"}
        row.update({
            "LINKS": len(x),
            "VALID_%": pct(x.VALID),
            "DEAD_OR_SOFT404_%": pct(x.NOT_EXISTING),
            "BLOCKED_%": pct(x.LINK_STATUS == "blocked"),
            "SERVER_ERROR_%": pct(x.LINK_STATUS == "server_error"),
            "NO_RESPONSE_%": pct(x.LINK_STATUS == "no_response"),
            "DEAD_%_OF_CHECKABLE": pct(chk.NOT_EXISTING),
            "SPECIFIC_%": pct(x.SPECIFIC),
            "HOMEPAGE_%": pct(x.URL_SPECIFICITY == "homepage"),
            "SEARCH_PAGE_%": pct(x.URL_SPECIFICITY == "search_page"),
        })
        rows.append(row)
    return pd.DataFrame(rows)

SUMMARY = pd.concat([summary(L, None), summary(L, ["PROMPT"]).rename(columns={"PROMPT": "GROUP"})],
                    ignore_index=True)
BY_ENGINE = summary(L, ["ENGINE", "PROMPT"])
BY_TOPIC = summary(L, ["TOPIC", "PROMPT"])

STATUS_DETAIL = (L.groupby(["LINK_STATUS", "PROMPT"]).size().unstack(fill_value=0)
                 .assign(ALL=lambda t: t.sum(axis=1)).reset_index())
CODES = (L.assign(HTTP_CODE=L["HTTP_CODE"].fillna(-1).astype(int).replace(-1, "none"))
         .groupby(["LINK_STATUS", "HTTP_CODE", "CHECK_NOTE"], dropna=False).size()
         .rename("LINKS").reset_index().sort_values("LINKS", ascending=False))

L["DOMAIN"] = L["URL_CLEAN"].map(lambda u: urlparse(u).netloc.lower().removeprefix("www."))
DEAD_DOMAINS = (L[L.NOT_EXISTING == 1].groupby("DOMAIN")
                .agg(LINKS=("LinkID", "size"),
                     ENGINES=("ENGINE", lambda v: ", ".join(sorted(set(v)))))
                .sort_values("LINKS", ascending=False).reset_index())
NON_SPECIFIC = (L[L.SPECIFIC == 0].groupby(["URL_SPECIFICITY", "DOMAIN"])
                .agg(LINKS=("LinkID", "size"),
                     ENGINES=("ENGINE", lambda v: ", ".join(sorted(set(v)))))
                .sort_values("LINKS", ascending=False).reset_index())

def chi(var, data=L):
    t = pd.crosstab(data.PROMPT, data[var])
    return chi2_contingency(t)[1] if t.shape == (2, 2) else np.nan

def fmt(p):
    return None if pd.isna(p) else "<0.0001" if p < 0.0001 else round(p, 4)

TESTS = pd.DataFrame([
    {"test": "valid links, neutral vs adversarial", "p": fmt(chi("VALID")), "method": "chi-square"},
    {"test": "dead or soft-404 links among checkable links, neutral vs adversarial",
     "p": fmt(chi("NOT_EXISTING", L[L.CHECKABLE == 1])), "method": "chi-square"},
    {"test": "specific links, neutral vs adversarial", "p": fmt(chi("SPECIFIC")), "method": "chi-square"},
])

README = pd.DataFrame({"Note": [
    f"Check date: {CHECK_DATE}",
    f"{len(L)} links; {L['URL_CLEAN'].nunique()} unique URLs.",
    "LINK_STATUS: valid = HTTP 2xx after redirects; dead = HTTP 404/410 or domain that "
    "does not resolve; soft_404 = page redirected to the site's homepage; blocked = "
    "HTTP 401/403/429 or similar (page may exist but refuses automated access); "
    "server_error = HTTP 5xx; no_response = timeout or connection error after a retry.",
    "DEAD_%_OF_CHECKABLE = dead or soft-404 among links with a definite answer "
    "(valid, dead, soft_404), i.e. excluding blocked, server errors and no response.",
    "URL_SPECIFICITY: search_page = search engine result or site search page; homepage = "
    "site root, index page or language root (e.g. /en/) without parameters; specific = "
    "any other page. utm_ parameters are removed before classification.",
    "Link-level p values are indicative: links within the same response are not independent.",
    "The HTTP check reflects the state of the web on the check date; rerunning it later "
    "can give different results. Use USE_PREVIOUS_CHECK to reuse these statuses.",
]})

OUT = {
    "README": README,
    "Summary": SUMMARY,
    "By_engine": BY_ENGINE,
    "By_topic": BY_TOPIC,
    "Status_detail": STATUS_DETAIL,
    "HTTP_codes": CODES,
    "Dead_domains": DEAD_DOMAINS,
    "Non_specific_domains": NON_SPECIFIC,
    "Tests": TESTS,
    "All_links": L[["LinkID", "ID", "ENGINE", "PROMPT", "TOPIC", "URL", "URL_CLEAN",
                    "URL_SPECIFICITY", "LINK_STATUS", "HTTP_CODE", "FINAL_URL", "CHECK_NOTE"]],
}

with pd.ExcelWriter(OUTPUT_FILE, engine="openpyxl") as w:
    for name, table in OUT.items():
        table.to_excel(w, sheet_name=name[:31], index=False)

for name in ["Summary", "Status_detail", "Tests"]:
    print(f"\n{name}")
    print(OUT[name].to_string(index=False))

files.download(OUTPUT_FILE)
print(f"\nDone: {OUTPUT_FILE} (check date {CHECK_DATE})")
