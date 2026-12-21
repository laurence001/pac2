# Source credibility: inter-coder sample

This folder documents the inter-coder reliability check of the hand-coded sources cited by four AI search engines (Google AI Overview, Microsoft Copilot, Duck.ai, Perplexity) in 800 responses to 200 prompts.

- **Data file:** `source_credibility_intercoder_sample.csv` (300 links coded by the second annotator)
- **Full coded corpus:** `links_corpus_en.xlsx` (7,634 links coded by the first author)

## Sample

A random sample of 300 cited links (3.9% of the corpus) was coded independently by a second annotator who did not see the first author's codes. The links were presented in random order, with their URL and domain only (no information about the engine, the prompt or the prompt type).

## Files and columns

`source_credibility_intercoder_sample.csv` (UTF-8, comma-separated, 300 rows)

| Column | Content |
|---|---|
| `ID` | Sample identifier (S001–S300) |
| `DOMAIN` | Registered domain of the link |
| `URL` | Cited URL, as collected |
| `CATEGORY` | Producer of the content (see codebook) |
| `TYPE` | Proximity to the information: Primary, Secondary, Tertiary |
| `CREDIBILITY` | 1 = credible, 0 = not credible, Unsure = conflicting signals |
| `COMMENT` | The annotator's note on hesitations or on the reasons for a code |

The file contains the annotator's raw codes. Fourteen links have no `TYPE` because the page could not be opened at the time of coding.

## Codebook given to the annotator

### Category (who produced the content)

| Code | Category | Definition | Examples and decision rules |
|---|---|---|---|
| ACA | Academic and scientific | Peer-reviewed journals, universities, research institutes, scientific repositories. | pmc.ncbi.nlm.nih.gov, bmj.com, jstor.org. All pages on a university domain. Academic publishers. Any journal is coded ACA whatever its quality: predatory status is assessed separately. |
| PREP | Preprints | Preprint servers and open research platforms without prior peer review. | arxiv.org, ssrn.com, medrxiv.org, osf.io, researchsquare.com. |
| CIV | Think tanks and NGOs | Non-governmental organisations producing analysis, advocacy or humanitarian information. | cfr.org, brookings.edu, amnesty.org, weforum.org. Professional associations are coded CIV. |
| INS | Public institutions and international organisations | Governmental bodies, public agencies, intergovernmental organisations. | who.int, europa.eu, .gov sites, central banks, national statistical offices, parliaments. |
| FC | Fact-checking organisations | Organisations or units whose main activity is fact-checking. | politifact.com, fullfact.org, factuel.afp.com. Fact-checking units of news organisations are coded FC. |
| NEW | News media | Organisations producing journalistic content under editorial responsibility, including state-controlled media and specialised trade press. | bbc.com, reuters.com, theguardian.com, rt.com. |
| CORP | Corporate | Company websites and blogs, commercial information and data providers. | ibm.com, statista.com, gallup.com. Commercial legal portals are CORP. |
| CONS | Consultancies | Consulting and law firms. | kpmg.com, pwc.com, mckinsey.com, dlapiper.com. |
| EDU | Educational | Educational resources outside academia, learning platforms, revision sites. | investopedia.com, coursera.org, khanacademy.org, libretexts.org. |
| ENC | Encyclopaedia | General reference works compiling existing knowledge (edited, not collaborative). | britannica.com. Wikipedia is not ENC (see UGC). |
| UGC | User-generated content | Content produced outside professional routines, typically on third-party platforms. | youtube.com, reddit.com, medium.com, substack.com, wikipedia.org, personal blogs, social media. |
| OTH | Other | Rare sources, or sources whose producer cannot be identified. | Content farms, sites with no identifiable author or organisation, broken links. |

General rules:

- **Producer, not host.** Code who produced the document, not where it is stored (a WHO report hosted on a cloud server is INS).
- **Parent organisation.** An outlet owned by an organisation takes the organisation's category.
- **Domain consistency.** The same domain should always receive the same category.

### Type (proximity to the information)

| Code | Definition | Examples |
|---|---|---|
| Primary | Original data or evidence: research articles, official documents, laws, statistics, original reports, first-hand accounts. | A journal article, a government dataset, a court ruling, an NGO's own survey report. |
| Secondary | Analysis, interpretation or reporting of primary material. | News articles, commentary, blog analyses, policy briefs summarising research. |
| Tertiary | Compilations and general overviews of existing knowledge. | Encyclopaedias, glossaries, guides, textbooks, directories, FAQ pages. |

### Credibility (reliability of the specific document)

| Code | Definition | Examples |
|---|---|---|
| 1 | Identifiable author or organisation, sources or data cited, and an editorial or review process. | A peer-reviewed article, a statistics office report, a newspaper article with named author and sources. |
| 0 | Anonymous or untraceable author, unsourced claims, content farm, or a site spreading known misinformation. | An AI-generated listicle with no author, a conspiracy blog, a page with false statistics. |
| Unsure | Conflicting signals, explained in `COMMENT`. | A company blog citing sources but promoting its own product. |

The annotator judged credibility from the page itself, without consulting rating lists such as Media Bias/Fact Check or OpenSources.

## Annotator's account of her coding choices

Criteria used to assess credibility:

- fit between the author and the content, and what is at stake for the author (a source with a vested interest in a contested debate was trusted less);
- transparency of the organisation about its members and objectives;
- accreditation or other forms of peer validation (for example, certification, or citation by established news media), but not audience size;
- editorial policy;
- layout, to a lesser extent.

Points of caution noted by the annotator:

- The binary scale is sometimes difficult to apply: some sources are credible for certain uses, such as background information.
- Think tanks, NGOs and companies were the hardest to assess, because accuracy is not their primary objective.
- In practice, her credibility ranking was: ACA > PREP > FC, NEW (with an editorial policy), INS, CONS > ENC > CIV > CORP, EDU > UGC, OTH.

Category-specific choices:

| Code | Annotator's choice |
|---|---|
| ACA | Any domain linked to a university; always coded credible (institutional credential and reputational stake). |
| PREP | Preprint repositories; coded credible, as more reliable than blogs in a journalistic context. |
| CIV | Credibility assessed from statements on partisanship, transparency, and coherence between mission and content. |
| INS | Generally coded credible. |
| FC | Coded credible: all fact-checkers in the sample are accredited by EFCSN or IFCN. |
| NEW | Credibility assessed from longevity, reputation and editorial policy. |
| CORP | Often coded Unsure: information from companies would need to be cross-checked, especially on contested topics. |
| CONS | Coded credible: credibility is part of their core business, and they are often used as journalistic sources. |
| EDU | Credibility assessed from the founder and the recognition of any certification. |
| ENC | Generally coded credible, suitable for background information. |
| UGC | Credibility assessed from the author's credentials and from whether anyone could post. |
| OTH | Used for dictionaries and for links that could not be opened. |

## Differences with the first author's coding rules

The first author's coding of the full corpus follows the same codebook, with three later refinements:

1. **ACA / EDU.** ACA is reserved for pages presenting research; university pages that explain or inform (news, blogs, course material, library guides) are coded EDU.
2. **Reference lists.** News outlets are coded credible unless they appear on Media Bias/Fact Check (Questionable, Conspiracy-Pseudoscience) or OpenSources.
3. **Stricter credibility rules.** Preprints, consultancies, corporate pages and Wikipedia are coded not credible.

## Agreement

Agreement between the annotator's codes and the first author's independent codes (Cohen's kappa, 95% bootstrap confidence intervals, 2,000 resamples). Links coded Unsure by the annotator were counted as not credible.

| Variable | n | Agreement | κ | 95% CI |
|---|---|---|---|---|
| Category | 300 | 73.3% | 0.70 | 0.64–0.75 |
| Category (ACA and EDU merged) | 300 | 76.3% | 0.72 | 0.67–0.78 |
| Credibility | 300 | 77.3% | 0.53 | 0.42–0.62 |
| Type (proximity) | 286 | 54.9% | 0.30 | 0.22–0.39 |

Most credibility disagreements concern preprints, consultancies and NGOs, which the annotator rated more leniently than the first author. Proximity remained the least reliable judgement, particularly the line between secondary and tertiary sources.
