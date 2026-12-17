"""Live academic research paper discovery across OpenAlex, Crossref, Semantic Scholar, and arXiv."""

import html
import re
import xml.etree.ElementTree as ET
from typing import Any, Dict, List, Optional, Tuple

import requests

from config import (
    API_TIMEOUT_SECONDS,
    CROSSREF_MAILTO,
    MAX_UPLOAD_BYTES,
    OPENALEX_EMAIL,
    SEMANTIC_SCHOLAR_API_KEY,
)
from services.pdf_service import classify_research_field

USER_AGENT = "AIScientificLiteratureTracker/2.0"


def _clean_text(text: Optional[str]) -> str:
    if not text:
        return ""
    stripped = re.sub(r"<[^>]+>", " ", html.unescape(str(text)))
    return re.sub(r"\s+", " ", stripped).strip()


def _reconstruct_openalex_abstract(inv_index: Optional[Dict[str, List[int]]]) -> str:
    if not inv_index or not isinstance(inv_index, dict):
        return ""
    positions: Dict[int, str] = {}
    for word, pos_list in inv_index.items():
        for pos in pos_list:
            positions[pos] = word
    if not positions:
        return ""
    return " ".join(positions[i] for i in sorted(positions.keys()))


def search_openalex(
    query: str,
    limit: int = 10,
    year_from: Optional[int] = None,
    year_to: Optional[int] = None,
    author: str = "",
) -> Tuple[List[Dict[str, Any]], Optional[str]]:
    url = "https://api.openalex.org/works"
    search_terms = " ".join(part for part in [query.strip(), author.strip()] if part).strip()
    params: Dict[str, Any] = {
        "search": search_terms,
        "per-page": min(max(limit, 1), 25),
    }
    filters = []
    if year_from:
        filters.append(f"from_publication_date:{year_from}-01-01")
    if year_to:
        filters.append(f"to_publication_date:{year_to}-12-31")
    if filters:
        params["filter"] = ",".join(filters)
    if OPENALEX_EMAIL:
        params["mailto"] = OPENALEX_EMAIL

    try:
        resp = requests.get(url, params=params, headers={"User-Agent": USER_AGENT}, timeout=API_TIMEOUT_SECONDS)
        resp.raise_for_status()
        items = resp.json().get("results", [])
        results: List[Dict[str, Any]] = []
        for item in items:
            authors = []
            author_ids = []
            for auth in item.get("authorships", []):
                author_obj = auth.get("author") or {}
                name = author_obj.get("display_name")
                if name:
                    authors.append(name)
                    author_ids.append({"name": name, "id": author_obj.get("id") or ""})

            abstract = _reconstruct_openalex_abstract(item.get("abstract_inverted_index"))
            venue = ((item.get("primary_location") or {}).get("source") or {}).get("display_name") or ""
            oa_pdf = ((item.get("open_access") or {}).get("oa_url")) or ((item.get("best_oa_location") or {}).get("pdf_url")) or ""
            doi = (item.get("doi") or "").replace("https://doi.org/", "")
            topics = [c.get("display_name") for c in item.get("concepts", [])[:5] if c.get("display_name")]
            title = _clean_text(item.get("display_name") or item.get("title") or "Untitled")
            field = classify_research_field(f"{title} {abstract} {' '.join(topics)}")

            results.append({
                "external_id": item.get("id") or doi or title,
                "title": title,
                "authors": authors,
                "author_ids": author_ids,
                "publication_year": item.get("publication_year"),
                "abstract": abstract,
                "journal_or_venue": venue,
                "doi": doi,
                "citation_count": item.get("cited_by_count"),
                "topics": topics,
                "research_field": field,
                "source": "OpenAlex",
                "paper_url": item.get("id") or (f"https://doi.org/{doi}" if doi else ""),
                "pdf_url": oa_pdf,
            })
        return results, None
    except Exception as err:
        return [], f"OpenAlex error: {err}"


def search_crossref(
    query: str,
    limit: int = 10,
    year_from: Optional[int] = None,
    year_to: Optional[int] = None,
    author: str = "",
) -> Tuple[List[Dict[str, Any]], Optional[str]]:
    url = "https://api.crossref.org/works"
    params: Dict[str, Any] = {
        "rows": min(max(limit, 1), 25),
    }
    if query.strip():
        params["query"] = query.strip()
    if author.strip():
        params["query.author"] = author.strip()
    filters = []
    if year_from:
        filters.append(f"from-pub-date:{year_from}-01-01")
    if year_to:
        filters.append(f"until-pub-date:{year_to}-12-31")
    if filters:
        params["filter"] = ",".join(filters)
    if CROSSREF_MAILTO:
        params["mailto"] = CROSSREF_MAILTO

    try:
        resp = requests.get(url, params=params, headers={"User-Agent": USER_AGENT}, timeout=API_TIMEOUT_SECONDS)
        resp.raise_for_status()
        items = resp.json().get("message", {}).get("items", [])
        results: List[Dict[str, Any]] = []
        for item in items:
            title_list = item.get("title") or []
            title = _clean_text(title_list[0] if title_list else "Untitled")
            authors = []
            author_ids = []
            for a in item.get("author", []):
                name = " ".join(p for p in [a.get("given", ""), a.get("family", "")] if p).strip()
                if name:
                    authors.append(name)
                    author_ids.append({"name": name, "id": a.get("ORCID") or ""})

            year = None
            issued = (item.get("issued") or {}).get("date-parts") or [[]]
            if issued and issued[0] and issued[0][0] is not None:
                try:
                    year = int(issued[0][0])
                except (TypeError, ValueError):
                    year = None

            doi = item.get("DOI") or ""
            venue_list = item.get("container-title") or []
            venue = _clean_text(venue_list[0] if venue_list else "")
            abstract = _clean_text(item.get("abstract"))
            topics = item.get("subject") or []
            pdf_url = ""
            for link in item.get("link", []):
                if "pdf" in (link.get("content-type") or "").lower():
                    pdf_url = link.get("URL") or ""
                    break

            results.append({
                "external_id": doi or item.get("URL") or title,
                "title": title,
                "authors": authors,
                "author_ids": author_ids,
                "publication_year": year,
                "abstract": abstract,
                "journal_or_venue": venue,
                "doi": doi,
                "citation_count": item.get("is-referenced-by-count"),
                "topics": topics[:5],
                "research_field": classify_research_field(f"{title} {abstract} {' '.join(topics)}"),
                "source": "Crossref",
                "paper_url": item.get("URL") or (f"https://doi.org/{doi}" if doi else ""),
                "pdf_url": pdf_url,
            })
        return results, None
    except Exception as err:
        return [], f"Crossref error: {err}"


def search_semantic_scholar(
    query: str,
    limit: int = 10,
    year_from: Optional[int] = None,
    year_to: Optional[int] = None,
    author: str = "",
) -> Tuple[List[Dict[str, Any]], Optional[str]]:
    url = "https://api.semanticscholar.org/graph/v1/paper/search"
    search_terms = " ".join(part for part in [query.strip(), author.strip()] if part).strip()
    params: Dict[str, Any] = {
        "query": search_terms,
        "limit": min(max(limit, 1), 25),
        "fields": "title,authors,year,abstract,venue,externalIds,citationCount,fieldsOfStudy,url,openAccessPdf",
    }
    if year_from and year_to:
        params["year"] = f"{year_from}-{year_to}"
    elif year_from:
        params["year"] = f"{year_from}-"
    elif year_to:
        params["year"] = f"-{year_to}"

    headers = {"User-Agent": USER_AGENT}
    if SEMANTIC_SCHOLAR_API_KEY:
        headers["x-api-key"] = SEMANTIC_SCHOLAR_API_KEY

    try:
        resp = requests.get(url, params=params, headers=headers, timeout=API_TIMEOUT_SECONDS)
        if resp.status_code == 429:
            return [], "Semantic Scholar rate limit reached (HTTP 429). Try again shortly or configure SEMANTIC_SCHOLAR_API_KEY."
        resp.raise_for_status()
        items = resp.json().get("data", [])
        results: List[Dict[str, Any]] = []
        for item in items:
            authors = []
            author_ids = []
            for a in item.get("authors", []):
                name = a.get("name")
                if name:
                    authors.append(name)
                    author_ids.append({"name": name, "id": str(a.get("authorId") or "")})

            ext_ids = item.get("externalIds") or {}
            doi = ext_ids.get("DOI") or ""
            oa_pdf = (item.get("openAccessPdf") or {}).get("url") or ""
            topics = item.get("fieldsOfStudy") or []
            title = _clean_text(item.get("title") or "Untitled")
            abstract = _clean_text(item.get("abstract"))

            results.append({
                "external_id": item.get("paperId") or doi or title,
                "title": title,
                "authors": authors,
                "author_ids": author_ids,
                "publication_year": item.get("year"),
                "abstract": abstract,
                "journal_or_venue": item.get("venue") or "",
                "doi": doi,
                "citation_count": item.get("citationCount"),
                "topics": topics[:5],
                "research_field": classify_research_field(f"{title} {abstract} {' '.join(topics)}"),
                "source": "Semantic Scholar",
                "paper_url": item.get("url") or (f"https://doi.org/{doi}" if doi else ""),
                "pdf_url": oa_pdf,
            })
        return results, None
    except Exception as err:
        return [], f"Semantic Scholar error: {err}"


def search_arxiv(
    query: str,
    limit: int = 10,
    author: str = "",
) -> Tuple[List[Dict[str, Any]], Optional[str]]:
    url = "https://export.arxiv.org/api/query"
    clauses = []
    if query.strip():
        clauses.append(f"all:{query.strip()}")
    if author.strip():
        clauses.append(f"au:{author.strip()}")
    search_query = " AND ".join(clauses) if clauses else "all:machine learning"

    params = {
        "search_query": search_query,
        "start": 0,
        "max_results": min(max(limit, 1), 25),
    }
    try:
        resp = requests.get(url, params=params, headers={"User-Agent": USER_AGENT}, timeout=API_TIMEOUT_SECONDS)
        resp.raise_for_status()
        root = ET.fromstring(resp.text)
        ns = {"atom": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}

        results: List[Dict[str, Any]] = []
        for entry in root.findall("atom:entry", ns):
            title = _clean_text(entry.findtext("atom:title", default="Untitled", namespaces=ns))
            abstract = _clean_text(entry.findtext("atom:summary", default="", namespaces=ns))
            published = entry.findtext("atom:published", default="", namespaces=ns)
            year = int(published[:4]) if len(published) >= 4 and published[:4].isdigit() else None

            authors = []
            author_ids = []
            for a_el in entry.findall("atom:author", ns):
                name = _clean_text(a_el.findtext("atom:name", default="", namespaces=ns))
                if name:
                    authors.append(name)
                    author_ids.append({"name": name, "id": ""})

            entry_id = entry.findtext("atom:id", default="", namespaces=ns)
            pdf_url = ""
            for link_el in entry.findall("atom:link", ns):
                if link_el.attrib.get("title") == "pdf" or link_el.attrib.get("type") == "application/pdf":
                    pdf_url = link_el.attrib.get("href", "")
            if not pdf_url and "/abs/" in entry_id:
                pdf_url = entry_id.replace("/abs/", "/pdf/") + ".pdf"

            topics = [c.attrib.get("term", "") for c in entry.findall("atom:category", ns) if c.attrib.get("term")]
            doi_el = entry.find("arxiv:doi", ns)
            doi = doi_el.text.strip() if doi_el is not None and doi_el.text else ""

            results.append({
                "external_id": entry_id or title,
                "title": title,
                "authors": authors,
                "author_ids": author_ids,
                "publication_year": year,
                "abstract": abstract,
                "journal_or_venue": "arXiv Preprint",
                "doi": doi,
                "citation_count": None,
                "topics": topics[:5],
                "research_field": classify_research_field(f"{title} {abstract} {' '.join(topics)}"),
                "source": "arXiv",
                "paper_url": entry_id,
                "pdf_url": pdf_url,
            })
        return results, None
    except Exception as err:
        return [], f"arXiv error: {err}"


def deduplicate_papers(papers: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    by_key: Dict[str, Dict[str, Any]] = {}
    for p in papers:
        doi_key = (p.get("doi") or "").strip().lower()
        title_key = re.sub(r"\W+", "", (p.get("title") or "").lower())
        key = doi_key if doi_key else title_key
        if not key:
            continue
        if key not in by_key:
            by_key[key] = p
        else:
            existing = by_key[key]
            if not existing.get("abstract") and p.get("abstract"):
                existing["abstract"] = p["abstract"]
            if not existing.get("pdf_url") and p.get("pdf_url"):
                existing["pdf_url"] = p["pdf_url"]
            if existing.get("citation_count") is None and p.get("citation_count") is not None:
                existing["citation_count"] = p["citation_count"]
            if not existing.get("doi") and p.get("doi"):
                existing["doi"] = p["doi"]
            if p.get("source") and p["source"] not in existing["source"]:
                existing["source"] = f"{existing['source']}, {p['source']}"
    return list(by_key.values())


def search_academic_papers(
    query: str,
    sources: Optional[List[str]] = None,
    limit_per_source: int = 8,
    year_from: Optional[int] = None,
    year_to: Optional[int] = None,
    author: str = "",
    field_filter: str = "All",
    sort_by: str = "Relevance",
) -> Tuple[List[Dict[str, Any]], List[str]]:
    selected = sources or ["OpenAlex", "Crossref", "Semantic Scholar", "arXiv"]
    all_papers: List[Dict[str, Any]] = []
    warnings: List[str] = []

    if "OpenAlex" in selected:
        res, err = search_openalex(query, limit=limit_per_source, year_from=year_from, year_to=year_to, author=author)
        all_papers.extend(res)
        if err:
            warnings.append(err)

    if "Crossref" in selected:
        res, err = search_crossref(query, limit=limit_per_source, year_from=year_from, year_to=year_to, author=author)
        all_papers.extend(res)
        if err:
            warnings.append(err)

    if "Semantic Scholar" in selected:
        res, err = search_semantic_scholar(query, limit=limit_per_source, year_from=year_from, year_to=year_to, author=author)
        all_papers.extend(res)
        if err:
            warnings.append(err)

    if "arXiv" in selected:
        res, err = search_arxiv(query, limit=limit_per_source, author=author)
        if year_from or year_to:
            res = [
                p for p in res
                if p.get("publication_year") is None
                or (
                    (not year_from or p["publication_year"] >= year_from)
                    and (not year_to or p["publication_year"] <= year_to)
                )
            ]
        all_papers.extend(res)
        if err:
            warnings.append(err)

    merged = deduplicate_papers(all_papers)

    if field_filter and field_filter != "All":
        merged = [p for p in merged if p.get("research_field") == field_filter]

    if sort_by == "Newest Year":
        merged.sort(key=lambda p: p.get("publication_year") or 0, reverse=True)
    elif sort_by == "Oldest Year":
        merged.sort(key=lambda p: p.get("publication_year") or 9999)
    elif sort_by == "Highest Citations":
        merged.sort(key=lambda p: p.get("citation_count") if p.get("citation_count") is not None else -1, reverse=True)

    return merged, warnings


def download_open_access_pdf(pdf_url: str) -> Tuple[Optional[bytes], Optional[str]]:
    if not pdf_url or not pdf_url.startswith(("http://", "https://")):
        return None, "No valid open-access PDF URL is available for this paper."
    try:
        resp = requests.get(
            pdf_url,
            headers={"User-Agent": USER_AGENT},
            timeout=20,
            stream=True,
        )
        resp.raise_for_status()
        chunks = []
        total = 0
        for chunk in resp.iter_content(chunk_size=65536):
            if chunk:
                total += len(chunk)
                if total > MAX_UPLOAD_BYTES:
                    return None, "Remote PDF exceeds maximum allowed upload size."
                chunks.append(chunk)
        data = b"".join(chunks)
        if not data[:1024].lstrip().startswith(b"%PDF-"):
            return None, "The publisher link did not return a direct PDF (likely HTML landing/paywall page)."
        return data, None
    except Exception as err:
        return None, f"Could not download open-access PDF: {err}"
