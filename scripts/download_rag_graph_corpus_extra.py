import json
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path
from xml.etree import ElementTree as ET

ROOT = Path('raw/rag_graph_corpus')
WIKI_DIR = ROOT / 'wikipedia_ai_ir_kg'
PAPER_DIR = ROOT / 'rag_papers_arxiv'
MANIFEST = ROOT / 'manifest.json'
USER_AGENT = 'RAG-Experiment-DatasetBuilder/1.0 (educational corpus build; slow supplemental fetch)'


def slug(text):
    text = text.lower().strip()
    text = re.sub(r'[^a-z0-9]+', '_', text)
    return re.sub(r'_+', '_', text).strip('_')


def fetch_text(url):
    req = urllib.request.Request(url, headers={'User-Agent': USER_AGENT})
    with urllib.request.urlopen(req, timeout=90) as resp:
        return resp.read().decode('utf-8', errors='replace')


def fetch_json(url):
    return json.loads(fetch_text(url))


def load_manifest():
    if MANIFEST.exists():
        return json.loads(MANIFEST.read_text(encoding='utf-8'))
    return {'wikipedia': [], 'arxiv': []}


def save_manifest(manifest):
    MANIFEST.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding='utf-8')


def add_wikipedia(manifest):
    titles = [
        'Ontology (information science)',
        'Graph database',
        'Community structure',
        'Cluster analysis',
        'PageRank',
        'Okapi BM25',
        'Word embedding',
        'Sentence embedding',
        'BERT (language model)',
        'GPT-3',
        'OpenAI',
        'Google DeepMind',
        'Anthropic',
        'Hallucination (artificial intelligence)',
        'Knowledge representation and reasoning',
        'Document classification',
        'Text mining',
        'Latent semantic analysis',
        'Recommender system',
        'Search engine indexing',
        'Data mining',
        'Machine learning',
        'Deep learning',
        'Artificial neural network',
        'Embedding',
        'Graph theory',
        'Social network analysis',
        'Semantic Web',
        'SPARQL',
        'Resource Description Framework',
    ]
    existing = {item.get('title') for item in manifest.get('wikipedia', [])}
    chunks = [titles[i:i + 10] for i in range(0, len(titles), 10)]
    for chunk in chunks:
        wanted = [title for title in chunk if title not in existing]
        if not wanted:
            continue
        params = urllib.parse.urlencode({
            'action': 'query',
            'format': 'json',
            'prop': 'extracts|info',
            'explaintext': 1,
            'exsectionformat': 'wiki',
            'redirects': 1,
            'inprop': 'url',
            'titles': '|'.join(wanted),
        })
        try:
            data = fetch_json('https://en.wikipedia.org/w/api.php?' + params)
            for page in data.get('query', {}).get('pages', {}).values():
                if 'missing' in page:
                    print(f"missing wiki: {page.get('title')}")
                    continue
                actual = page.get('title', '')
                extract = page.get('extract', '').strip()
                if len(extract) < 1000:
                    print(f'skip short wiki: {actual}')
                    continue
                path = WIKI_DIR / f'{slug(actual)}.md'
                path.write_text(f'# {actual}\n\nSource: {page.get("fullurl", "")}\nCorpus: Wikipedia AI/IR/KG background\n\n{extract}\n', encoding='utf-8')
                record = {'title': actual, 'path': str(path).replace('\\', '/'), 'source': page.get('fullurl', '')}
                if actual not in existing:
                    manifest.setdefault('wikipedia', []).append(record)
                    existing.add(actual)
                print(f'wiki ok: {actual}')
        except Exception as exc:
            print(f'wiki batch failed: {wanted}: {exc}')
        save_manifest(manifest)
        time.sleep(6)


def add_arxiv_search(manifest):
    existing_ids = {item.get('arxiv_id', '').split('v')[0] for item in manifest.get('arxiv', [])}
    queries = [
        'all:"retrieval augmented generation"',
        'all:"GraphRAG" OR all:"graph retrieval augmented generation"',
        'all:"RAG evaluation" OR all:"retrieval augmented generation evaluation"',
    ]
    ns = {'a': 'http://www.w3.org/2005/Atom'}
    for query in queries:
        params = urllib.parse.urlencode({
            'search_query': query,
            'start': 0,
            'max_results': 15,
            'sortBy': 'relevance',
            'sortOrder': 'descending',
        })
        try:
            root = ET.fromstring(fetch_text('https://export.arxiv.org/api/query?' + params))
            for entry in root.findall('a:entry', ns):
                title = ' '.join((entry.findtext('a:title', default='', namespaces=ns) or '').split())
                summary = ' '.join((entry.findtext('a:summary', default='', namespaces=ns) or '').split())
                arxiv_url = entry.findtext('a:id', default='', namespaces=ns) or ''
                paper_id = arxiv_url.rstrip('/').split('/')[-1]
                base_id = paper_id.split('v')[0]
                haystack = f'{title} {summary}'.lower()
                if base_id in existing_ids:
                    continue
                if not any(term in haystack for term in ['retrieval-augmented', 'retrieval augmented', 'rag', 'graphrag', 'question answering']):
                    continue
                authors = [a.findtext('a:name', default='', namespaces=ns) for a in entry.findall('a:author', ns)]
                published = entry.findtext('a:published', default='', namespaces=ns) or ''
                categories = [c.attrib.get('term', '') for c in entry.findall('a:category', ns)]
                pdf = ''
                for link in entry.findall('a:link', ns):
                    if link.attrib.get('title') == 'pdf':
                        pdf = link.attrib.get('href', '')
                path = PAPER_DIR / f'{slug(paper_id + "_" + title)[:120]}.md'
                content = '\n'.join([
                    f'# {title}', '', f'ArXiv ID: {paper_id}', f'Source: {arxiv_url}',
                    f'PDF: {pdf}', f'Published: {published}', f'Authors: {", ".join(authors)}',
                    f'Categories: {", ".join(categories)}', 'Corpus: RAG research papers metadata and abstracts',
                    '', '## Abstract', '', summary, '',
                ])
                path.write_text(content, encoding='utf-8')
                manifest.setdefault('arxiv', []).append({'title': title, 'arxiv_id': paper_id, 'path': str(path).replace('\\', '/'), 'source': arxiv_url, 'pdf': pdf})
                existing_ids.add(base_id)
                print(f'arxiv ok: {paper_id} {title[:70]}')
        except Exception as exc:
            print(f'arxiv query failed: {query}: {exc}')
        save_manifest(manifest)
        time.sleep(4)


def main():
    WIKI_DIR.mkdir(parents=True, exist_ok=True)
    PAPER_DIR.mkdir(parents=True, exist_ok=True)
    manifest = load_manifest()
    add_wikipedia(manifest)
    add_arxiv_search(manifest)
    save_manifest(manifest)
    print(json.dumps({'wikipedia_files': len(manifest.get('wikipedia', [])), 'arxiv_files': len(manifest.get('arxiv', []))}, indent=2))


if __name__ == '__main__':
    main()
