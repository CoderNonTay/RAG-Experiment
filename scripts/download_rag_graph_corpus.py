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
USER_AGENT = 'RAG-Experiment-DatasetBuilder/1.0 (educational corpus build)'


def slug(text):
    text = text.lower().strip()
    text = re.sub(r'[^a-z0-9]+', '_', text)
    return re.sub(r'_+', '_', text).strip('_')


def fetch_json(url):
    req = urllib.request.Request(url, headers={'User-Agent': USER_AGENT})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read().decode('utf-8'))


def fetch_text(url):
    req = urllib.request.Request(url, headers={'User-Agent': USER_AGENT})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return resp.read().decode('utf-8', errors='replace')


def download_wikipedia(manifest):
    wiki_titles = [
        'Retrieval-augmented generation',
        'Information retrieval',
        'Knowledge graph',
        'Question answering',
        'Natural language processing',
        'Large language model',
        'Transformer (deep learning architecture)',
        'Attention (machine learning)',
        'Vector database',
        'Semantic search',
        'Named-entity recognition',
        'Entity linking',
        'Ontology (information science)',
        'Graph database',
        'Community structure',
        'Cluster analysis',
        'PageRank',
        'BM25',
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
    ]
    for title in wiki_titles:
        params = urllib.parse.urlencode({
            'action': 'query',
            'format': 'json',
            'prop': 'extracts|info',
            'explaintext': 1,
            'exsectionformat': 'wiki',
            'redirects': 1,
            'inprop': 'url',
            'titles': title,
        })
        try:
            data = fetch_json('https://en.wikipedia.org/w/api.php?' + params)
            page = next(iter(data['query']['pages'].values()))
            if 'missing' in page:
                print(f'missing wiki: {title}')
                continue
            actual = page.get('title', title)
            extract = page.get('extract', '').strip()
            if len(extract) < 1000:
                print(f'skip short wiki: {actual}')
                continue
            path = WIKI_DIR / f'{slug(actual)}.md'
            content = f'# {actual}\n\nSource: {page.get("fullurl", "")}\nCorpus: Wikipedia AI/IR/KG background\n\n{extract}\n'
            path.write_text(content, encoding='utf-8')
            manifest['wikipedia'].append({'title': actual, 'path': str(path).replace('\\', '/'), 'source': page.get('fullurl', '')})
            print(f'wiki ok: {actual}')
            time.sleep(0.2)
        except Exception as exc:
            print(f'wiki failed: {title}: {exc}')


def download_arxiv(manifest):
    arxiv_ids = [
        '2005.11401', '2002.08909', '2007.01282', '2208.03299', '2112.04426',
        '2310.11511', '2401.15884', '2403.14403', '2212.10496', '2404.16130',
        '2404.19650', '2401.18059', '2309.15217', '2312.10997', '2312.05708',
    ]
    try:
        url = 'https://export.arxiv.org/api/query?id_list=' + urllib.parse.quote(','.join(arxiv_ids)) + '&max_results=100'
        xml = fetch_text(url)
        ns = {'a': 'http://www.w3.org/2005/Atom'}
        root = ET.fromstring(xml)
        for entry in root.findall('a:entry', ns):
            title = ' '.join((entry.findtext('a:title', default='', namespaces=ns) or '').split())
            summary = ' '.join((entry.findtext('a:summary', default='', namespaces=ns) or '').split())
            arxiv_url = entry.findtext('a:id', default='', namespaces=ns) or ''
            paper_id = arxiv_url.rstrip('/').split('/')[-1]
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
            manifest['arxiv'].append({'title': title, 'arxiv_id': paper_id, 'path': str(path).replace('\\', '/'), 'source': arxiv_url, 'pdf': pdf})
            print(f'arxiv ok: {paper_id} {title[:70]}')
    except Exception as exc:
        print(f'arxiv failed: {exc}')


def main():
    WIKI_DIR.mkdir(parents=True, exist_ok=True)
    PAPER_DIR.mkdir(parents=True, exist_ok=True)
    manifest = {'wikipedia': [], 'arxiv': []}
    download_wikipedia(manifest)
    download_arxiv(manifest)
    (ROOT / 'manifest.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding='utf-8')
    (ROOT / 'README.md').write_text(
        '# RAG + Graph Background Corpus\n\n'
        'Mixed corpus for GraphRAG global retrieval experiments.\n\n'
        '- `wikipedia_ai_ir_kg/`: Wikipedia background pages around AI, IR, KG, NLP, graph concepts.\n'
        '- `rag_papers_arxiv/`: ArXiv paper metadata and abstracts for RAG-family methods.\n'
        '- `manifest.json`: source index.\n\n'
        'Raw files only. Run cleaning/chunking pipeline next.\n',
        encoding='utf-8',
    )
    print(json.dumps({'wikipedia_files': len(manifest['wikipedia']), 'arxiv_files': len(manifest['arxiv'])}, indent=2))


if __name__ == '__main__':
    main()
