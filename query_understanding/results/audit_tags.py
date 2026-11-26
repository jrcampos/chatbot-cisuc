"""Metadata (tag) audit of a Chroma chunk dump: coverage, values, structure signals."""
import json, sys, collections, re
def audit(path):
    ch = json.load(open(path)); R = {}
    R["n_chunks"] = len(ch)
    bytype = collections.defaultdict(list)
    for c in ch: bytype[c["metadata"].get("type")].append(c)
    R["per_type"] = {t: len(v) for t, v in sorted(bytype.items())}
    keys = collections.Counter(k for c in ch for k in c["metadata"])
    R["meta_keys"] = dict(keys)
    cov = {}
    for t, v in bytype.items():
        cov[t] = {k: round(sum(k in c["metadata"] for c in v)/len(v), 3) for k in ("Document_Title","Entity_Name","Section","Item_Name","source_file")}
        cov[t]["distinct_Entity_Name"] = len({c["metadata"].get("Entity_Name") for c in v if c["metadata"].get("Entity_Name")})
        cov[t]["Section_values"] = dict(collections.Counter(c["metadata"].get("Section") for c in v).most_common(8))
        cov[t]["source_files"] = len({c["metadata"].get("source_file") for c in v})
    R["coverage"] = cov
    txt = lambda c: c["text"]
    R["group_project_sections"] = {
        "chunks_with_'Associated Projects'": sum("Associated Projects" in txt(c) for c in ch),
        "chunks_with_'Research Groups Involved'": sum("Research Groups Involved" in txt(c) for c in ch),
        "Section=Associated Projects": sum(c["metadata"].get("Entity_Name")=="Associated Projects" or c["metadata"].get("Section")=="Research Groups Involved" for c in ch)}
    R["spa_template_chunks"] = sum(("{{" in txt(c) and "}}" in txt(c)) or "There are no results for the desired criteria" in txt(c) for c in ch)
    R["chunks_with_year_metadata"] = sum(any(k.lower() in ("year","date","start_date") for k in c["metadata"]) for c in ch)
    pubs = [c for c in bytype.get("researcher_profile", []) if c["metadata"].get("Section")=="Publications"]
    R["publication_chunks"] = len(pubs)
    R["pub_chunks_spanning_years"] = sum(len(set(re.findall(r"\*\*\[(\d{4})\]\*\*", txt(c))))>1 for c in pubs)
    R["duplicate_texts"] = len(ch) - len({txt(c) for c in ch})
    R["prefix_present"] = round(sum(txt(c).startswith("[Context:") for c in ch)/len(ch), 3)
    news = bytype.get("news_article", [])
    R["news_chunks_with_multiple_frontmatter_titles"] = sum(txt(c).count("title:")>1 for c in news)
    R["entity_name_examples_project"] = sorted({c["metadata"].get("Entity_Name") for c in bytype.get("research_project",[])})[:3]
    R["chunk_len_chars_p50_p95"] = sorted(len(txt(c)) for c in ch)[len(ch)//2], sorted(len(txt(c)) for c in ch)[int(len(ch)*.95)]
    return R
out = {name: audit(p) for name, p in zip(sys.argv[1::2], sys.argv[2::2])}
print(json.dumps(out, indent=1, ensure_ascii=False))
