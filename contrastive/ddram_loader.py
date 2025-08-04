import json
import gzip
import numpy as np
import pandas as pd

def load_ddram_from_cx(cx_path, min_conf=0.7):
    print(f"🔍 Loading DDRAM from {cx_path}")

    with open(cx_path, 'rb') as f:
        is_gz = f.read(2) == b'\x1f\x8b'

    open_func = gzip.open if is_gz else open
    with open_func(cx_path, 'rt', encoding='utf-8') as f:
        cx_data = json.load(f)

    nodes, edges, node_attrs, edge_attrs = {}, [], {}, {}
    for aspect in cx_data:
        name = list(aspect.keys())[0]
        content = aspect[name]
        if name == "nodes":
            for n in content:
                nodes[n["@id"]] = n.get("n", n.get("name", str(n["@id"])))
        elif name == "edges":
            edges = content
        elif name == "nodeAttributes":
            for a in content:
                node_attrs.setdefault(a["po"], {})[a["n"]] = a["v"]
        elif name == "edgeAttributes":
            for a in content:
                edge_attrs.setdefault(a["po"], {})[a["n"]] = a["v"]

    for node_id, attrs in node_attrs.items():
        for key in ["gene_symbol", "Gene Symbol", "name", "represents", "shared name"]:
            if key in attrs:
                nodes[node_id] = attrs[key]

    interactions = []
    for e in edges:
        src, tgt, eid = e["s"], e["t"], e["@id"]
        geneA = nodes.get(src, str(src))
        geneB = nodes.get(tgt, str(tgt))
        if geneA == geneB:
            continue
        conf = edge_attrs.get(eid, {}).get("confidence", 1.0)
        try:
            conf = float(conf)
        except:
            conf = 1.0
        if conf >= min_conf:
            interactions.append((geneA, geneB, conf))

    print(f"✅ Extracted {len(interactions)} high-confidence DDRAM interactions")
    return interactions

def load_spidr_edges_tsv(spidr_file, min_conf=0.7, weight_scale=1e-3):
    try:
        df = pd.read_csv(spidr_file, sep=None, engine="python")
    except Exception as e:
        print(f"Error loading SPIDR: {e}")
        return []
    geneA_col = next((c for c in df.columns if 'gene1' in c.lower() or 'source' in c.lower()), df.columns[0])
    geneB_col = next((c for c in df.columns if 'gene2' in c.lower() or 'target' in c.lower()), df.columns[1])
    score_col = next((c for c in df.columns if 'score' in c.lower() or 'confidence' in c.lower()), None)

    edges = []
    for _, row in df.iterrows():
        a = str(row.get(geneA_col, '')).strip()
        b = str(row.get(geneB_col, '')).strip()
        if not a or not b or a == b:
            continue
        w = float(row.get(score_col, 1.0)) if score_col else 1.0
        if w >= min_conf:
            edges.append((a, b, w * weight_scale))
    print(f"✅ Loaded {len(edges)} SPIDR/STRING edges (min_conf={min_conf})")
    return edges

def filter_interactions_by_genes(interactions, valid_genes):
    filtered = [(a, b) for a, b, _ in interactions if a in valid_genes and b in valid_genes]
    print(f"✅ Filtered to {len(filtered)} interactions with valid CRISPR genes")
    return filtered
