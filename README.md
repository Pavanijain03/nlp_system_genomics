# Genomic Text Curation & Topic Grouping

NLP pipeline for extracting structured information from genetics texts and grouping them into topics.

---

## Setup & Installation

### Requirements
- Python 3.8+

### Installation
```bash
pip install -r requirements.txt
```

### Run
```bash
python main.py
```

Results saved to `results/` directory.

**Optional arguments:**
```bash
python main.py --input texts.csv --topics 5 --output results
```

---

## Methodology

### Entity & Relation Extraction

**Implementation:** `nlp_pipeline.py`

#### Entity Types

1. **Variants**
   - Pattern: `rs\d+` regex for rs-numbers
   - Pattern: `cg\d+` for CpG methylation sites
   - Example: rs429358

2. **Genes**
   - Pattern: Uppercase alphanumeric tokens (2-10 chars)
   - Validation: Cross-reference with curated gene list (APOE, BDNF, TREM2, etc.)
   - Context filtering: Requires genetic keywords nearby
   - Example: APOE, PSEN1

3. **Diseases/Phenotypes**
   - Pattern: Capitalized phrases near disease indicators
   - Dictionary: 13 disease keywords (disease, disorder, dementia, etc.)
   - Curated list of common diseases
   - Example: Alzheimer's disease, schizophrenia

#### Relation Extraction

Pattern-based detection using 6 relation types:
- **Association**: "associated with", "linked to", "correlated with"
- **Causation**: "causes", "leads to", "results in"
- **Risk**: "increases risk", "susceptibility"
- **Regulation**: "regulates", "modulates", "affects"
- **Expression**: "affects expression", "regulates expression"
- **Function**: "impairs function", "enhances function"

Captures full sentence as evidence span for validation.

#### Triple Generation

Combines entities within relation contexts to create structured triples:
```
(subject, relation, object, evidence_span)
```

Example: `(rs429358, "associated with", APOE, "The rs429358 variant in APOE...")`

### Topic Modeling

**Implementation:** `topic_modeling.py`

Three complementary methods for robustness:

#### 1. TF-IDF + K-means
- Vectorization: TF-IDF with 500 max features, 1-2 grams
- Clustering: K-means with silhouette score evaluation
- Keywords: Summed TF-IDF scores per cluster
- Use case: Hard assignments, interpretable keywords

#### 2. NMF (Non-negative Matrix Factorization)
- Matrix decomposition on TF-IDF features
- Topic-word and document-topic matrices
- Use case: Part-based representations, soft assignments

#### 3. LDA (Latent Dirichlet Allocation)
- Probabilistic generative model
- Count-based features (CountVectorizer)
- Use case: Traditional topic modeling, probabilistic interpretation

#### Topic Naming
Heuristic-based automatic naming:
- GWAS keywords → "GWAS & Association Studies"
- Expression keywords → "Gene Expression & Regulation"
- Disease/risk keywords → "Disease Risk & Pathology"
- Function keywords → "Functional Studies"
- Analysis keywords → "Analytical Methods"

---

## Curation Schema

### Output Files

#### 1. `curated_results.json`
Complete entity extraction results:
```json
{
  "text_id": "T001",
  "text": "The rs429358 variant in the APOE gene...",
  "entities": {
    "variants": ["rs429358"],
    "genes": ["APOE"],
    "diseases": ["Alzheimer's disease"]
  },
  "relations": [{
    "type": "association",
    "pattern": "associated with",
    "evidence_span": "The rs429358 variant in the APOE gene is strongly associated..."
  }],
  "n_variants": 1,
  "n_genes": 1,
  "n_diseases": 1,
  "n_relations": 1
}
```

**Why these fields:**
- `entities`: Structured data for database population
- `relations`: Semantic relationships for reasoning
- `evidence_span`: Critical for curator validation
- Counts: Quick filtering and prioritization

#### 2. `extracted_triples.csv`
Knowledge graph format:

| text_id | subject | subject_type | relation | object | object_type | evidence_span |
|---------|---------|--------------|----------|--------|-------------|---------------|
| T001 | rs429358 | variant | associated with | APOE | gene | The rs429358... |

**Why triples:**
- Standard format for knowledge graphs
- Enables graph queries and network analysis
- Supports relationship-based search

#### 3. `topic_assignments.csv`
Topic labels per text with 3 methods:

| text_id | text | kmeans_topic_name | nmf_topic_name | lda_topic_name |
|---------|------|-------------------|----------------|----------------|
| T001 | The rs429358... | GWAS & Association Studies | Disease Risk | GWAS Studies |

**Why multiple methods:**
- Consensus = high confidence
- Disagreement = needs manual review

#### 4. `topic_info.json`
Keywords and details per topic:
```json
{
  "kmeans_clusters": [{
    "cluster_id": 0,
    "topic_name": "GWAS & Association Studies",
    "keywords": ["analysis", "polymorphism", "alzheimer"],
    "size": 15
  }]
}
```

#### 5. Visualizations
- `topic_analysis.png`: 4-panel distribution across methods
- `topic_keywords.png`: Top keywords per topic

---

## Results

### Dataset
- **50 texts** from Alzheimer's disease genomics literature
- Average length: ~150 words
- Focus: Genetic variants, associations, functional studies

### Extraction Performance
- Processing time: ~5 seconds
- 40 unique variants extracted
- 37 unique genes extracted
- 19 unique diseases extracted
- 76 entity triples generated
- Coverage: 84% texts with variants, 78% with genes

### Topic Distribution (K-means, k=5)
1. GWAS & Association Studies (54%, 27 texts)
2. Disease Risk & Pathology (20%, 10 texts)
3. Analytical Methods (18%, 9 texts)
4. Functional Studies (8%, 4 texts)

Silhouette score: 0.027 (indicates overlapping topics)

### Sample Output

**Extracted Triples:**
```
rs429358 → [associated with] → APOE
APOE → [associated with] → Alzheimer's disease
rs1801133 → [affects] → MTHFR
```

### Visualizations

![Topic Analysis](results/topic_analysis.png)
*Figure 1: Topic distributions across three methods (K-means, NMF, LDA) and keyword frequencies*

![Topic Keywords](results/topic_keywords.png)
*Figure 2: Top keywords per topic cluster with document counts*

---

## Limitations & Error Analysis

### 1. Gene Symbol Ambiguity
**Problem:** Short uppercase tokens are ambiguous
- "MS" could be Multiple Sclerosis or MS4A6A gene
- "AD" detected as gene in some contexts
- Estimated precision: 60-70%

**False Positives:**
- "GWAS" detected as gene (actually abbreviation)
- "LDA" detected as gene (method name)

**Solution:** Use biomedical NER (scispaCy), comprehensive gene databases

### 2. Disease Name Variations
**Problem:** Same disease, multiple names
- "AD", "Alzheimer's", "Alzheimer disease", "Alzheimer's disease"
- Undercounts unique diseases

**False Negatives:**
- "early-onset Alzheimer's" not captured as variant
- "AD" missed when abbreviated

**Solution:** Entity normalization to ontologies (UMLS, Disease Ontology), abbreviation expansion

### 3. Relation Extraction Limitations
**Problem:** Keyword matching misses context
- Negations: "not associated with" treated as positive
- Conditionals: "may increase risk" lacks uncertainty marking
- Estimated false positive rate: 20-30%

**False Positives:**
- Co-occurrence assumed as relationship
- Entities from different clauses linked incorrectly

**Solution:** Dependency parsing, transformer models (BioBERT), negation detection

### 4. Triple Generation Issues
**Problem:** Co-occurrence ≠ relationship
- All entities in same sentence become triples
- Example: "We studied rs123 in APOE and also BDNF in depression"
  - Creates spurious rs123-BDNF triple

**Solution:** Syntactic distance constraints, dependency path patterns

### 5. Low Topic Coherence
**Problem:** Silhouette score 0.027 suggests overlapping topics
- Many texts span multiple topics (GWAS + functional studies)
- Ambiguous boundaries

**Solution:** Hierarchical clustering, more granular topics (k=7-10), soft clustering

---

## Next Steps

### Immediate Improvements
1. **Integrate scispaCy** for biomedical NER
2. **Entity linking** to standard databases (dbSNP, HGNC, Disease Ontology)
3. **Dependency parsing** for relation extraction
4. **Negation detection** to reduce false positives
5. **Confidence scoring** for extractions

### Advanced Features
1. **Transformer models** (BERT/BioBERT) for entity and relation extraction
2. **Cross-document synthesis** to aggregate evidence
3. **Active learning interface** for curator feedback
4. **Knowledge graph database** (Neo4j) for queries and reasoning
5. **Temporal analysis** to track evolving relationships

---

## Project Structure

```
nlp_system_genomics/
├── main.py                      # Main pipeline
├── nlp_pipeline.py              # Entity & relation extraction
├── topic_modeling.py            # Topic modeling & clustering
├── texts.csv                    # Input dataset (50 texts)
├── requirements.txt             # Dependencies
├── README.md                    # This file
└── results/
    ├── curated_results.json     # Full extraction results
    ├── extracted_triples.csv    # Entity triples
    ├── extraction_stats.json    # Summary statistics
    ├── topic_assignments.csv    # Topic labels per text
    ├── topic_info.json          # Topic details & keywords
    ├── topic_analysis.png       # Visualization 1
    └── topic_keywords.png       # Visualization 2
```

---

## Dependencies

- pandas: Data manipulation
- numpy: Numerical operations
- scikit-learn: TF-IDF, clustering (K-means, NMF, LDA)
- matplotlib: Visualization
- seaborn: Enhanced plots
