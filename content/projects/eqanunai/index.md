---
title: "e-qanun.ai - AI-Powered Legal Search for Azerbaijani Law"
date: 2025-09-25
aliases: ["/projects/eqanun/"]
description: "State-commissioned legal search engine serving 25k users. Multi-stage retrieval pipeline combining BM25, dense vectors, and cross-encoder re-ranking — all under 200ms."
extra:
  local_image: "projects/eqanunai/feature.png"
  toc: true
  katex: true
  stylesheets: ["projects/eqanunai/eqanun.css"]
  pinned: true
  short_title: "e-qanun.ai"
  summary: "Azerbaijan's national legal search engine: hybrid retrieval, re-ranking and RAG."
---

[e-qanun.ai](https://www.e-qanun.ai/) was developed by our team: [Ali Khalilli](https://www.linkedin.com/in/alikhalilli/) (lead), [Yusif Askari](https://www.linkedin.com/in/yusif-askari/), [Anar Dashdamirli](https://www.linkedin.com/in/anardashdamir/), [Rauf Ibishov](https://www.linkedin.com/in/rauf-ibishov/), [Polad Ibrahimov](https://www.linkedin.com/in/poladibrahim/), [Nurlan Malikov](https://www.linkedin.com/in/nurlan-melikov-96885033b/) and me.

## TL;DR

[e-qanun.ai](https://www.e-qanun.ai/) is Azerbaijan's national legal search engine. When a user asks a question, it streams an answer written only from the text of the laws, with a clickable citation after every claim. This page covers how that answer is produced:

- **Retrieval.** The question is restated in legal terminology, then up to eight searches run in parallel: semantic and hybrid searches in Vespa over one embedding per sentence, and keyword searches in Elasticsearch.
- **Generation.** The retrieved passages go to an LLM that may answer only from them. Its citation markers are turned into links to the cited passages while the answer streams.

The page does not cover the search results, the list of document chunks shown below the AI answer (the *Süni intellekt əsaslı təhlil* panel). They come from a separate search over the same Vespa and Elasticsearch indexes, with an additional reranking step. It also leaves out other important parts of the system, such as how laws are cut into chunks and model training.

<img src="chat-pipeline.svg" class="light-img" alt="Legal chat pipeline. The question is cleaned up, then an LLM checks that it is a legal question and writes it two ways: the query, the question as asked with its spelling fixed (taksi yerinde saxladim becomes taksi yerində saxladım), and the legal_query, the question in statute terms, for example taksi yerinde saxladim (I parked in a taxi spot) becomes taksi duracağında dayanma və durma qaydalarının pozulması (breaking parking rules at a taxi stand). Each version goes to Elasticsearch as words and is embedded for Vespa, giving up to 8 searches at the same time. The results are merged, an LLM writes the answer from them, and its citations become links." />
<img src="chat-pipeline-dark.svg" class="dark-img" alt="Legal chat pipeline. The question is cleaned up, then an LLM checks that it is a legal question and writes it two ways: the query, the question as asked with its spelling fixed (taksi yerinde saxladim becomes taksi yerində saxladım), and the legal_query, the question in statute terms, for example taksi yerinde saxladim (I parked in a taxi spot) becomes taksi duracağında dayanma və durma qaydalarının pozulması (breaking parking rules at a taxi stand). Each version goes to Elasticsearch as words and is embedded for Vespa, giving up to 8 searches at the same time. The results are merged, an LLM writes the answer from them, and its citations become links." />

The backend is one async FastAPI service that streams over server-sent events. Behind it are Vespa, Elasticsearch and an embedding server (Text Embeddings Inference).

## Understanding the question

### Cleanup

Every question goes through the same cleanup first: Unicode NFKC normalization, collapsing whitespace and repeated punctuation, removing characters outside ASCII and the Azerbaijani alphabet, and capping the length.

### Validation and rewriting

One LLM call does three jobs:

1. **Validate.** Is this a legal question in Azerbaijani? Other languages, harmful requests, questions about the system itself and non-legal tasks (translation, math, trivia) are rejected. A rejected question gets a fixed reply and runs no search.
2. **Clean.** Greetings, filler, roleplay and demands about the format or language of the answer are removed.
3. **Restate.** The question is written a second time in the vocabulary of the statutes, as up to three legal concepts. We call this the `legal_query`.

The third job exists because people describe situations, while laws use their own terms. Someone types *taksi yerinde saxladim* (I parked in a taxi spot). The query becomes *taksi yerində saxladım*, with the spelling fixed, and the `legal_query` becomes *taksi duracağında dayanma və durma qaydalarının pozulması* (breaking the stopping and parking rules at a taxi stand), which is how the law phrases it. A statute rarely uses the user's own words, so the keyword searches have little to hold on to until the question is restated.

A small fuzzy matcher also checks whether the question names a specific code ("Labor Code", "Criminal Code", the Constitution). If it does, one extra search targets that law.

## Retrieval

### Up to eight searches in parallel

The query and the `legal_query` are embedded in parallel, then all searches run concurrently:

| Search | Runs on | Engine | Hits | Scope |
|---|---|---|---|---|
| Keyword | query | Elasticsearch | 10 | codes only |
| Keyword, named law | query without the law name | Elasticsearch | 7 | the named code |
| Semantic | query | Vespa `semantic` | 30 | all laws |
| Hybrid 0.5 | query | Vespa `hybrid` | 10 | all laws |
| Hybrid 0.5 | query | Vespa `hybrid` | 10 | codes only |
| Keyword | legal_query | Elasticsearch | 10 | all laws |
| Keyword | legal_query | Elasticsearch | 15 | codes only |
| Semantic | legal_query | Vespa `semantic` | 10 | all laws |

The three `legal_query` searches run only when the restated question differs from the original. Several searches are restricted to the codes (Civil, Criminal, Labor and so on), where most everyday legal questions are answered. The two Vespa rank profiles and the keyword query are described below.

### The Vespa index

Every law is cut into chunks, passages that keep their place in the law's hierarchy of sections, chapters and articles. Every chunk is indexed twice: in **Elasticsearch** for exact keyword search, and in **Vespa** for vector and BM25 search.

In Vespa the data is a parent and child pair of schemas:

- **`docs`**, one per law: the act type, the adoption and last-change dates, whether the law is in force, and two embeddings (one of the title, one of the act type).
- **`chunks`**, the unit that is searched: the chunk text, its heading path, one embedding per heading, and **one embedding per sentence**.

<img src="vector-search.svg" class="light-img" alt="How a Vespa search works. 1: a chunk in the index has one vector per sentence and one for its heading, plus the law title and act type vectors shared by every chunk of that law. 2: the query vector runs four nearest-neighbor searches, over law titles, act types, headings and sentences, plus BM25 in hybrid searches. A chunk becomes a candidate if any one of its vectors is close. 3: the first phase scores every candidate from its best sentence, heading, law title, act type and freshness, and laws not in force score 0. 4: the second phase rescores the top 100 with a bonus when several sentences match above 0.75." />
<img src="vector-search-dark.svg" class="dark-img" alt="How a Vespa search works. 1: a chunk in the index has one vector per sentence and one for its heading, plus the law title and act type vectors shared by every chunk of that law. 2: the query vector runs four nearest-neighbor searches, over law titles, act types, headings and sentences, plus BM25 in hybrid searches. A chunk becomes a candidate if any one of its vectors is close. 3: the first phase scores every candidate from its best sentence, heading, law title, act type and freshness, and laws not in force score 0. 4: the second phase rescores the top 100 with a bonus when several sentences match above 0.75." />

The sentence vectors are the core of the design. A chunk is retrieved when any one of its sentences is close to the query. Compared with one vector per chunk, this has two advantages. A long article that covers several topics is not averaged into one blurry vector. And the score of every sentence is available to the ranking, which can then prefer a chunk where several sentences match over a chunk with one.

All embeddings are computed outside Vespa at indexing time, by the same model that embeds the queries. Cutting legal text into sentences is a problem of its own, see [Legal Sentence Boundary Detection](@/projects/sentence-boundary-detection/index.md).

The text fields (chunk text, heading path, law title) are indexed for BM25 with 5-character n-grams instead of stemming. Azerbaijani is agglutinative, so `məhkəmə` (court) and `məhkəmələrdə` (in the courts) share their n-grams and match without a stemmer.

### Vespa candidates

Each Vespa search does retrieval and two ranking phases in a single request. The candidates come from four nearest-neighbor searches, over law titles, act types, headings and sentences, with 75 target hits each. Vespa uses an HNSW index for these vector searches, which makes them much faster than comparing the query with every vector. A chunk becomes a candidate if the query is close to any one of them. The hybrid searches add a fifth source, chunks that match the query words through BM25.

### Vespa ranking

**First phase.** Every candidate gets a weighted sum of four similarities, plus freshness:

<div class="eq-math">$$
\begin{aligned}
S &= 0.10\,t + 0.05\,a + 0.20\,h + 0.75\,m \\[4pt]
s_1 &= S + 0.2\,f
\end{aligned}
$$</div>

- $t$, $a$ and $h$ are the closeness of the query to the law title, to the act type and to the best heading of the chunk.
- $m$ is the best sentence: the highest dot product between the query and any sentence vector of the chunk.
- $f = e^{-\text{age}}$ is freshness, with age in years since the law's latest version or change.

With the in-force filter on, a law that is no longer in force scores zero, and sentences that are no longer in force inside an active law are masked out before the maximum is taken.

**Hybrid.** The similarity part $S$ is mixed with a text score $B$, with a semantic weight $\lambda$:

<div class="eq-math">$$
\begin{aligned}
s_1 &= \lambda\,S + (1-\lambda)\,\tanh(0.01\,B) + 0.2\,f \\[4pt]
B &= \text{BM25}_{\text{text}} + 0.8\,\text{BM25}_{\text{headings}} + 0.6\,\text{BM25}_{\text{title}}
\end{aligned}
$$</div>

BM25 has no upper bound, so $\tanh$ squashes it into the same 0 to 1 range as the similarities. Both hybrid searches use $\lambda = 0.5$, so the score is half semantic and half text.

**Second phase.** The top 100 chunks are scored again:

<div class="eq-math">$$
\begin{aligned}
s_2 &= 0.45\,s_1 + 0.45\,\sigma(T) + 0.10\,m \\[4pt]
T &= \sum_{i\,:\,\text{sim}_i > 0.75} \text{sim}_i
\end{aligned}
$$</div>

$T$ adds up the similarities of all sentences above 0.75, so a chunk where several sentences match strongly beats a chunk with one lucky sentence.

### Keyword search in Elasticsearch

Every keyword search is one bool query with six groups of clauses over four fields: the act type, the law title, the heading path and the chunk text. A chunk has to match at least one group, and its score is the sum of the groups it matches.

| Group | What it matches | Boost |
|---|---|---|
| 1 | The exact phrase | about 200,000 |
| 2 | The phrase, with prefix matching | about 3,400 |
| 3 | The phrase with up to 2 words in between (slop 2) | about 850 |
| 4 | Fuzzy match that keeps the first 2 characters fixed | about 210 |
| 5 | All query words, anywhere across the four fields | about 50 |
| 6 | Fuzzy match on any word | about 10 |

The boosts are far apart on purpose: a chunk that contains the exact phrase outranks any number of loose matches, and the fuzzy groups only decide the order when nothing better exists.

### Merging the results

The results are merged in a fixed order and deduplicated by law and chunk, with the `legal_query` results last. There is no reranking step. The whole merged list goes to the model.

## Generation

### Building the context

Each chunk enters the prompt with its law title, act type, freshness date and ids. Law texts can contain struck-through wording. Everything inside strikethrough tags is removed first, so the model never quotes text that has been crossed out.

### Answer and citations

The answer comes from an LLM and is streamed as it is written. The system prompt sets four rules: answer only from the provided passages, put a citation after every claim, prefer the newest version when two passages overlap, and keep the tone of a formal legal reference. There are two templates, a short one (the question restated, then a conclusion of 2 to 4 sentences) and a detailed one with a summary, an analysis and the limits of the answer.

The model cites by writing a marker with the ids it was given, in the form `||document_id:chunk_id||`. A post-processor rewrites the stream as it passes through. Each complete marker becomes a link labeled with the law's title, and a marker that is cut in half between two streamed pieces is held back until its closing `||` arrives. The link opens the law at the cited chunk, so the reader can check every claim against the source.
