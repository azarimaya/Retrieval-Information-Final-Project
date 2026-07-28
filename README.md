# Wikipedia Information Retrieval Engine

An end-to-end Search & Information Retrieval Engine built in Python and GCP to index, process, and rank the entire English Wikipedia dump. 

The engine combines textual relevance algorithms (**BM25**) with link-graph analysis (**PageRank**) to deliver highly accurate search results in real time under strict latency constraints.
---

## Overview

Information Retrieval (IR) engines form the backbone of modern search technology. This project implements an end-to-end IR search system capable of processing raw text corpora, constructing optimized inverted indices, and executing fast, relevance-driven search queries.

* **Scale:** Ingested and preprocessed **20+ GB** of Wikipedia text dumps stored in **Google Cloud Storage (GCP)**.
* **Distributed Processing:** Leveraged **PySpark** and **GraphFrames** to compute PageRank scores across the full Wikipedia link graph.
* **Posting Files Optimization:** Efficiently partitioned and stored binary posting files (`.bin` & `.pickle`) for fast term lookups and minimal I/O overhead.

Built as part of the **Information Retrieval** academic course, the system demonstrates key concepts in text preprocessing, indexing strategies, vector space models, and scoring algorithms.

---

## Key Features & Architecture

* **Text Preprocessing & Tokenization:** Cleaned raw Wikipedia markup, executed lowercasing, stop-word removal, and regex-based tokenization.
* **Inverted Index Construction:** Partitioned inverted indices over body text, titles, and anchor text.
* **Hybrid Ranking Model:** Linear combination of lexical similarity (**BM25**) and graph-based authority (**PageRank**).
* **Real-Time Retrieval:** Optimized query execution engine returning top-K results in ~2.4 seconds.
---

## Experiments & Evaluation Results

We evaluated multiple engine configurations across 30 test queries using **Precision@5**, **Precision@10**, and **Retrieval Time (Latency)**:

| Metric / Version | Exp 1: Baseline (BM25 Only) | Exp 2: Selected Model (0.8 BM25 / 0.2 PR) | Exp 3: PR Heavy (0.65 BM25 / 0.35 PR) |
| :--- | :---: | :---: | :---: |
| **Average Precision@10** | 0.430 | **0.533 (+24%)** | 0.660 |
| **Average Precision@5** | 0.500 | **0.627 (+25%)** | 0.543 |
| **Avg. Retrieval Time** | **2.366s** | **2.409s (+43ms penalty)** | 2.664s |

### Key Takeaways:
1. **PageRank as a Tiebreaker:** Integrating PageRank significantly reduced noise and elevated authoritative Wikipedia pages.
2. **Quality vs. Latency Optimization:** While a heavier PageRank weight (0.35) increased P@10, it incurred a steep latency penalty (~300ms). The **0.8 / 0.2 combination** provided the optimal trade-off between retrieval quality (+24% improvement) and sub-2.5s responsiveness.

---
## Tech Stack & Libraries

* **Cloud & Infrastructure:** Google Cloud Platform (GCP Cloud Storage, Dataproc)
* **Big Data & Analytics:** PySpark, Apache Spark, GraphFrames (PageRank computation)
* **Language & Libraries:** Python, `pandas`, `numpy`, `pickle`
* **Data Formats:** Parquet, Binary Posting Files (`.bin`)

## Team & Credits

This project was collaboratively developed by:
* **Bosmat Gazith**
* **Maya Azari**
