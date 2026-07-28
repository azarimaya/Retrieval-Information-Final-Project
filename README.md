# Information Retrieval Engine

An Information Retrieval Engine designed to efficiently index, process, and rank large-scale text document collections of Wikipedia to deliver highly relevant search results in real time.

---

## Overview

Information Retrieval (IR) engines form the backbone of modern search technology. This project implements an end-to-end IR search system capable of processing raw text corpora, constructing optimized inverted indices, and executing fast, relevance-driven search queries.

Built as part of the **Information Retrieval** academic course, the system demonstrates key concepts in text preprocessing, indexing strategies, vector space models, and scoring algorithms.

---

## Key Features & Architecture

* **Text Preprocessing & Tokenization:** Advanced text cleaning, lowercasing, stop-word removal, and stemming/lemmatization.
* **Inverted Index Construction:** Efficient mapping of terms to document IDs and term frequencies (TF) for high-performance query processing.
* **Relevance Ranking & Scoring:** Implementation of classic ranking models (such as TF-IDF, Cosine Similarity, or BM25) to accurately rank query results.
* **Query Processing:** Fast lookups capable of handling multi-word queries and returning top-K relevant documents.

---

## Tech Stack & Libraries

* **Language:** Python
* **Data Processing:** `pandas`, `numpy`
* **Text & NLP:** `nltk` / `spacy` / `re` (Regular Expressions)
* **Version Control:** Git & GitHub

## Team & Credits

This project was collaboratively developed by:
* **Bosmat Gazith**
* **Maya Azari**
