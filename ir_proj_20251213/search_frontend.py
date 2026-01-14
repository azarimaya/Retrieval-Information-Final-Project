from flask import Flask, request, jsonify
from collections import defaultdict
import re
from operator import itemgetter
import nltk
import pickle
import math
import gzip
import pandas as pd
from inverted_index_gcp import InvertedIndex, _open, get_bucket
from nltk.corpus import stopwords

# Initialize Flask app
class MyFlaskApp(Flask):
    def run(self, host=None, port=None, debug=None, **options):
        super(MyFlaskApp, self).run(host=host, port=port, debug=debug, **options)

app = MyFlaskApp(__name__)
app.config['JSONIFY_PRETTYPRINT_REGULAR'] = False

# =========================================================================
# 1. GLOBAL CONFIGURATION & CONSTANTS
# =========================================================================
BUCKET_NAME = "32223_bucket"
BM25_WEIGHT = 0.8
PAGERANK_WEIGHT = 0.2

# Global variables for data structures
idx_body = None
doc_lengths = None
id2title = None
avgdl = None
pagerank = None

# =========================================================================
# 2. TOKENIZATION (MUST MATCH GCP EXACTLY)
# =========================================================================
nltk.download('stopwords')

english_stopwords = frozenset(stopwords.words('english'))
corpus_stopwords = ["category", "references", "also", "external", "links",
                    "may", "first", "see", "history", "people", "one", "two",
                    "part", "thumb", "including", "second", "following",
                    "many", "however", "would", "became"]

all_stopwords = english_stopwords.union(corpus_stopwords)
RE_WORD = re.compile(r"""[\#\@\w](['\-]?\w){2,24}""", re.UNICODE)

def tokenize(text):
    """
    Tokenizes the text using the exact same logic as the indexer.
    """
    list_of_tokens = [token.group() for token in RE_WORD.finditer(text.lower())]
    return [term for term in list_of_tokens if term not in all_stopwords]


# =========================================================================
# 3. BM25 ALGORITHM
# =========================================================================
class BM25_from_index:
    def __init__(self, index, doc_lengths, avgdl, k1=1.5, b=0.75):
        self.idf = None
        self.index = index
        self.doc_lengths = doc_lengths
        self.avgdl = avgdl
        self.k1 = k1
        self.b = b
        self.N = len(doc_lengths)

    def calc_idf(self, list_of_tokens):
        """
            Calculates IDF for query terms.
        """
        idf = {}
        for term in list_of_tokens:
            if term in self.index.df:
                n_ti = self.index.df[term]
                idf[term] = math.log(1 + (self.N - n_ti + 0.5) / (n_ti + 0.5))
            else:
                pass  # Term not in index
        return idf

    def search(self, query, N=100):
        """
            Performs BM25 search and returns top N results.
        """
        self.idf = self.calc_idf(query)
        candidates = defaultdict(float)

        for term in query:
            # CHECK: Is term in index?
            if term in self.index.df:
                # Read posting list from GCS bucket
                # Use the helper method from inverted_index_gcp.py
                posting_list = self.index.read_a_posting_list('postings_gcp', term, bucket_name=BUCKET_NAME)

                # Iterate strictly over the posting list
                for doc_id, freq in posting_list:
                    # Retrieve Doc Length
                    doc_len = self.doc_lengths.get(doc_id, self.avgdl)

                    # BM25 Formula
                    numerator = self.idf[term] * freq * (self.k1 + 1)
                    denominator = freq + self.k1 * (1 - self.b + self.b * doc_len / self.avgdl)

                    # Accumulate
                    candidates[doc_id] += (numerator / denominator)

        # Sort and return top N
        sorted_candidates = sorted(candidates.items(), key=lambda item: item[1], reverse=True)[:N]
        return sorted_candidates

# =========================================================================
# 4. LOAD DATA (RUNS ON STARTUP)
# =========================================================================

def load_data():
    global idx_body, doc_lengths, id2title, avgdl, pagerank

    bucket = get_bucket(BUCKET_NAME)

    print("Loading global data structures from GCS...")
    # 1. Load Inverted Index (Body)
    idx_body = InvertedIndex.read_index('postings_gcp', 'index', BUCKET_NAME)
    # Connect the file reading helper to the index instance
    idx_body.posting_locs = idx_body.posting_locs
    idx_body.bucket_name = BUCKET_NAME

    print("Loading Auxiliary Files: doc_lengths, avgdl, id2title, pr...")
    with _open('postings_gcp/doc_lengths.pkl', 'rb', bucket=bucket) as f:
        doc_lengths = pickle.load(f)

    with _open('postings_gcp/avgdl.pkl', 'rb', bucket=bucket) as f:
        avgdl = pickle.load(f)

    with _open('postings_gcp/id2title.pkl', 'rb', bucket=bucket) as f:
        id2title = pickle.load(f)

    # Find the actual filename of our pagerank file: pr/part.....
    blobs = list(bucket.list_blobs(prefix='pr/part'))

    if blobs:
        pr_blob = blobs[0]  # Take the first part file found

        # Open and read the compressed CSV
        with pr_blob.open("rb") as f:
            with gzip.open(f, "rt") as gz:
                df = pd.read_csv(gz, names=['id', 'pagerank'])
                pagerank = dict(zip(df['id'], df['pagerank']))
        print(f"Successfully loaded PageRank from {pr_blob.name}")
    else:
        print("Error: No PageRank part file found.")

    print("Data Loaded Successfully!")

# Trigger loading on startup
load_data()

@app.route("/search")
def search():
    ''' Returns up to a 100 of your best search results for the query. This is 
        the place to put forward your best search engine, and you are free to
        implement the retrieval whoever you'd like within the bound of the 
        project requirements (efficiency, quality, etc.). That means it is up to
        you to decide on whether to use stemming, remove stopwords, use 
        PageRank, query expansion, etc.

        To issue a query navigate to a URL like:
         http://YOUR_SERVER_DOMAIN/search?query=hello+world
        where YOUR_SERVER_DOMAIN is something like XXXX-XX-XX-XX-XX.ngrok.io
        if you're using ngrok on Colab or your external IP on GCP.
    Returns:
    --------
        list of up to 100 search results, ordered from best to worst where each 
        element is a tuple (wiki_id, title).
    '''

    #We chose to combine our search logic with BM25(body) + PageRank
    print("Starting to search")
    res = []
    query = request.args.get('query', '')
    if len(query) == 0:
        return jsonify(res)

    query_tokens = tokenize(query)
    bm25 = BM25_from_index(idx_body, doc_lengths, avgdl)
    body_scores = bm25.search(query_tokens, N=100)

    # Combine BM25 scores with PagrRank
    final_scores = []
    for doc_id, bm25_score in body_scores:
        pr_score = pagerank.get(doc_id, 0)
        combined_score = (0.8 * bm25_score) + (0.2 * pr_score)
        final_scores.append((doc_id, combined_score))

    # Sort again and format the output
    final_scores.sort(key=lambda x: x[1], reverse=True)

    # Map IDs to Titles
    for doc_id, score in final_scores:
        title = id2title.get(doc_id, "No Title")
        res.append((str(doc_id), title))

    return jsonify(res)

@app.route("/search_body")
def search_body():
    ''' Returns up to a 100 search results for the query using TFIDF AND COSINE
        SIMILARITY OF THE BODY OF ARTICLES ONLY. DO NOT use stemming. DO USE the 
        staff-provided tokenizer from Assignment 3 (GCP part) to do the 
        tokenization and remove stopwords. 

        To issue a query navigate to a URL like:
         http://YOUR_SERVER_DOMAIN/search_body?query=hello+world
        where YOUR_SERVER_DOMAIN is something like XXXX-XX-XX-XX-XX.ngrok.io
        if you're using ngrok on Colab or your external IP on GCP.
    Returns:
    --------
        list of up to 100 search results, ordered from best to worst where each 
        element is a tuple (wiki_id, title).
    '''
    res = []
    query = request.args.get('query', '')
    if len(query) == 0:
      return jsonify(res)
    # BEGIN SOLUTION

    # END SOLUTION
    return jsonify(res)

@app.route("/search_title")
def search_title():
    ''' Returns ALL (not just top 100) search results that contain A QUERY WORD 
        IN THE TITLE of articles, ordered in descending order of the NUMBER OF 
        DISTINCT QUERY WORDS that appear in the title. DO NOT use stemming. DO 
        USE the staff-provided tokenizer from Assignment 3 (GCP part) to do the 
        tokenization and remove stopwords. For example, a document 
        with a title that matches two distinct query words will be ranked before a 
        document with a title that matches only one distinct query word, 
        regardless of the number of times the term appeared in the title (or 
        query). 

        Test this by navigating to the a URL like:
         http://YOUR_SERVER_DOMAIN/search_title?query=hello+world
        where YOUR_SERVER_DOMAIN is something like XXXX-XX-XX-XX-XX.ngrok.io
        if you're using ngrok on Colab or your external IP on GCP.
    Returns:
    --------
        list of ALL (not just top 100) search results, ordered from best to 
        worst where each element is a tuple (wiki_id, title).
    '''
    res = []
    query = request.args.get('query', '')
    if len(query) == 0:
      return jsonify(res)
    # BEGIN SOLUTION

    # END SOLUTION
    return jsonify(res)

@app.route("/search_anchor")
def search_anchor():
    ''' Returns ALL (not just top 100) search results that contain A QUERY WORD 
        IN THE ANCHOR TEXT of articles, ordered in descending order of the 
        NUMBER OF QUERY WORDS that appear in anchor text linking to the page. 
        DO NOT use stemming. DO USE the staff-provided tokenizer from Assignment 
        3 (GCP part) to do the tokenization and remove stopwords. For example, 
        a document with a anchor text that matches two distinct query words will 
        be ranked before a document with anchor text that matches only one 
        distinct query word, regardless of the number of times the term appeared 
        in the anchor text (or query). 

        Test this by navigating to the a URL like:
         http://YOUR_SERVER_DOMAIN/search_anchor?query=hello+world
        where YOUR_SERVER_DOMAIN is something like XXXX-XX-XX-XX-XX.ngrok.io
        if you're using ngrok on Colab or your external IP on GCP.
    Returns:
    --------
        list of ALL (not just top 100) search results, ordered from best to 
        worst where each element is a tuple (wiki_id, title).
    '''
    res = []
    query = request.args.get('query', '')
    if len(query) == 0:
      return jsonify(res)
    # BEGIN SOLUTION
    
    # END SOLUTION
    return jsonify(res)

@app.route("/get_pagerank", methods=['POST'])
def get_pagerank():
    ''' Returns PageRank values for a list of provided wiki article IDs. 

        Test this by issuing a POST request to a URL like:
          http://YOUR_SERVER_DOMAIN/get_pagerank
        with a json payload of the list of article ids. In python do:
          import requests
          requests.post('http://YOUR_SERVER_DOMAIN/get_pagerank', json=[1,5,8])
        As before YOUR_SERVER_DOMAIN is something like XXXX-XX-XX-XX-XX.ngrok.io
        if you're using ngrok on Colab or your external IP on GCP.
    Returns:
    --------
        list of floats:
          list of PageRank scores that correrspond to the provided article IDs.
    '''
    res = []
    wiki_ids = request.get_json()
    if len(wiki_ids) == 0:
      return jsonify(res)
    # BEGIN SOLUTION

    # END SOLUTION
    return jsonify(res)

@app.route("/get_pageview", methods=['POST'])
def get_pageview():
    ''' Returns the number of page views that each of the provide wiki articles
        had in August 2021.

        Test this by issuing a POST request to a URL like:
          http://YOUR_SERVER_DOMAIN/get_pageview
        with a json payload of the list of article ids. In python do:
          import requests
          requests.post('http://YOUR_SERVER_DOMAIN/get_pageview', json=[1,5,8])
        As before YOUR_SERVER_DOMAIN is something like XXXX-XX-XX-XX-XX.ngrok.io
        if you're using ngrok on Colab or your external IP on GCP.
    Returns:
    --------
        list of ints:
          list of page view numbers from August 2021 that correrspond to the 
          provided list article IDs.
    '''
    res = []
    wiki_ids = request.get_json()
    if len(wiki_ids) == 0:
      return jsonify(res)
    # BEGIN SOLUTION

    # END SOLUTION
    return jsonify(res)

def run(**options):
    app.run(**options)

if __name__ == '__main__':
    # run the Flask RESTful API, make the server publicly available (host='0.0.0.0') on port 8080
    app.run(host='0.0.0.0', port=8080, debug=True)
