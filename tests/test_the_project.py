import requests
import time
import json
import os

# Configuration
BASE_URL = "http://34.61.36.94:8080/search"
QUERIES_FILE = "tests/queries_train.json"
REPORT_FILE = "final.txt"


def precision_at_k(true_list, predicted_list, k):
    """Calculates Precision at rank K."""
    predicted_k = predicted_list[:k]
    relevant_in_k = [doc_id for doc_id in predicted_k if str(doc_id) in true_list]
    return len(relevant_in_k) / k


def f1_at_k(true_list, predicted_list, k):
    """Calculates F1-Score at rank K (using Precision and Recall)."""
    predicted_k = predicted_list[:k]
    relevant_count = len([doc_id for doc_id in predicted_k if str(doc_id) in true_list])
    if len(true_list) == 0 or relevant_count == 0:
        return 0
    precision = relevant_count / k
    recall = relevant_count / len(true_list)
    return 2 * (precision * recall) / (precision + recall)


def run_evaluation():
    # Load the benchmark queries
    with open(QUERIES_FILE, 'r') as f:
        queries_data = json.load(f)

    all_results = []

    with open(REPORT_FILE, 'w', encoding='utf-8') as f_out:
        # Header for the table
        header = f"{'Query':<40} | {'Time':<7} | {'P@5':<5} | {'P@10':<5} | {'F1@30':<6} | {'Harmonic'}"
        print(header)
        f_out.write(header + "\n" + "-" * 95 + "\n")
        print("-" * 95)

        for query, true_ids in queries_data.items():
            try:
                start_time = time.time()
                response = requests.get(f"{BASE_URL}?query={query}", timeout=45)
                duration = time.time() - start_time

                # Assume response is a list of lists [[doc_id, score], ...]
                raw_results = response.json()
                predicted_ids = [str(res[0]) for res in raw_results]

                # Metric calculations
                p5 = precision_at_k(true_ids, predicted_ids, 5)
                p10 = precision_at_k(true_ids, predicted_ids, 10)
                f1_30 = f1_at_k(true_ids, predicted_ids, 30)

                # Harmonic mean of P@5 and F1@30 for the Quality Score
                harmonic = 2 * (p5 * f1_30) / (p5 + f1_30) if (p5 + f1_30) > 0 else 0

                res_entry = {
                    'query': query, 'time': duration, 'p5': p5,
                    'p10': p10, 'f1_30': f1_30, 'harmonic': harmonic
                }
                all_results.append(res_entry)

                log_line = f"{query[:40]:<40} | {duration:>5.2f}s | {p5:>5.2f} | {p10:>5.2f} | {f1_30:>6.2f} | {harmonic:>7.3f}"
                print(log_line)
                f_out.write(log_line + "\n")

            except Exception as e:
                error_log = f"Error in query '{query}': {e}"
                print(error_log)
                f_out.write(error_log + "\n")

        # Final Averages
        if all_results:
            avg_time = sum(m['time'] for m in all_results) / len(all_results)
            avg_p5 = sum(m['p5'] for m in all_results) / len(all_results)
            avg_p10 = sum(m['p10'] for m in all_results) / len(all_results)
            avg_f1 = sum(m['f1_30'] for m in all_results) / len(all_results)
            avg_quality = sum(m['harmonic'] for m in all_results) / len(all_results)

            summary = (
                    f"\n" + "=" * 40 + "\n"
                                       f"FINAL AVERAGES FOR REPORT:\n"
                                       f"Avg Retrieval Time (g): {avg_time:.3f} seconds\n"
                                       f"Avg Precision@5: {avg_p5:.4f}\n"
                                       f"Avg Precision@10: {avg_p10:.4f}\n"
                                       f"Avg F1@30: {avg_f1:.4f}\n"
                                       f"Avg Quality Score (f): {avg_quality:.4f}\n"
                                       f"=" * 40 + "\n"
            )
            print(summary)
            f_out.write(summary)


def run_caching_test():
    """Checks for prohibited dynamic caching during query time."""
    test_query = "Shakespeare plays Elizabethan theatre"
    url = f"{BASE_URL}?query={test_query.replace(' ', '+')}"

    print("\n--- Running Caching Test ---")
    with open(REPORT_FILE, 'a', encoding='utf-8') as f_out:
        f_out.write("\n--- Caching Test ---\n")

        # First execution
        t1_start = time.time()
        requests.get(url)
        t1_end = time.time() - t1_start

        # Second execution (Immediate)
        t2_start = time.time()
        requests.get(url)
        t2_end = time.time() - t2_start

        log = f"Run 1: {t1_end:.4f}s | Run 2: {t2_end:.4f}s"
        print(log)
        f_out.write(log + "\n")

        # Warning if second run is significantly faster
        if t2_end < t1_end * 0.1:
            msg = "ALERT: Caching detected (Run 2 was >10x faster)!"
            print(msg)
            f_out.write(msg + "\n")
        else:
            msg = "No caching detected. System compliant."
            print(msg)
            f_out.write(msg + "\n")


if __name__ == "__main__":
    run_evaluation()
    run_caching_test()
    print(f"\nReport generated successfully: {REPORT_FILE}")