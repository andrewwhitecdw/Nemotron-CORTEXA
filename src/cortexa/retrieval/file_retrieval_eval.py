# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import argparse
import pickle
import os          
import numpy as np
from typing import List, Dict, Tuple
from pprint import pprint
import logging
logging.basicConfig(level=logging.INFO)


def precision_at_k(relevant: List[str], retrieved: List[str], k: int) -> float:
    '''
        looking at the top-k retrieved documents and see if they are relevant or not
        “Of the top k documents retrieved, how many are relevant?”
    '''
    retrieved_k = retrieved[:k]
    relevant_at_k = [1 if doc in relevant else 0 for doc in retrieved_k]
    return sum(relevant_at_k) / k

def recall_at_k(relevant: List[str], retrieved: List[str], k: int) -> float:
    '''
        “Of all the relevant documents that exist, how many did we find in the top k results?”
    '''
    retrieved_k = retrieved[:k]
    relevant_at_k = [1 if doc in relevant else 0 for doc in retrieved_k]
    return sum(relevant_at_k) / len(relevant) if len(relevant) > 0 else 0

def average_precision(relevant: List[str], retrieved: List[str]) -> float:
    precisions = []
    for i, doc in enumerate(retrieved, start=1):
        if doc in relevant:
            precisions.append(precision_at_k(relevant, retrieved, i))
    return np.mean(precisions) if precisions else 0

def mean_average_precision(queries_relevant_retrieved: Dict[str, Tuple[List[str], List[str]]]) -> float:
    ap_scores = []
    for query, (relevant, retrieved) in queries_relevant_retrieved.items():
        ap = average_precision(relevant, retrieved)
        ap_scores.append(ap)
    return np.mean(ap_scores) if ap_scores else 0

def reciprocal_rank(relevant: List[str], retrieved: List[str]) -> float:
    '''
        returns rank of the first relevent number
        If you're searching for an answer, RR tells you how far down you typically have to look to find the first relevant document. The closer to the top, the higher the RR score.
    '''
    for i, doc in enumerate(retrieved, start=1):
        if doc in relevant:
            return 1 / i
    return 0

def mean_reciprocal_rank(queries_relevant_retrieved: Dict[str, Tuple[List[str], List[str]]]) -> float:
    rr_scores = []
    for query, (relevant, retrieved) in queries_relevant_retrieved.items():
        rr = reciprocal_rank(relevant, retrieved)
        rr_scores.append(rr)
    return np.mean(rr_scores) if rr_scores else 0

def ndcg_at_k(relevant: List[setattr], retrieved: List[str], k: int) -> float:
    '''
        If a relevant document appears higher in the list, it receives more weight than if it appears lower down. 
    '''
    retrieved = retrieved + [''] * (k - len(retrieved))
    dcg = sum((1 / np.log2(i + 2)) if retrieved[i] in relevant else 0 for i in range(k))
    idcg = sum(1 / np.log2(i + 2) for i in range(min(len(relevant), k)))
    return dcg / idcg if idcg > 0 else 0

def evaluate_system(queries_relevant_retrieved: Dict[str, Tuple[List[str], List[str]]]) -> Dict[str, float]:
    results = {
        'Mean Average Precision': mean_average_precision(queries_relevant_retrieved),
        'Mean Reciprocal Rank': mean_reciprocal_rank(queries_relevant_retrieved),
    }

    # Calculate NDCG@k for each query based on number of retrieved documents
    ndcg_scores = []
    for query, (relevant, retrieved) in queries_relevant_retrieved.items():
        k = 6 # len(retrieved)  # Cut-off based on number of retrieved docs
        ndcg = ndcg_at_k(relevant, retrieved, k)
        ndcg_scores.append(ndcg)
    results['Average NDCG'] = np.mean(ndcg_scores)

    # Calculate precision and recall at each cut-off 
    for k in range(1, 7):
        precision_scores, recall_scores = [], []
        for query, (relevant, retrieved) in queries_relevant_retrieved.items():
            if len(retrieved) >= k:
                precision = precision_at_k(relevant, retrieved, k)
                recall = recall_at_k(relevant, retrieved, k)
                precision_scores.append(precision)
                recall_scores.append(recall)
        results[f'Precision@{k}'] = np.mean(precision_scores) if precision_scores else 0
        results[f'Recall@{k}'] = np.mean(recall_scores) if recall_scores else 0

    precision_scores, recall_scores = [], []
    for query, (relevant, retrieved) in queries_relevant_retrieved.items():
        if len(retrieved) >= len(relevant):
            precision = precision_at_k(relevant, retrieved, len(relevant))
            recall = recall_at_k(relevant, retrieved, len(relevant))
            precision_scores.append(precision)
            recall_scores.append(recall)
    results[f'Precision@#o'] = np.mean(precision_scores) if precision_scores else 0
    results[f'Recall@#o'] = np.mean(recall_scores) if recall_scores else 0
    return results


def parse_arguments():
    parser = argparse.ArgumentParser(description='Script for evaluating MTEB.')

    #general arguments
    parser.add_argument('--log_dir', type=str, default='', 
                        help="Folder where results will be stored")
    parser.add_argument('--max_length', type=int, default=450, help="Embedding model chunk max length")
    parser.add_argument('--dataset_name_or_path', type=str, default='princeton-nlp/SWE-bench_Verified', 
                        help='Dataset name or path')
    parser.add_argument('--query_type', type=str, default="llmsummary", 
                        help="Use llmsummary (original) to employ the llm summaries (original issue descriptions) as query")
    parser.add_argument('--out_file_name', type=str, default='results.pickle', help='Name of the file to save the results')
    return parser.parse_args()  

if __name__ == '__main__':
    args = parse_arguments()
    target_set = args.dataset_name_or_path.split('/')[-1]
    embedding_retrieval_results_file_path = f'{args.log_dir}/cortexa_{target_set}_{args.query_type}_ordered_files.pickle'
    if not os.path.exists(embedding_retrieval_results_file_path):
        logging.error(f"Results of embedding retrieval not found at {embedding_retrieval_results_file_path}")
        exit(1)
    ordered_files_instances = pickle.load(open(embedding_retrieval_results_file_path, 'rb'))
    queries_relevant_retrieved = {instance_id: (doc[1], doc[0]) for instance_id, doc in ordered_files_instances.items()}
    logging.info(f"Loaded results for {len(queries_relevant_retrieved)} instance(s)")

    # Run evaluation
    evaluation_results = evaluate_system(queries_relevant_retrieved)

    results = {'count': len(queries_relevant_retrieved)}
    for metric, score in evaluation_results.items():
        results[metric] = f"{score:.4f}"
        
    pprint(results)
    print(queries_relevant_retrieved['astropy__astropy-12907'][0], queries_relevant_retrieved['astropy__astropy-12907'][1][0])
    with open(f'{args.log_dir}/{args.out_file_name}', 'wb') as filep:
        pickle.dump(results, filep, pickle.HIGHEST_PROTOCOL)
