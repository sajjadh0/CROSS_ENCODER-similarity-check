import torch
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer, CrossEncoder, util
from google.colab import files
import io


def integrate_file_and_models():
    bi_model = SentenceTransformer('intfloat/e5-small-v2')
    cross_model = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')

    docs = [
        'Vendor Name',
        'Shor Text',
        'order quantity',
        'Lead Time',
        'Type',
        'Group from OPC',
        'P Rating',
        'Purchase order',
        'Purchasing Document',
        'Item',
        'Concatenate',
        'Good Receipt Number(GRN)',
        'Document Date',
        'Vendor ID',
        'Short Text',
        'Order Unit',
        'Delivery Date',
        'Order Quantity',
        'Scheduled Quantity',
        'Quantity Received',
        'Still to be delivered (qty)',
        'Storage Location',
        'Req. Tracking Number',
        'Material Document',
        'Material Doc.Item',
        'Material Description'
    ]

    passages = [f"passage: {d}" for d in docs]
    encoded_data = bi_model.encode(passages, convert_to_tensor=True)

    return bi_model, cross_model, docs, encoded_data


# MULTI-STAGE PROCESSING

def process_extracted_headers(headers, bi_model, cross_model, docs, encoded_data, k=3):
    results = []

    for header in headers:
        query_text = str(header).strip()

        # Bi-Encoder Retrieval
        query_embedding = bi_model.encode(
            f"query: {query_text}",
            convert_to_tensor=True
        )

        cosine_scores = util.cos_sim(query_embedding, encoded_data)[0]

        top_results = torch.topk(cosine_scores, k=min(k, len(docs)))
        candidate_indices = top_results[1]
        candidates = [docs[idx] for idx in candidate_indices]

        # Cross-Encoder Re-ranking
        pairs = [[query_text, doc] for doc in candidates]
        cross_scores = cross_model.predict(pairs)

        best_idx = np.argmax(cross_scores)
        best_match = candidates[best_idx]
        best_score = float(cross_scores[best_idx])

        results.append((query_text, best_match, best_score))

    return results



#  DISPLAY RESULTS


def display_mapped_results(results):
    print("\n=== Final Column Mapping Results ===\n")
    for input_col, mapped_col, score in results:
        print(f"{input_col} -> {mapped_col} [{score:.4f}]")



# Initialize models
bi_model, cross_model, docs, encoded_data = integrate_file_and_models()

print("Upload Excel or CSV file:")
uploaded = files.upload()

for filename in uploaded.keys():
    print(f"\nProcessing file: {filename}")

    if filename.endswith(".csv"):
        df = pd.read_csv(io.BytesIO(uploaded[filename]))
    elif filename.endswith(".xlsx") or filename.endswith(".xls"):
        df = pd.read_excel(io.BytesIO(uploaded[filename]))
    else:
        raise ValueError("Unsupported file format. Use CSV or Excel.")

    extracted_headers = df.columns.tolist()

    results = process_extracted_headers(
        extracted_headers,
        bi_model,
        cross_model,
        docs,
        encoded_data
    )

    display_mapped_results(results)





