import numpy as np

def resolve_relational_associations(graph_obj):
    """
    Relational Association Engine.
    Pairs metadata nodes to medicine anchor nodes using weighted association scores
    and competing anchor margin analysis.
    """
    nodes = graph_obj["nodes"]
    edges = graph_obj["edges"]
    anchors = graph_obj["anchors"]

    if not nodes:
        return []

    # Map node_id to node object
    node_dict = {n.node_id: n for n in nodes}

    # Group non-anchor metadata nodes to their best anchor
    metadata_nodes = [n for n in nodes if not n.is_anchor and "CLINICAL_ORDER" not in n.token_types]
    clinical_orders = [n for n in nodes if "CLINICAL_ORDER" in n.token_types]

    anchor_associations = {a.node_id: {"anchor": a, "associated_metadata": [], "scores": []} for a in anchors}

    for meta in metadata_nodes:
        candidate_scores = []
        for anchor in anchors:
            # Find edge between anchor and meta
            edge = next((e for e in edges if (e.source_id == anchor.node_id and e.target_id == meta.node_id) or (e.source_id == meta.node_id and e.target_id == anchor.node_id)), None)

            if edge:
                candidate_scores.append({
                    "anchor_id": anchor.node_id,
                    "anchor_text": anchor.text,
                    "score": edge.association_score,
                    "edge": edge
                })

        if not candidate_scores:
            continue

        # Sort candidate anchors by association score
        candidate_scores = sorted(candidate_scores, key=lambda c: c["score"], reverse=True)
        top_cand = candidate_scores[0]

        # Competing Anchor Margin Analysis
        if len(candidate_scores) > 1:
            second_cand = candidate_scores[1]
            margin = top_cand["score"] - second_cand["score"]

            if margin < 0.12 and top_cand["score"] < 0.85:
                # Competing anchors too close in score — mark as ambiguous association review
                anchor_associations[top_cand["anchor_id"]]["associated_metadata"].append({
                    "node": meta,
                    "score": top_cand["score"],
                    "status": "ASSOCIATION_REVIEW",
                    "reason": f"Competing anchor margin too small ({margin:.2f}) between '{top_cand['anchor_text']}' and '{second_cand['anchor_text']}'"
                })
                continue

        if top_cand["score"] >= 0.45:
            anchor_associations[top_cand["anchor_id"]]["associated_metadata"].append({
                "node": meta,
                "score": top_cand["score"],
                "status": "ASSOCIATED",
                "reason": "Strong spatial & semantic compatibility"
            })
            anchor_associations[top_cand["anchor_id"]]["scores"].append(top_cand["score"])

    # Reconstruct final structured records
    reconstructed_records = []
    for a_id, data in anchor_associations.items():
        anchor = data["anchor"]
        meta_list = data["associated_metadata"]

        combined_text = anchor.text
        for m_item in meta_list:
            if m_item["status"] == "ASSOCIATED":
                combined_text += " " + m_item["node"].text

        avg_assoc_score = float(np.mean(data["scores"])) if data["scores"] else 0.90

        reconstructed_records.append({
            "anchor_id": a_id,
            "anchor_text": anchor.text,
            "combined_text": combined_text,
            "metadata_nodes": [m["node"] for m in meta_list],
            "association_confidence": round(avg_assoc_score, 4),
            "reconstruction_status": "HIGH_CONFIDENCE" if avg_assoc_score >= 0.80 else "ASSOCIATION_REVIEW",
            "source_regions": [anchor.node_id] + [m["node"].node_id for m in meta_list]
        })

    # Add standalone clinical orders
    for co in clinical_orders:
        reconstructed_records.append({
            "anchor_id": co.node_id,
            "anchor_text": co.text,
            "combined_text": co.text,
            "metadata_nodes": [],
            "association_confidence": 0.95,
            "reconstruction_status": "CLINICAL_ORDER",
            "source_regions": [co.node_id]
        })

    return reconstructed_records
