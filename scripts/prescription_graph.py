import re
import numpy as np

DOSAGE_FORM_PATTERN = re.compile(r'\b(?:inj|tab|cap|syp|injection|tablet|capsule|syrup|suspension|drops|cream|ointment|gel|powder)(?:\.|\b)', re.IGNORECASE)
METADATA_PATTERN = re.compile(r'\b(?:\d+(?:\.\d+)?\s*(?:mg|gm|g|mcg|ml|iu|%)|IV|IM|PO|SC|SL|OD|BD|BID|TDS|TID|QID|SOS|STAT|HS|1-0-0|0-1-0|0-0-1|1-0-1|1-1-1|1-1-0|0-1-1|x\s*\d+|\d+\s*days?)\b', re.IGNORECASE)
OTHER_ORDER_PATTERN = re.compile(r'\b(?:IVF|NS|RL|DNS|D5|Normal Saline|Ringer|75\s*ml/hr|100\s*ml/hr|BP|Pulse|SpO2|temp)\b', re.IGNORECASE)

class PrescriptionNode:
    def __init__(self, node_id, bbox, text, trocr_text="", paddle_text="", confidence=0.90):
        self.node_id = node_id
        self.bbox = bbox  # [x_min, y_min, x_max, y_max]
        self.text = text.strip()
        self.trocr_text = trocr_text or text
        self.paddle_text = paddle_text or text
        self.confidence = confidence

        x_min, y_min, x_max, y_max = bbox
        self.width = max(1.0, float(x_max - x_min))
        self.height = max(1.0, float(y_max - y_min))
        self.center_x = x_min + self.width / 2.0
        self.center_y = y_min + self.height / 2.0

        self.token_types = self._classify_tokens()
        self.is_anchor = "MEDICINE_ANCHOR" in self.token_types

    def _classify_tokens(self):
        types = []
        if OTHER_ORDER_PATTERN.search(self.text):
            types.append("CLINICAL_ORDER")
            return types

        if DOSAGE_FORM_PATTERN.search(self.text):
            types.append("MEDICINE_ANCHOR")

        if METADATA_PATTERN.search(self.text):
            if re.search(r'\b\d+(?:\.\d+)?\s*(?:mg|gm|g|mcg|ml|iu|%)\b', self.text, re.I):
                types.append("STRENGTH")
            if re.search(r'\b(?:IV|IM|PO|SC|SL|ORAL|TOPICAL)\b', self.text, re.I):
                types.append("ROUTE")
            if re.search(r'\b(?:OD|BD|BID|TDS|TID|QID|SOS|STAT|HS|1-0-0|0-1-0|0-0-1|1-0-1|1-1-1)\b', self.text, re.I):
                types.append("FREQUENCY")
            if re.search(r'\b(?:\d+\s*days?|x\s*\d+\s*days?)\b', self.text, re.I):
                types.append("DURATION")

        if not types:
            words = [w for w in self.text.split() if len(w) >= 3]
            if words:
                types.append("MEDICINE_ANCHOR")
            else:
                types.append("NON_MEDICINE")

        return types

class PrescriptionEdge:
    def __init__(self, source_node, target_node):
        self.source_id = source_node.node_id
        self.target_id = target_node.node_id

        # Spatial geometry distances
        self.vert_dist = abs(target_node.center_y - source_node.center_y)
        self.horiz_dist = abs(target_node.center_x - source_node.center_x)

        # Overlaps
        x_overlap = max(0.0, min(source_node.bbox[2], target_node.bbox[2]) - max(source_node.bbox[0], target_node.bbox[0]))
        self.horiz_overlap_ratio = x_overlap / max(1.0, min(source_node.width, target_node.width))

        # Alignment
        self.left_align_diff = abs(source_node.bbox[0] - target_node.bbox[0])

        # Sub-scores
        self.spatial_score = max(0.0, 1.0 - (self.vert_dist / (source_node.height * 3.0)))
        self.alignment_score = max(0.0, 1.0 - (self.left_align_diff / max(100.0, source_node.width)))
        self.line_group_score = 1.0 if self.vert_dist <= (source_node.height * 1.5) else 0.5
        self.medical_compatibility_score = 1.0 if (source_node.is_anchor and not target_node.is_anchor) else 0.3
        self.semantic_score = 0.90 if any(t in target_node.token_types for t in ["STRENGTH", "ROUTE", "FREQUENCY", "DURATION"]) else 0.40

        self.association_score = (
            0.25 * self.spatial_score +
            0.20 * self.alignment_score +
            0.20 * self.line_group_score +
            0.20 * self.medical_compatibility_score +
            0.15 * self.semantic_score
        )

def build_prescription_layout_graph(nodes_data):
    """
    Constructs a prescription graph with nodes and edge associations.
    nodes_data: list of dicts containing bbox, text, trocr_text, paddle_text.
    """
    nodes = []
    for idx, nd in enumerate(nodes_data):
        bbox = nd.get("bbox", [10, idx * 35, 250, idx * 35 + 25])
        txt = nd.get("text", "")
        trocr = nd.get("trocr_text", txt)
        paddle = nd.get("paddle_text", txt)
        conf = nd.get("confidence", 0.90)

        node = PrescriptionNode(idx + 1, bbox, txt, trocr, paddle, conf)
        nodes.append(node)

    # Sort nodes top-to-bottom, left-to-right
    nodes = sorted(nodes, key=lambda n: (n.center_y, n.center_x))

    edges = []
    for i in range(len(nodes)):
        for j in range(i + 1, len(nodes)):
            edge = PrescriptionEdge(nodes[i], nodes[j])
            edges.append(edge)

    return {
        "nodes": nodes,
        "edges": edges,
        "anchors": [n for n in nodes if n.is_anchor]
    }
