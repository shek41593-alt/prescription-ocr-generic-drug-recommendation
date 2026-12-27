import numpy as np

def compute_cer(gt_text, pred_text):
    if not gt_text: return 0.0
    import difflib
    matcher = difflib.SequenceMatcher(None, gt_text, pred_text)
    return float(round(1.0 - matcher.ratio(), 4))

def compute_wer(gt_text, pred_text):
    gt_words = gt_text.strip().split()
    pred_words = pred_text.strip().split()
    if not gt_words: return 0.0
    import difflib
    matcher = difflib.SequenceMatcher(None, gt_words, pred_words)
    return float(round(1.0 - matcher.ratio(), 4))

def evaluate_predictions(gt_list, pred_list):
    cers = [compute_cer(g, p) for g, p in zip(gt_list, pred_list)]
    wers = [compute_wer(g, p) for g, p in zip(gt_list, pred_list)]
    exact_matches = sum(1 for g, p in zip(gt_list, pred_list) if g.strip() == p.strip())
    
    return {
        "mean_cer": float(np.mean(cers)),
        "mean_wer": float(np.mean(wers)),
        "exact_match_accuracy": float(exact_matches / len(gt_list)) if gt_list else 0.0,
        "sample_count": len(gt_list)
    }
