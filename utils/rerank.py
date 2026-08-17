import math

from rdkit import Chem

from .chemistry_parse import cano_mol


RANK_COMPUTE_LOG_LOGITS = "log_logits"
RANK_COMPUTE_ENSEMBLE = "ensemble"


def get_rank_compute(aug_time):
    if aug_time <= 0:
        raise ValueError("aug_time must be positive")
    if aug_time == 1:
        return RANK_COMPUTE_LOG_LOGITS
    return RANK_COMPUTE_ENSEMBLE


def _canonicalize_smiles(smi):
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None
    return cano_mol(mol)


def _sort_score_dict(score_dict):
    pred = sorted(list(score_dict.keys()), key=lambda x: -score_dict[x])
    scor = [score_dict[x] for x in pred]
    return {"answer": pred, "logits": scor}


def merge_prediction_group(prediction, canonicalize=True):
    merged_prob = {}
    sms, logs = prediction["answer"], prediction["logits"]
    for idx, smi in enumerate(sms):
        if canonicalize:
            smi = _canonicalize_smiles(smi)
            if smi is None:
                continue
        merged_prob[smi] = merged_prob.get(smi, 0.0) + math.exp(logs[idx])

    merged_logits = {
        k: math.log(v + 1e-30) for k, v in merged_prob.items()
    }
    return _sort_score_dict(merged_logits)


def rerank_log_logits(predictions, canonicalize=True):
    merged_prob = {}
    for prediction in predictions:
        group_result = merge_prediction_group(
            prediction, canonicalize=canonicalize
        )
        for idx, smi in enumerate(group_result["answer"]):
            merged_prob[smi] = merged_prob.get(smi, 0.0) + math.exp(
                group_result["logits"][idx]
            )

    merged_logits = {
        k: math.log(v + 1e-30) for k, v in merged_prob.items()
    }
    return _sort_score_dict(merged_logits)


def rerank_ensemble(predictions, canonicalize=True, score_alpha=1.0):
    if score_alpha <= 0:
        raise ValueError("score_alpha should be > 0 for ensemble ranking")

    rank_scores = {}
    for prediction in predictions:
        group_result = merge_prediction_group(
            prediction, canonicalize=canonicalize
        )
        for rank_idx, smi in enumerate(group_result["answer"]):
            rank_scores[smi] = rank_scores.get(smi, 0.0) + (
                1.0 / (score_alpha * rank_idx + 1.0)
            )

    return _sort_score_dict(rank_scores)


def rerank_predictions(
    predictions,
    rank_compute,
    canonicalize=True,
    score_alpha=0.1,
):
    if rank_compute == RANK_COMPUTE_LOG_LOGITS:
        return rerank_log_logits(predictions, canonicalize=canonicalize)
    if rank_compute == RANK_COMPUTE_ENSEMBLE:
        return rerank_ensemble(
            predictions,
            canonicalize=canonicalize,
            score_alpha=score_alpha,
        )
    raise ValueError(f"Unsupported rank_compute: {rank_compute}")
