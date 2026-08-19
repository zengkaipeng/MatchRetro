import math

from rdkit import Chem

from utils.chemistry_parse import cano_mol


SCORE_TYPE_LOG_PROBABILITY = "log_probability"
SCORE_TYPE_TTA_RANK = "tta_rank_score"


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


def rerank_probability(predictions, canonicalize=True):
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


def rerank_tta(predictions, canonicalize=True, score_alpha=1.0):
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


def get_rerank_score_type(aug_time):
    if aug_time <= 0:
        raise ValueError("aug_time must be positive")
    if aug_time == 1:
        return SCORE_TYPE_LOG_PROBABILITY
    return SCORE_TYPE_TTA_RANK


def rerank_predictions(
    predictions,
    aug_time,
    canonicalize=True,
    score_alpha=0.1,
):
    if len(predictions) != aug_time:
        raise ValueError(
            "prediction-group count must equal aug_time: "
            f"{len(predictions)} vs {aug_time}"
        )
    score_type = get_rerank_score_type(aug_time)
    if score_type == SCORE_TYPE_LOG_PROBABILITY:
        return rerank_probability(predictions, canonicalize=canonicalize)
    return rerank_tta(
        predictions,
        canonicalize=canonicalize,
        score_alpha=score_alpha,
    )
