"""Read-only distillation diagnostics; norms always refer to the supplied subset."""

import hashlib
import itertools
import json
import math

import torch


def _number(value):
    value = float(value)
    return value if math.isfinite(value) else None


def _cosine(a, b):
    na, nb = torch.linalg.vector_norm(a), torch.linalg.vector_norm(b)
    if not torch.isfinite(na) or not torch.isfinite(nb) or na == 0 or nb == 0:
        return None
    return _number((torch.dot(a / na, b / nb)).clamp(-1, 1))


def gradient_report(terms, named_parameters, weights=None):
    """Differentiate each scalar on one graph without writing parameter .grad.

    Unused coordinates are zero, not dropped from pairwise comparisons. Frozen
    parameters are reported as unused. Constant terms have no gradient direction.
    """
    named = list(named_parameters)
    names = [n for n, _ in named]
    if len(set(names)) != len(names) or len({id(p) for _, p in named}) != len(named):
        raise ValueError("named_parameters must have unique names and tensors")
    weights = weights or {}
    active = [(i, p) for i, (_, p) in enumerate(named) if p.requires_grad]
    items, vectors, weighted_vectors = {}, {}, {}
    for name, term in terms.items():
        if not torch.is_tensor(term) or term.numel() != 1:
            raise ValueError(f"term {name} must be a scalar tensor")
        constant = not term.requires_grad
        grads = torch.autograd.grad(term, [p for _, p in active], retain_graph=True,
                                    allow_unused=True) if active and not constant else [None] * len(active)
        by_index = dict(zip((i for i, _ in active), grads))
        pieces, unused = [], []
        for i, (pn, p) in enumerate(named):
            g = by_index.get(i)
            if g is None:
                unused.append(pn)
                pieces.append(torch.zeros(p.numel(), dtype=torch.float64))
            else:
                pieces.append(g.detach().reshape(-1).to(device="cpu", dtype=torch.float64))
        vector = torch.cat(pieces) if pieces else torch.empty(0, dtype=torch.float64)
        weight = float(weights.get(name, 1.0))
        weighted = vector * weight
        raw_finite = bool(torch.isfinite(vector).all()) and bool(torch.isfinite(term.detach()).all())
        finite = raw_finite and math.isfinite(weight) and bool(torch.isfinite(weighted).all())
        raw_norm = _number(torch.linalg.vector_norm(vector)) if raw_finite else None
        weighted_norm = _number(torch.linalg.vector_norm(weighted)) if finite else None
        items[name] = {"raw_norm": raw_norm, "weighted_norm": weighted_norm,
                       "weight": _number(weight), "finite": finite,
                       "zero_gradient": raw_norm == 0, "constant": constant,
                       "unused": unused, "n_params_used": len(named) - len(unused),
                       "n_params_unused": len(unused),
                       "numel_used": sum(p.numel() for n, p in named if n not in unused),
                       "direction": {f"cos_{k}": None for k in ("vel", "hid", "attn", "gt")}}
        items[name]["constant"] = constant or raw_norm == 0
        items[name]["no_dependency"] = len(unused) == len(named)
        items[name]["zero_parameters"] = [pn for i, (pn, _) in enumerate(named)
                                           if by_index.get(i) is not None and not bool(by_index[i].detach().count_nonzero())]
        vectors[name] = vector if raw_finite else torch.full_like(vector, float("nan"))
        weighted_vectors[name] = weighted if finite else torch.full_like(weighted, float("nan"))
    total = sum(weighted_vectors.values(), torch.zeros(sum(p.numel() for _, p in named), dtype=torch.float64))
    canonical = list(dict.fromkeys(("vel", "hid", "attn", "gt", *items)))
    pairwise = {f"{a}_{b}": _cosine(vectors[a], vectors[b]) if a in vectors and b in vectors else None
                for a, b in itertools.combinations(canonical, 2)}
    for name, vector in vectors.items():
        direction = items[name]["direction"]
        direction["cos_total"] = _cosine(weighted_vectors[name], total)
        for other, other_vector in vectors.items():
            direction[f"cos_{other}"] = _cosine(vector, other_vector)
    unused_all = [n for n, _ in named if all(n in item["unused"] for item in items.values())]
    return {"items": items, "pairwise_cosine": pairwise,
            "unused": unused_all,
            "zero_gradient_parameters": [n for n, _ in named if all(
                n in item["unused"] or n in item["zero_parameters"] for item in items.values())],
            "no_dependency_terms": [n for n, item in items.items() if item["no_dependency"]],
            "constant": [n for n, item in items.items() if item["constant"]],
            "finite": all(item["finite"] for item in items.values()),
            "n_params_used": len(named) - len(unused_all), "n_params_unused": len(unused_all),
            "parameters": [{"name": n, "numel": p.numel(), "shape": list(p.shape),
                            "requires_grad": p.requires_grad} for n, p in named],
            "parameter_names": names, "n_parameters": len(named),
            "numel": sum(p.numel() for _, p in named),
            "note": "Subset norms on the same named coordinates; unused means autograd returned None (including frozen parameters); zero_parameters are used but identically zero gradients; constant includes zero-direction terms."
            }


def _tokenize(tokenizer, prompt, max_length):
    text = tokenizer.apply_chat_template([{"role": "user", "content": prompt}],
                                         tokenize=False, add_generation_prompt=True, enable_thinking=False)
    encoded = tokenizer(text, padding="max_length", truncation=True,
                        max_length=max_length, return_tensors="pt")
    full = tokenizer(text, padding=False, truncation=False, return_tensors="pt")
    ids = torch.as_tensor(encoded["input_ids"])[0].tolist()
    mask = torch.as_tensor(encoded["attention_mask"])[0].tolist()
    full_ids = torch.as_tensor(full["input_ids"])[0].tolist()
    digest = hashlib.sha256(json.dumps({"ids": ids, "mask": mask}, separators=(",", ":")).encode()).hexdigest()
    return {"input_ids": ids, "attention_mask": mask, "hash": digest,
            "valid_length": sum(mask), "untruncated_length": len(full_ids),
            "truncated": len(full_ids) > max_length}


def token_alignment_report(student_tokenizer, teacher_tokenizer, prompts, max_length):
    """Mirror TextEncoder.attention_mask's real chat-template/tokenization path."""
    if max_length < 1:
        raise ValueError("max_length must be positive")
    rows = []
    for index, prompt in enumerate(prompts):
        student = _tokenize(student_tokenizer, prompt, max_length)
        teacher = _tokenize(teacher_tokenizer, prompt, max_length)
        if len(student["input_ids"]) != max_length or len(teacher["input_ids"]) != max_length:
            raise ValueError("tokenizer did not pad to max_length")
        matched = [a == b and ma == mb for a, b, ma, mb in zip(
            student["input_ids"], teacher["input_ids"], student["attention_mask"], teacher["attention_mask"])]
        union = [bool(a or b) for a, b in zip(student["attention_mask"], teacher["attention_mask"])]
        n_valid = sum(union)
        rate = sum(m and v for m, v in zip(matched, union)) / n_valid if n_valid else 1.0
        rows.append({"index": index, "prompt": prompt, "student": student, "teacher": teacher,
                     "student_ids": student["input_ids"], "teacher_ids": teacher["input_ids"],
                     "student_mask": student["attention_mask"], "teacher_mask": teacher["attention_mask"],
                     "student_len": student["valid_length"], "teacher_len": teacher["valid_length"],
                     "student_hash": student["hash"], "teacher_hash": teacher["hash"],
                     "student_truncated": student["truncated"], "teacher_truncated": teacher["truncated"],
                     "identical": all(matched), "matched": sum(m and v for m, v in zip(matched, union)), "matched_positions": matched, "matched_rate": rate,
                     "truncated": student["truncated"] or teacher["truncated"]})
    return {"n_prompts": len(rows), "max_length": max_length, "per_prompt": rows,
            "note": "Real TextEncoder chat-template path; matched counts valid ID+mask matches, not padding.",
            "summary": {"identical_prompts": sum(r["identical"] for r in rows),
                        "truncated_prompts": sum(r["truncated"] for r in rows),
                        "mean_matched_rate": sum(r["matched_rate"] for r in rows) / len(rows) if rows else None,
                        "note": "ID and mask equality is not semantic alignment. Rate uses the union of valid positions; padding IDs are still checked for identical_prompts."}}


def attention_padding_report(student_attn, teacher_attn, student_mask, teacher_mask=None):
    """Head-mean attention on common queries/text; do not renormalize text keys."""
    if teacher_mask is None:
        teacher_mask = student_mask
    a, b = student_attn.detach().double(), teacher_attn.detach().double()
    if a.ndim != 4 or b.ndim != 4 or a.shape[0] != b.shape[0]:
        raise ValueError("attention must be (B,H,Nq,T) with matching batch")
    if min(a.shape[2:]) < 1 or min(b.shape[2:]) < 1:
        raise ValueError("attention query/text axes must be nonempty")
    n, t = min(a.shape[2], b.shape[2]), min(a.shape[3], b.shape[3])
    qi_a = torch.linspace(0, a.shape[2] - 1, n, device=a.device).long()
    qi_b = torch.linspace(0, b.shape[2] - 1, n, device=b.device).long()
    a, b = a.mean(1)[:, qi_a, :t], b.mean(1)[:, qi_b, :t].to(a.device)
    ms, mt = torch.as_tensor(student_mask, device=a.device).bool(), torch.as_tensor(teacher_mask, device=a.device).bool()
    if ms.ndim != 2 or mt.ndim != 2 or ms.shape[0] != a.shape[0] or mt.shape[0] != b.shape[0] or min(ms.shape[1], mt.shape[1]) < t:
        raise ValueError("text masks must cover the common text axis and batch")
    ms, mt = ms[:, :t], mt[:, :t]
    valid, pad = (ms & mt)[:, None, :], (~ms & ~mt)[:, None, :]
    mismatch = (ms != mt)[:, None, :]
    diff = (a - b).square()
    total = diff.sum()
    def ratio(x, y):
        return _number(x / y) if y > 0 else None
    def mass(x, mask):
        v = (x * mask[:, None, :]).sum(-1).mean()
        p = (x * (~mask)[:, None, :]).sum(-1).mean()
        return {"valid_mass": _number(v), "pad_mass": _number(p),
                "pad_fraction_of_text_mass": ratio(p, v + p)}
    sm, tm = mass(a, ms), mass(b, mt)
    return {"student": sm, "teacher": tm,
            "student_valid_mass": sm["valid_mass"], "student_padding_mass": sm["pad_mass"],
            "teacher_valid_mass": tm["valid_mass"], "teacher_padding_mass": tm["pad_mass"],
            "padding_error_fraction": ratio((diff * pad).sum(), total),
            "fro_error": _number(total), "valid_fro_error": _number((diff * valid).sum()),
            "pad_fro_error": _number((diff * pad).sum()),
            "valid_error_ratio": ratio((diff * valid).sum(), total),
            "pad_error_ratio": ratio((diff * pad).sum(), total),
            "mask_mismatch_error_ratio": ratio((diff * mismatch).sum(), total),
            "metadata": {"head_mode": "mean", "n_queries": n, "text_length": t,
                         "student_query_indices": qi_a.tolist(), "teacher_query_indices": qi_b.tolist(),
                         "text_key_normalization": "fullsoftmax/nonrenormalized",
                         "note": "Text slice of softmax over all image+text keys; valid/pad errors use common masks; mismatched-mask positions are separate."}}
