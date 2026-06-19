"""Training loop: optimizer + schedule, a single train step that logs the
variance instrument, checkpoint/resume with full RNG state, early-stop on dev
nDCG@10, and a wall-clock cap.

Mixed precision and gradient checkpointing are pod-only; the CPU path runs the
same code without an autocast/scaler.
"""

from __future__ import annotations

import csv
import os
import random
import time

import numpy as np
import torch
from torch.optim import AdamW
from transformers import get_linear_schedule_with_warmup

from src.objectives import LossInputs, compute_loss
from src.seeding import seed_everything
from src.variance import batch_variance_report


def build_optimizer(model, optim_cfg):
    """AdamW with a separate param group for the aux head at ``aux_lr``.

    Linear warmup over ``warmup_frac * max_steps`` then linear decay.
    """
    aux_param_ids = set()
    if getattr(model, "_aux", None) is not None:
        aux_param_ids = {id(p) for p in model._aux.parameters()}

    main_params = [p for p in model.parameters() if id(p) not in aux_param_ids]
    aux_params = [p for p in model.parameters() if id(p) in aux_param_ids]

    groups = [{"params": main_params, "lr": optim_cfg.lr}]
    if aux_params:
        groups.append({"params": aux_params, "lr": optim_cfg.aux_lr})

    optimizer = AdamW(groups, weight_decay=optim_cfg.weight_decay)
    warmup_steps = int(optim_cfg.warmup_frac * optim_cfg.max_steps)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=optim_cfg.max_steps
    )
    return optimizer, scheduler


def _grad_norm(model) -> float:
    total = 0.0
    for p in model.parameters():
        if p.grad is not None:
            total += float(p.grad.detach().norm(2).item()) ** 2
    return total ** 0.5


def train_step(model, batch, cfg, optimizer, scheduler) -> dict[str, float]:
    """One optimizer step; returns logged metrics including the variance report."""
    model.train()
    optimizer.zero_grad()

    pos_scores = model.score(**batch["pos_enc"])                  # (B,)
    neg_scores_flat = model.score(**batch["neg_enc"])             # (B*N,)
    B = batch["batch_size"]
    N = batch["n_negatives"]
    neg_scores = neg_scores_flat.view(B, N)

    aux = None
    if getattr(model, "has_aux", False):
        # Aux reads a query-only encoding; the batch supplies it when present.
        if "q_enc" in batch:
            aux = model.aux(batch["q_enc"]["input_ids"], batch["q_enc"]["attention_mask"])

    inputs = LossInputs(
        pos_scores=pos_scores,
        neg_scores=neg_scores,
        aux=aux,
        log_qref_pos=batch.get("log_qref_pos"),
        log_qref_neg=batch.get("log_qref_neg"),
        margin=cfg.objective.margin,
        clamp=cfg.objective.clamp,
        nu=N,
    )
    loss, obj_metrics = compute_loss(cfg.objective.name, inputs)
    loss.backward()
    grad_norm = _grad_norm(model)                                 # measured pre-clip (keeps the RQ2 signal)
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    optimizer.step()
    scheduler.step()

    scores_pool = torch.cat([pos_scores.detach().unsqueeze(1), neg_scores.detach()], dim=1)
    q_ref_pool = torch.softmax(torch.zeros_like(scores_pool), dim=1)
    if batch.get("log_qref_pos") is not None:
        q_ref_pool = torch.exp(
            torch.cat([batch["log_qref_pos"].unsqueeze(1), batch["log_qref_neg"]], dim=1)
        ).to(scores_pool.dtype)
        q_ref_pool = q_ref_pool / q_ref_pool.sum(dim=1, keepdim=True)
    var_report = batch_variance_report(inputs, scores_pool, q_ref_pool)

    metrics = {"loss": float(loss.item()), "grad_norm": grad_norm,
               "lr": optimizer.param_groups[0]["lr"]}
    metrics.update(obj_metrics)
    metrics.update(var_report)
    return metrics


def evaluate_dev(model, dev_data, cfg) -> dict[str, float]:
    """Rerank the cached MS MARCO dev candidates and return dev metrics.

    Network/data path; stubbed in tests. dev_data carries (queries, corpus,
    candidates, qrels, tokenizer).
    """
    from src.eval_beir import compute_metrics, score_candidates

    queries, corpus, candidates, qrels, tokenizer = dev_data
    run = score_candidates(model, tokenizer, queries, corpus, candidates,
                           max_len=cfg.model.max_len, batch_size=cfg.optim.batch_size)
    return compute_metrics(qrels, run, list(cfg.eval.k_values))


def save_checkpoint(path, model, optimizer, scheduler, step, best, rng_state=None) -> None:
    """Persist model/optimizer/scheduler/step/best and full RNG state."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    if rng_state is None:
        rng_state = {
            "torch": torch.get_rng_state(),
            "numpy": np.random.get_state(),
            "python": random.getstate(),
        }
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "step": step,
            "best": best,
            "rng_state": rng_state,
        },
        path,
    )


def load_checkpoint(path, model, optimizer, scheduler) -> dict:
    """Restore model/optimizer/scheduler and RNG; return {step, best}."""
    ckpt = torch.load(path, weights_only=False)
    model.load_state_dict(ckpt["model"])
    optimizer.load_state_dict(ckpt["optimizer"])
    scheduler.load_state_dict(ckpt["scheduler"])
    rng = ckpt.get("rng_state")
    if rng is not None:
        torch.set_rng_state(rng["torch"])
        np.random.set_state(rng["numpy"])
        random.setstate(rng["python"])
    return {"step": ckpt["step"], "best": ckpt["best"]}


def _write_log(path, rows):
    if not rows:
        return
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    keys = sorted({k for r in rows for k in r})
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)


def train(cfg, model=None, batches=None, dev_data=None,
          max_seconds: float | None = None) -> dict[str, float]:
    """Run the training loop until the earliest stopping condition fires.

    Stops on the earliest of: ``cfg.optim.max_steps``, ``max_seconds`` wall
    clock, or early-stop patience on dev nDCG@10. ``model``/``batches`` may be
    injected for hermetic tests; otherwise they are built from ``cfg``.
    """
    seed_everything(cfg.seed)
    if model is None or batches is None:
        raise ValueError("train() requires model and batches (build-from-cfg path is pod-side)")

    optimizer, scheduler = build_optimizer(model, cfg.optim)
    eval_every = getattr(cfg, "eval_every", cfg.optim.max_steps)
    patience = getattr(cfg, "patience", 1)

    start = time.monotonic()
    step = 0
    best = float("-inf")
    bad_evals = 0
    stopped_early = False
    stopped_on_walltime = False
    saved_best = False
    log_rows = []

    batch_list = list(batches)
    bi = 0
    while step < cfg.optim.max_steps:
        if max_seconds is not None and (time.monotonic() - start) >= max_seconds:
            stopped_on_walltime = True
            break

        batch = batch_list[bi % len(batch_list)]
        bi += 1
        metrics = train_step(model, batch, cfg, optimizer, scheduler)
        step += 1
        metrics["step"] = step

        if dev_data is not None and step % eval_every == 0:
            dev = evaluate_dev(model, dev_data, cfg)
            metrics["dev_ndcg10"] = dev.get("ndcg_cut_10", 0.0)
            if metrics["dev_ndcg10"] > best:
                best = metrics["dev_ndcg10"]
                bad_evals = 0
                save_checkpoint(os.path.join(cfg.out_dir, "best.pt"),
                                model, optimizer, scheduler, step, best)
                saved_best = True
            else:
                bad_evals += 1
                if bad_evals >= patience:
                    stopped_early = True
                    log_rows.append(metrics)
                    break
        log_rows.append(metrics)

    _write_log(os.path.join(cfg.out_dir, "train_log.csv"), log_rows)
    save_checkpoint(os.path.join(cfg.out_dir, "last.pt"),
                    model, optimizer, scheduler, step, best)
    # Eval always loads best.pt; when no dev eval ran (or none improved), the
    # final weights are the best available, so write them there too.
    if not saved_best:
        save_checkpoint(os.path.join(cfg.out_dir, "best.pt"),
                        model, optimizer, scheduler, step, best)
    return {
        "step": step,
        "best": best,
        "stopped_early": stopped_early,
        "stopped_on_walltime": stopped_on_walltime,
    }


def build_run(cfg) -> "tuple[object, object, list[dict]]":
    """Construct (model, tokenizer, batches) from a config on the pod.

    Downloads the backbone and the MS MARCO subset, builds the negative sampler,
    and materializes enough collated batches to cover ``max_steps`` (cycling the
    sampled queries). Returns CPU/GPU-agnostic objects; the caller moves them.
    """
    from src.data import MarcoStore, NegativeSampler, collate
    from src.model import CrossEncoderEBM, build_tokenizer

    model = CrossEncoderEBM(cfg.model.backbone, cfg.model.max_len, aux_head=cfg.model.aux_head)
    tokenizer = build_tokenizer(cfg.model.backbone)

    store = MarcoStore.from_hf(cfg.data.train_queries, cfg.seed, _hf_cache_dir())
    pool_pids = list(store.passages.keys()) if cfg.data.neg_scheme == "random" else None
    sampler = NegativeSampler(
        store, cfg.data.neg_scheme, cfg.data.n_negatives, cfg.seed, pool_pids
    )

    qids = store.qids()
    batch_size = cfg.optim.batch_size
    needed = cfg.optim.max_steps * batch_size
    batches: list[dict] = []
    rows: list = []
    i = 0
    while len(batches) < cfg.optim.max_steps and qids:
        qid = qids[i % len(qids)]
        i += 1
        pos_pid, neg_pids, log_qref = sampler.sample(qid)
        rows.append((
            store.query_text(qid),
            store.passage_text(pos_pid),
            [store.passage_text(p) for p in neg_pids],
            log_qref,
        ))
        if len(rows) == batch_size:
            batches.append(collate(rows, tokenizer, cfg.model.max_len))
            rows = []
        if i >= needed:
            break
    if rows and not batches:
        batches.append(collate(rows, tokenizer, cfg.model.max_len))
    return model, tokenizer, batches


def _hf_cache_dir() -> str:
    """Where MS MARCO downloads land. Honors HF_HOME, falls back to the default."""
    home = os.environ.get("HF_HOME")
    return os.path.join(home, "datasets") if home else os.path.expanduser("~/.cache/huggingface")


def _to_device(batch: dict, device) -> dict:
    """Move a collated batch's tensors to ``device`` (encodings + q_ref)."""
    moved = dict(batch)
    for key in ("pos_enc", "neg_enc", "q_enc"):
        if key in batch and batch[key] is not None:
            moved[key] = {k: v.to(device) for k, v in batch[key].items()}
    for key in ("log_qref_pos", "log_qref_neg"):
        if batch.get(key) is not None:
            moved[key] = batch[key].to(device)
    return moved


def main(config_path: str, max_minutes: float | None = None,
         out_dir: str | None = None) -> dict[str, float]:
    """CLI entry: load cfg, build model/data, train under a wall-clock cap.

    ``out_dir`` overrides ``cfg.out_dir`` (the pod entry script supplies an
    absolute run dir). Honors GPU when present; the same code runs on CPU.
    """
    import dataclasses

    from src.config import load_config, validate_config

    cfg = load_config(config_path)
    validate_config(cfg)
    if out_dir is not None:
        cfg = dataclasses.replace(cfg, out_dir=out_dir)
    os.makedirs(cfg.out_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _, batches = build_run(cfg)
    model.to(device)
    batches = [_to_device(b, device) for b in batches]

    max_seconds = None if max_minutes is None else max_minutes * 60.0
    summary = train(cfg, model=model, batches=batches, dev_data=None,
                    max_seconds=max_seconds)
    print(f"train done: {summary}")
    return summary


def _cli(argv=None) -> int:
    import argparse

    parser = argparse.ArgumentParser(prog="src.train", description="Train the EBM reranker.")
    parser.add_argument("--config", required=True, help="path to a run config YAML")
    parser.add_argument("--out", default=None, help="output dir for checkpoints + log (overrides cfg.out_dir)")
    parser.add_argument("--max-minutes", type=float, default=None, help="wall-clock training cap in minutes")
    args = parser.parse_args(argv)
    main(args.config, max_minutes=args.max_minutes, out_dir=args.out)
    return 0


if __name__ == "__main__":
    import sys

    sys.exit(_cli())
