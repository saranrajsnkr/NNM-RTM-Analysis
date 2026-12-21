"""Resumable Stage 4 kernel with the prospective qualification amendments."""
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
from statistics import mean
import sys
from tempfile import TemporaryDirectory
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset, TensorDataset

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "timing_pilot"))
import timing_pilot as pilot

REPO = pilot.REPO
SEEDS = (42, 7, 11)
ENDPOINT = (40, 45, 50, 55, 60)
VALIDATE = tuple(range(5, 61, 5))
CONDITIONS = {
    "alie": pilot.CACHED_ARMS,
    "ipm": (pilot.TM, pilot.ROTATED, pilot.NNM_TM, pilot.NNM_ROTATED),
    "clean": (pilot.STATE, pilot.RESTORED, pilot.TM, pilot.ROTATED, pilot.SHARED),
}
JOBS = [(condition, seed, arm) for condition, arms in CONDITIONS.items()
        for seed in SEEDS for arm in arms]
SOURCE_ENDPOINT = "gpt/v2_runs/ordering_followup/t4_sign_flip_protocol_20261207T085807Z.txt"
SOURCE_ENDPOINT_HASH = "c2780fd023250e7cb0dc3c91cee04940883e3ab8be67e0ac5bb41435e67f6340"


def job_id(condition, seed, arm):
    return f"{condition}_seed{seed}_{arm}"

def keyed_seed(seed, round_number, view, index):
    key = f"v4.1-rotation|{seed}|{round_number}|{view}|{index}"
    return int.from_bytes(sha256(key.encode()).digest()[:8], "big") % 2**63


def rotation_fingerprint(seed, round_number, width):
    checksum = sha256()
    for view in range(pilot.VIEWS):
        for index in range((width + pilot.CHUNK - 1) // pilot.CHUNK):
            checksum.update(keyed_seed(seed, round_number, view, index).to_bytes(8, "big"))
    return checksum.hexdigest()

def rotations(block, seed, round_number, view, index):
    width = block.size(1)
    if width == 1:
        return torch.ones((1, 1), device=block.device, dtype=block.dtype)
    generator = torch.Generator(device=block.device)
    generator.manual_seed(keyed_seed(seed, round_number, view, index))
    return torch.linalg.qr(torch.randn((width, width), generator=generator,
                                     device=block.device, dtype=block.dtype))[0]


def rotate_trim(pool, arm, q, seed, round_number):
    output = torch.zeros_like(pool[0])
    for view in range(pilot.VIEWS):
        for index, block in enumerate(pool.split(pilot.CHUNK, dim=1)):
            rotation = rotations(block, seed, round_number, view, index)
            y = block.contiguous() @ rotation
            if arm == pilot.STATE:
                profiles, ordering = y.sort(dim=1)
                center = pilot._trim_mean(profiles, q)
                winner = torch.linalg.vector_norm(profiles - center, dim=1).argmin()
                ordering = ordering.index_select(0, winner.reshape(1))[0]
                value = center[ordering.argsort()]
            elif arm == pilot.RESTORED:
                profiles, ordering = y.sort(dim=1)
                value = pilot._trim_mean(pilot.reconstructions_from_profiles(profiles, ordering, q), q)
            else:
                value = pilot._trim_mean(y, q)
            start = index * pilot.CHUNK
            output[start:start + block.size(1)].add_(value @ rotation.T)
    return output.div_(pilot.VIEWS)


def aggregate(byzfl, pool, reference, arm, f, q, seed, round_number):
    if arm == pilot.SHARED:
        residuals = pool - reference
        expected = residuals.mean(0)
        if round_number != 1:
            return reference + expected, None, None
        mixed = byzfl.NNM(f=0)(residuals.clone())
        limit = 128 * torch.finfo(pool.dtype).eps * max(1e-12, float(residuals.abs().max()))
        results = {
            "nnm_rows": float((mixed - expected).abs().max()),
            "nnm_tm": float((pilot._trim_mean(mixed, q) - expected).abs().max()),
            "nnm_rotated_tm": float((rotate_trim(mixed, pilot.ROTATED, q, seed, round_number)
                                     - expected).abs().max()),
        }
        if not all(value <= limit for value in results.values()):
            raise ValueError(f"Clean NNM equivalence failed: {results}, tolerance {limit}")
        return reference + expected, limit, max(results.values())
    residual_arm = arm in (pilot.NNM_TM, pilot.NNM_ROTATED)
    x = byzfl.NNM(f=f)(pool - reference) if residual_arm else pool
    if arm in (pilot.TM, pilot.NNM_TM):
        value = byzfl.TrMean(f=q)(x)
    else:
        value = rotate_trim(x, arm, q, seed, round_number)
    return value + reference if residual_arm else value, None, None


def malicious_state(honest, reference, condition):
    if condition == "alie":
        return pilot.alie_state(honest, reference)
    return (reference.double() - (honest.double() - reference.double()).mean(0)).to(reference.dtype)


def tensor_hash(tensor):
    return sha256(tensor.detach().contiguous().cpu().numpy().tobytes()).hexdigest()


def save_checkpoint(path, payload):
    temporary = path.with_suffix(".pending")
    with temporary.open("wb") as handle:
        torch.save(payload, handle)
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def run_job(out, job, data, byzfl, device, binding, deadline=float("inf"), stop=60):
    out.mkdir(parents=True, exist_ok=True)
    lock_path = out / "run.lock"
    with lock_path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return train_locked(out, job, data, byzfl, device, binding, deadline, stop)


def train_locked(out, job, data, byzfl, device, binding, deadline, stop):
    condition, seed, arm = job
    dataset, clients, val, factory = data
    loaders = [DataLoader(Subset(dataset, idx), batch_size=32, shuffle=True,
                          generator=torch.Generator().manual_seed(seed * 1000 + cid))
               for cid, idx in enumerate(clients)]
    validation = DataLoader(Subset(dataset, val.tolist()), batch_size=128, shuffle=False,
                            generator=torch.Generator().manual_seed(seed))
    torch.manual_seed(seed)
    model, worker = factory().to(device), factory().to(device)
    initial = pilot.flat(model.state_dict())
    initial_hash = tensor_hash(initial)
    cache = initial.repeat(pilot.CLIENTS, 1)
    rows = []
    checkpoint = out / "checkpoint.pt"
    config = dict(job=list(job), binding=binding, device=str(device))
    if checkpoint.exists():
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if saved["config"] != config or saved["initial_sha256"] != initial_hash:
            raise ValueError("Checkpoint configuration or initial model differs")
        rows = saved["rows"]
        if [row["round"] for row in rows] != list(range(1, saved["round"] + 1)):
            raise ValueError("Checkpoint history is discontinuous")
        model.load_state_dict(saved["model"])
        cache = saved["cache"].to(device)
        for loader, state in zip(loaders, saved["loaders"], strict=True):
            loader.generator.set_state(state)
        torch.set_rng_state(saved["torch_cpu"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(saved["torch_cuda"], device)
        pilot.write_csv(out / "rounds.csv", rows)

    f = 0 if condition == "clean" else 4
    q = 1 if condition == "clean" else 5
    rng = np.random.RandomState(seed)
    for r in range(1, stop + 1):
        sampled = rng.choice(pilot.CLIENTS, pilot.SAMPLED, replace=False).tolist()
        if r <= len(rows):
            if rows[r - 1]["sampled_clients"] != " ".join(map(str, sampled)):
                raise ValueError("Saved sampling schedule differs")
            continue
        if time.monotonic() >= deadline:
            break
        start = time.monotonic()
        model_state = model.state_dict()
        reference = pilot.flat(model_state)
        bad = pilot.BYZANTINE.intersection(sampled) if f else set()
        before = pilot.fingerprint(loaders)
        honest = []
        for cid in sampled:
            if cid not in bad:
                worker.load_state_dict(model_state)
                value = pilot.flat(pilot.train_client(worker, loaders[cid], epochs=2, lr=.01))
                cache[cid] = value
                honest.append(value)
        if bad:
            malicious = malicious_state(torch.stack(honest), reference, condition)
            for cid in bad:
                cache[cid] = malicious
        with torch.no_grad():
            value, limit, error = aggregate(byzfl, cache, reference, arm, f, q, seed, r)
            model.load_state_dict(pilot.restore(value, model_state))
        accuracy = pilot.evaluate(model, validation) if r in VALIDATE else None
        rows.append(dict(round=r, condition=condition, seed=seed, arm=arm, f_bound=f, q=q,
                         q_s=q if arm == pilot.RESTORED else None, q_t=q if arm == pilot.RESTORED else None,
                         sampled_clients=" ".join(map(str, sampled)), honest_sampled=len(honest),
                         loader_before_sha256=before, loader_after_sha256=pilot.fingerprint(loaders),
                         rotation_schedule_sha256=rotation_fingerprint(seed, r, value.numel()),
                         initial_sha256=initial_hash, aggregate_sha256=tensor_hash(value),
                         model_sha256=tensor_hash(pilot.flat(model.state_dict())),
                         first_pool_sha256=tensor_hash(cache) if r == 1 else None,
                         validation_accuracy=accuracy, clean_nnm_tolerance=limit, clean_nnm_max_error=error,
                         compute_seconds=time.monotonic() - start))
        save_checkpoint(checkpoint, dict(config=config, round=r, rows=rows, initial_sha256=initial_hash,
                                         model=model.state_dict(), cache=cache,
                                         loaders=[x.generator.get_state() for x in loaders],
                                         torch_cpu=torch.get_rng_state(),
                                         torch_cuda=torch.cuda.get_rng_state(device) if device.type == "cuda" else None))
        pilot.write_csv(out / "rounds.csv", rows)
        if r in VALIDATE:
            print(f"{job_id(*job)} round {r}: validation accuracy {accuracy:.2f}%", flush=True)
    return rows


def stage_summary(results):
    pairs = [(a, b) for a, b in ((pilot.ROTATED, pilot.TM), (pilot.NNM_ROTATED, pilot.NNM_TM))]
    availability = {job_id(*job): len(results.get(job, [])) for job in JOBS}
    run_scores = {}
    for job, rows in results.items():
        scores = [row["validation_accuracy"] for row in rows if row["round"] in ENDPOINT]
        if len(scores) == len(ENDPOINT) and all(score is not None for score in scores):
            run_scores[job] = mean(scores)
    comparisons = []
    for condition in ("alie", "ipm"):
        for a, b in pairs:
            seed_effects = {}
            for seed in SEEDS:
                left, right = run_scores.get((condition, seed, a)), run_scores.get((condition, seed, b))
                seed_effects[str(seed)] = None if left is None or right is None else left - right
            values = list(seed_effects.values())
            comparisons.append(dict(condition=condition, rotated=a, control=b, seed_pp=seed_effects,
                                    mean_pp=None if None in values else mean(values)))
    effects = [row["mean_pp"] for row in comparisons]
    pairing = []
    for condition, arms in CONDITIONS.items():
        for seed in SEEDS:
            cohort = [results.get((condition, seed, arm), []) for arm in arms]
            paired_rounds = min(map(len, cohort))
            keys = ("sampled_clients", "loader_before_sha256", "loader_after_sha256",
                    "rotation_schedule_sha256", "initial_sha256", "first_pool_sha256")
            mismatches = [
                dict(round=index + 1, field=key)
                for index in range(paired_rounds) for key in keys
                if len({rows[index][key] for rows in cohort}) != 1
            ]
            pairing.append(dict(condition=condition, seed=seed, paired_rounds=paired_rounds,
                                mismatches=mismatches))
    return dict(rounds_by_run=availability, pairing=pairing, late_accuracy={job_id(*k): v for k, v in run_scores.items()},
                contrasts=comparisons, futility=None if None in effects else all(abs(x) < .5 for x in effects))


def manifest():
    frozen, sources = pilot.verify_preflight()
    if pilot.digest(REPO / SOURCE_ENDPOINT) != SOURCE_ENDPOINT_HASH:
        raise ValueError("Historical endpoint source changed")
    directories = (
        "r0_prelaunch_20261208T085942Z/plan_v4.1.txt",
        "r0_prelaunch_20261208T085942Z/approved_amendments.md",
        "confirmation_freeze_20261208T102301Z/confirmation_protocol.md",
    )
    for name in directories:
        path = HERE.parent / name
        if pilot.digest(path) != path.with_suffix(".sha256").read_text().split()[0]:
            raise ValueError(f"Frozen input changed: {path}")
    paths = list(sources["source_sha256"]) + [SOURCE_ENDPOINT, str((HERE / "run_stage4.py").relative_to(REPO))]
    paths += [str((HERE.parent / name).relative_to(REPO)) for name in directories]
    config = dict(source_sha256={name: pilot.digest(REPO / name) for name in paths},
                  validation=frozen, jobs=[list(job) for job in JOBS], rounds_per_job=60,
                  validation_rounds=list(VALIDATE), endpoint=list(ENDPOINT), endpoint_sha256=SOURCE_ENDPOINT_HASH,
                  torch=str(torch.__version__), python=platform.python_version(), numpy=np.__version__,
                  cuda=torch.version.cuda, cublas=os.environ.get("CUBLAS_WORKSPACE_CONFIG"))
    return config


def smoke(byzfl):
    generator = torch.Generator().manual_seed(501)
    toy = TensorDataset(torch.randn(48, 4, generator=generator), torch.arange(48) % 2)
    data = toy, [list(range(2*i, 2*i+2)) for i in range(20)], np.arange(40, 48), lambda: torch.nn.Linear(4, 2)
    assert len(JOBS) == 45 and len(set(JOBS)) == 45
    reference = torch.tensor([10., -10.])
    honest = reference + torch.tensor([[1., 2.], [3., 6.], [5., 10.]])
    assert torch.equal(malicious_state(honest, reference, "alie"), torch.tensor([16., 2.]))
    assert torch.equal(malicious_state(honest, reference, "ipm"), torch.tensor([7., -16.]))
    device = torch.device("cpu")
    pool = torch.randn(20, 513, generator=generator)
    for arm in pilot.CACHED_ARMS:
        old = pilot.aggregate(byzfl, pool, pool[0], arm, 4, 5, 3)[0]
        new = aggregate(byzfl, pool, pool[0], arm, 4, 5, 42, 3)[0]
        assert torch.equal(old, new), arm
    with TemporaryDirectory(prefix="swb-stage4-smoke-") as directory:
        root = Path(directory)
        for condition, seed, arm in JOBS:
            job = condition, seed, arm
            rows = run_job(root / job_id(*job), job, data, byzfl, device, "smoke", stop=1)
            assert len(rows) == 1
        for condition, arms in CONDITIONS.items():
            for seed in SEEDS:
                states = [torch.load(root / job_id(condition, seed, arm) / "checkpoint.pt", weights_only=True)
                          for arm in arms]
                for key in ("first_pool_sha256", "sampled_clients", "loader_after_sha256", "initial_sha256"):
                    assert len({state["rows"][0][key] for state in states}) == 1, (condition, seed, key)
        job = "alie", 11, pilot.NNM_ROTATED
        resumed = run_job(root / job_id(*job), job, data, byzfl, device, "smoke", stop=5)
        fresh = run_job(root / "fresh", job, data, byzfl, device, "smoke", stop=5)
        assert [{k: v for k, v in row.items() if k != "compute_seconds"} for row in resumed] == [
            {k: v for k, v in row.items() if k != "compute_seconds"} for row in fresh]
    return dict(status="passed", matrix_jobs=45, synthetic_rounds=54, resume_exact=True,
                pilot_operator_match=True, pairing=True, attack_formula_fixtures=True)

