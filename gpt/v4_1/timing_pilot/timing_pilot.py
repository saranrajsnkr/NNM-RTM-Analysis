"""Plan v4.1 conditional, disposable timing pilot on a single T4."""

import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
import csv
from datetime import datetime, timezone
from hashlib import file_digest, sha256
import json
from pathlib import Path
import resource
import signal
from statistics import mean, median
import sys
from tempfile import TemporaryDirectory
import time

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path[:0] = [str(REPO / "gpt/v2"), str(REPO)]
from common import SimpleCNN, evaluate, train_client
from frozen_cache_replay import load_byzfl
from swb_instrumented import _trim_mean, reconstructions_from_profiles

CONFIRMATION = REPO / "gpt/v4_1/confirmation_freeze_20261208T102301Z/confirmation_protocol.md"
PREFLIGHT = REPO / "gpt/v4_1/r0_prelaunch_20261208T085942Z/input_manifest.json"
DEPENDENCY = REPO / "gpt/v2_runs/frozen_cache_replay/reference_dependencies/byzfl-0.0.11"
CONFIRMATION_HASH = "83cb0d72e60a8f1fd459f42840aebd82a308a6f29aadf3818a8b44f66bdafbe0"
INPUT_HASH = "8b3c0af3c25d46dd48566b62220fafec24abb2bcc7b54c37ae60c68d0153a1bb"
SEED, CLIENTS, SAMPLED, CHUNK, VIEWS = 42, 20, 10, 512, 2
BYZANTINE = frozenset(range(4))
STATE, RESTORED, TM, ROTATED = "swb_state", "swb_restored_trimmed", "trimmed_mean", "rotated_trimmed_mean"
NNM_TM, NNM_ROTATED, SHARED = "nnm_trimmed_mean", "nnm_rotated_trimmed_mean", "shared_nnm_mean"
CACHED_ARMS = (STATE, RESTORED, TM, ROTATED, NNM_TM, NNM_ROTATED)
NO_CACHE_ARMS = (TM, ROTATED, NNM_TM, NNM_ROTATED, STATE)
JOBS = (
    *(("cached", "alie", arm, 3) for arm in CACHED_ARMS),
    ("cached", "clean", SHARED, 1),
    *(("no_cache", "alie", arm, 3) for arm in NO_CACHE_ARMS),
)
RATE, CAP = 0.55, 0.50
COMPUTE_STOP_BUFFER_SECONDS = 120.0
ROUND_FIELDS = (
    "local_training_seconds", "attack_and_pool_seconds", "nnm_seconds", "rotation_generation_seconds",
    "aggregation_seconds", "inverse_rotation_seconds", "aggregation_block_wall_seconds", "validation_seconds",
    "checkpoint_seconds", "round_wall_seconds",
)


def now():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def digest(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def write_json(path,payload):
    temp=path.with_suffix(".partial")
    temp.write_text(json.dumps(payload,indent=2,allow_nan=False)+"\n")
    temp.replace(path)


def write_csv(path, rows):
    if not rows:
        return
    temp = path.with_suffix(".partial")
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with temp.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def verify_preflight():
    path = HERE/"source_manifest.json"
    expected = path.with_suffix(".sha256").read_text().split()[0]
    if digest(path) != expected:
        raise ValueError("Source manifest checksum differs")
    manifest = json.loads(path.read_text())
    if digest(CONFIRMATION) != CONFIRMATION_HASH or digest(PREFLIGHT) != INPUT_HASH:
        raise ValueError("The accepted confirmation or development-data freeze differs")
    for name, expected in manifest["source_sha256"].items():
        if digest(REPO/name) != expected:
            raise ValueError(f"Frozen execution source changed: {name}")
    data = json.loads(PREFLIGHT.read_text())["held_out_validation"]
    for name, expected in data["training_batch_file_sha256"].items():
        if digest(REPO/name) != expected:
            raise ValueError(f"CIFAR-10 training bytes changed: {name}")
    return data,manifest


def partition_indices(targets, validation_size):
    # The audited original-partition loader continues the seed-123 stream
    # after selecting validation. Resetting it here changes the clients.
    rng=np.random.RandomState(123)
    order=rng.permutation(len(targets))
    val=order[:validation_size]
    remaining=np.sort(order[validation_size:])
    clients=[[] for _ in range(CLIENTS)]
    for label in range(int(targets.max())+1):
        indices=remaining[targets[remaining]==label]
        rng.shuffle(indices)
        cuts=(np.cumsum(rng.dirichlet(np.repeat(.5,CLIENTS)))*len(indices)).astype(int)[:-1]
        for selected, shard in zip(clients,np.split(indices,cuts),strict=True):
            selected.extend(shard.tolist())
    return clients,val


def load_real_data(frozen_validation):
    from torchvision.datasets import CIFAR10
    from torchvision.transforms import Compose, Normalize, ToTensor
    transform=Compose([ToTensor(),Normalize((.4914,.4822,.4465),(.2023,.1994,.2010))])
    dataset=CIFAR10(REPO/"data",train=True,download=False,transform=transform)
    clients, val=partition_indices(np.asarray(dataset.targets),5000)
    if sha256(val.astype("<i8").tobytes()).hexdigest()!=frozen_validation["indices_sha256"]:
        raise ValueError("Validation examples changed")
    return dataset,clients,val,SimpleCNN


def loaders_for(dataset,clients,val):
    from torch.utils.data import DataLoader,Subset
    loaders=[DataLoader(Subset(dataset,indices),batch_size=32,shuffle=True,
                        generator=torch.Generator().manual_seed(1000*SEED+cid))
             for cid,indices in enumerate(clients)]
    return loaders,DataLoader(Subset(dataset,val.tolist()),batch_size=128,shuffle=False)


def sample_schedule(rounds):
    rng=np.random.RandomState(SEED)
    return [rng.choice(CLIENTS,SAMPLED,replace=False).tolist() for _ in range(rounds)]


def fingerprint(loaders):
    checksum=sha256()
    for loader in loaders:
        checksum.update(loader.generator.get_state().numpy().tobytes())
    return checksum.hexdigest()


def flat(state):
    return torch.cat([tensor.detach().reshape(-1) for tensor in state.values()])


def restore(vector,template):
    sizes=[tensor.numel() for tensor in template.values()]
    return {key:part.view_as(value)
            for (key,value),part in zip(template.items(),vector.split(sizes),strict=True)}


def alie_state(honest_states,reference):
    residuals=honest_states.double()-reference.double()
    attack=residuals.mean(dim=0)+1.5*residuals.std(dim=0,correction=1)
    return (reference.double()+attack).to(reference.dtype)


def sync(device):
    if device.type=="cuda":
        torch.cuda.synchronize(device)


class DevicePhases:
    """Use CUDA events within the chunk loop and one block synchronization."""
    def __init__(self,device):
        self.device=device
        self.events=defaultdict(list)
        self.wall=Counter()

    @contextmanager
    def measure(self,name):
        if self.device.type=="cuda":
            start,end=(torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            yield
            end.record()
            self.events[name].append((start,end))
        else:
            start=time.perf_counter()
            yield
            self.wall[name]+=time.perf_counter()-start

    def seconds(self,name):
        if self.device.type=="cuda":
            return sum(start.elapsed_time(end) for start,end in self.events[name])/1000
        return float(self.wall[name])


def rotation_seed(round_number,view,chunk_index):
    key=f"v4.1-rotation|{SEED}|{round_number}|{view}|{chunk_index}"
    return int.from_bytes(sha256(key.encode()).digest()[:8],"big")%(2**63)


def qr(width,device,dtype,round_number,view,index):
    if width==1:
        return torch.ones((1,1),device=device,dtype=dtype)
    generator=torch.Generator(device=device).manual_seed(rotation_seed(round_number,view,index))
    sample=torch.randn((width,width),device=device,dtype=dtype,generator=generator)
    return torch.linalg.qr(sample)[0]


def rotated_treatment(pool, q, arm, round_number, phases):
    out = torch.zeros_like(pool[0])
    for view in range(VIEWS):
        for index,start in enumerate(range(0,out.numel(),CHUNK)):
            block=pool[:,start:start+CHUNK].contiguous()
            with phases.measure("rotation_generation_seconds"):
                rotation=qr(block.size(1),block.device,block.dtype,round_number,view,index)
            with phases.measure("aggregation_seconds"):
                y=block@rotation
                if arm in (ROTATED,NNM_ROTATED,SHARED):
                    z=_trim_mean(y,q)
                else:
                    profiles,ordering=y.sort(dim=1)
                    if arm==RESTORED:
                        reconstructed=reconstructions_from_profiles(profiles,ordering,q)
                        z=_trim_mean(reconstructed,q)
                    else:
                        center=_trim_mean(profiles,q)
                        index_medoid=torch.linalg.vector_norm(profiles-center,dim=1).argmin()
                        # Gather on device, preserving first-index argmin and its ordering.
                        winner=ordering.index_select(0,index_medoid.reshape(1))[0]
                        z=center[winner.argsort()]
            with phases.measure("inverse_rotation_seconds"):
                out[start:start+block.size(1)].add_(z@rotation.T)
    with phases.measure("aggregation_seconds"):
        out.div_(VIEWS)
    return out


def clean_equivalence(byzfl,residuals,round_number):
    phases=DevicePhases(residuals.device)
    neighbors=byzfl.NNM(f=0)(residuals.clone())
    expected=residuals.mean(dim=0)
    ordinary=_trim_mean(neighbors,1)
    rotated=rotated_treatment(neighbors,1,SHARED,round_number,phases)
    sync(residuals.device)
    scale=max(1e-12,float(residuals.abs().max()))
    tolerance=128*torch.finfo(residuals.dtype).eps*scale
    errors={name:float((value-expected).abs().max()) for name,value in (
        ("nnm_rows",neighbors),("nnm_tm",ordinary),("nnm_rotated_tm",rotated))}
    report=dict(tolerance=tolerance,max_absolute_errors=errors,passed=all(e<=tolerance for e in errors.values()))
    if not report["passed"]:
        raise ValueError(f"Clean NNM mean equivalence failed: {report}")
    return report


@torch.no_grad()
def aggregate(byzfl,pool,reference,arm,f_bound,q,round_number):
    device=pool.device
    sync(device)
    block_started=time.perf_counter()
    phases=DevicePhases(device)
    if arm in (NNM_TM,NNM_ROTATED,SHARED):
        with phases.measure("nnm_seconds"):
            residuals=pool-reference
            x=residuals if arm==SHARED else byzfl.NNM(f=f_bound)(residuals)
    else:
        x=pool
    if arm in (STATE,RESTORED,ROTATED,NNM_ROTATED):
        out=rotated_treatment(x,q,arm,round_number,phases)
    else:
        with phases.measure("aggregation_seconds"):
            out=x.mean(0) if arm==SHARED else byzfl.TrMean(f=q)(x)
    if arm in (NNM_TM,NNM_ROTATED,SHARED):
        with phases.measure("aggregation_seconds"):
            out=out+reference
    sync(device)
    total=time.perf_counter()-block_started
    durations={name:phases.seconds(name) for name in ("nnm_seconds","rotation_generation_seconds",
                                                     "aggregation_seconds","inverse_rotation_seconds")}
    return out,durations | {"aggregation_block_wall_seconds":total}


def checkpoint(path,model,cache,round_number,loaders,sampled,config,device,timing):
    state=dict(model=model.state_dict(),cache=cache,round=round_number,
               loader_rng=[loader.generator.get_state() for loader in loaders],
               sampled=sampled,config=config,torch_cpu_rng=torch.get_rng_state(), timing=timing)
    if device.type=="cuda":
        state["torch_cuda_rng"]=torch.cuda.get_rng_state(device)
    temporary=path.with_suffix(".pending")
    with temporary.open("wb") as handle:
        torch.save(state,handle)
        handle.flush()
    temporary.replace(path)


def run_round(byzfl,model,worker,loaders,validation,cache,job,r,sampled,scratch,device):
    mode,condition,arm,_=job
    sampled_byz=BYZANTINE.intersection(sampled) if condition=="alie" else frozenset()
    honest=[cid for cid in sampled if cid not in sampled_byz]
    f_bound=4 if condition=="alie" else 0
    q=(5 if mode=="cached" else 4) if condition=="alie" else 1
    sync(device)
    started=time.perf_counter()
    if device.type=="cuda":
        torch.cuda.reset_peak_memory_stats(device)
    before=fingerprint(loaders)
    current=model.state_dict()
    reference=flat(current)
    stamp=time.perf_counter()
    submissions={}
    for cid in honest:
        worker.load_state_dict(current)
        submissions[cid]=flat(train_client(worker,loaders[cid],epochs=2,lr=.01))
    sync(device)
    local=time.perf_counter()-stamp
    stamp=time.perf_counter()
    if sampled_byz:
        malicious=alie_state(torch.stack([submissions[cid] for cid in honest]),reference)
        submissions.update({cid:malicious for cid in sampled_byz})
    if cache is not None:
        for cid,tensor in submissions.items():
            cache[cid]=tensor
        pool=torch.stack(cache)
    else:
        pool=torch.stack([submissions[cid] for cid in sorted(sampled)])
    sync(device)
    attack_pool=time.perf_counter()-stamp
    pooled, durations=aggregate(byzfl,pool,reference,arm,f_bound,q,r)
    stamp=time.perf_counter()
    model.load_state_dict(restore(pooled,current))
    evaluate(model,validation)
    sync(device)
    val_seconds=time.perf_counter()-stamp
    stamp=time.perf_counter()
    checkpoint(scratch,model,cache,r,loaders,sampled,job,device,durations)
    sync(device)
    ckpt_seconds=time.perf_counter()-stamp
    elapsed=time.perf_counter()-started
    row=dict(mode=mode,condition=condition,arm=arm,round=r,seed=SEED,participation=.5,f_bound=f_bound,trim=q,
             q_s=q if arm==RESTORED else None,q_t=q if arm==RESTORED else None,
             cache_slots=len(pool),sampled_clients=" ".join(map(str,sampled)),honest_sampled=len(honest),
             loader_rng_sha256=before,loader_rng_after_sha256=fingerprint(loaders),
             local_training_seconds=local,attack_and_pool_seconds=attack_pool,
             validation_seconds=val_seconds,checkpoint_seconds=ckpt_seconds,round_wall_seconds=elapsed,
             peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(device) if device.type=="cuda" else None,
             peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved(device) if device.type=="cuda" else None,
             process_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,**durations)
    aux={}
    if arm==SHARED:
        with torch.no_grad():
            stamp=time.perf_counter()
            aux=clean_equivalence(byzfl,pool-reference,r)
            aux["wall_seconds"]=time.perf_counter()-stamp
            if device.type=="cuda":
                aux["peak_cuda_allocated_bytes"]=torch.cuda.max_memory_allocated(device)
                aux["peak_cuda_reserved_bytes"]=torch.cuda.max_memory_reserved(device)
    return row,aux


def run_job(byzfl,job,data,out,scratch,device,rows):
    mode,condition,arm,nrounds=job
    stamp=time.perf_counter()
    train,clients,val,model_factory=data
    loaders,validation=loaders_for(train,clients,val)
    torch.manual_seed(SEED)
    model=model_factory().to(device)
    worker=model_factory().to(device)
    initial=flat(model.state_dict())
    initial_hash=sha256(memoryview(initial.cpu().numpy()).cast("B")).hexdigest()
    cache=[initial.clone() for _ in range(CLIENTS)] if mode=="cached" else None
    sync(device)
    allocation_setup=time.perf_counter()-stamp
    auxiliary={}
    for r,sampled in enumerate(sample_schedule(nrounds),start=1):
        row,auxiliary=run_round(byzfl,model,worker,loaders,validation,cache,job,r,sampled,scratch,device)
        row["initial_state_sha256"]=initial_hash
        rows.append(row)
        write_csv(out/"raw_round_timings.csv",rows)
        print(f"{mode}/{condition}/{arm} round {r}/{nrounds} {row['round_wall_seconds']:.2f}s",flush=True)
    return dict(mode=mode,condition=condition,arm=arm,arm_setup_seconds=allocation_setup,clean_equivalence=auxiliary)


def validate_matrix(rows):
    expected={(m,c,a): n for m,c,a,n in JOBS}
    actual=Counter((r["mode"],r["condition"],r["arm"]) for r in rows)
    if actual!=expected:
        raise ValueError(f"Incomplete pilot: {actual}")
    for m,c,a in expected:
        arms=[r for r in rows if (r["mode"],r["condition"],r["arm"])==(m,c,a)]
        if [r["round"] for r in arms]!=list(range(1,expected[m,c,a]+1)):
            raise ValueError(f"Round sequence mismatch: {m}/{c}/{a}")
        if any(r["cache_slots"]!=(20 if m=="cached" else 10) or r["seed"]!=42 for r in arms):
            raise ValueError(f"Wrong timing cohort: {m}/{c}/{a}")
    for round_number in range(1,4):
        aligned=[r for r in rows if r["condition"]=="alie" and r["round"]==round_number]
        for f in ("sampled_clients","loader_rng_sha256","loader_rng_after_sha256","initial_state_sha256"):
            if len({r[f] for r in aligned})!=1:
                raise ValueError(f"Cross-arm pairing differs for round {round_number}: {f}")


def summarize(rows,jobs,out):
    summaries=[]
    for m,c,a,n in JOBS:
        selected=[r for r in rows if (r["mode"],r["condition"],r["arm"])==(m,c,a)]
        if not selected:
            continue
        summary=dict(mode=m,condition=c,arm=a,planned_rounds=n,timed_rounds=len(selected),
                     mean_honest_clients=mean(r["honest_sampled"] for r in selected))
        for field in ROUND_FIELDS:
            summary[f"mean_{field}"]=mean(r[field] for r in selected)
        summary["median_round_wall_seconds"]=median(r["round_wall_seconds"] for r in selected)
        summary["peak_cuda_reserved_bytes"]=max(r["peak_cuda_reserved_bytes"] or 0 for r in selected)
        summary["peak_cuda_allocated_bytes"]=max(r["peak_cuda_allocated_bytes"] or 0 for r in selected)
        setup=next((j["arm_setup_seconds"] for j in jobs if (j["mode"],j["condition"],j["arm"])==(m,c,a)),None)
        summary["arm_setup_seconds"]=setup
        summaries.append(summary)
    write_csv(out/"per_arm_timings.csv",summaries)
    return summaries


def on_deadline(_signum,_frame):
    raise TimeoutError("Pilot compute cutoff. Return this Studio to Free CPU immediately.")


def timing_main(args):
    stamp=time.time()
    switch=datetime.fromisoformat(args.switch_requested_utc)
    if switch.tzinfo is None:
        raise ValueError("Supply a UTC timestamp from before the T4 switch request")
    switch_seconds=switch.timestamp()
    if switch_seconds>stamp:
        raise ValueError("Switch-request timestamp is in the future")
    cutoff=switch_seconds+CAP/RATE*3600-COMPUTE_STOP_BUFFER_SECONDS
    if cutoff<=stamp:
        raise ValueError("The pilot compute cutoff has passed. Return to Free CPU.")
    if not args.opening_balance.is_finite() or args.opening_balance < args.minimum_balance:
        raise ValueError("The opening balance must cover 0.50 credits and the 6.80 protected credits")
    if args.displayed_rate != args.required_rate:
        raise ValueError("This release requires the displayed T4 rate of 0.55 credits/hour")
    if torch.cuda.device_count()!=1 or "T4" not in torch.cuda.get_device_name(0).split():
        raise ValueError("This pilot requires one NVIDIA T4")
    out=Path(args.out)
    out.mkdir(parents=True,exist_ok=False)
    signal.signal(signal.SIGALRM,on_deadline)
    signal.setitimer(signal.ITIMER_REAL,cutoff-time.time())
    device=torch.device("cuda:0")
    rows,job_records=[],[]
    failure=None
    measured_started=None
    start_utc=datetime.fromtimestamp(stamp,timezone.utc).isoformat()
    start_record=dict(pilot_only=True,opening_balance=float(args.opening_balance),
        displayed_t4_rate=float(args.displayed_rate),switch_requested_utc=switch.isoformat(),
        invocation=sys.argv,device=torch.cuda.get_device_name(0),torch_version=str(torch.__version__),
        source_manifest_sha256=digest(HERE/"source_manifest.json"),confirmation_sha256=CONFIRMATION_HASH,
        pre_runner_elapsed_seconds=stamp-switch_seconds,program_setup_seconds=None,
        command_started_utc=start_utc,scoring_started_utc=None,
        compute_cutoff_utc=datetime.fromtimestamp(cutoff,timezone.utc).isoformat())
    write_json(out/"start.json",start_record)
    try:
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark=False
        torch.backends.cudnn.deterministic=True
        validation,_=verify_preflight()
        byzfl=load_byzfl(DEPENDENCY)
        data=load_real_data(validation)
        sync(device)
        measured_started=time.time()
        start_record.update(program_setup_seconds=measured_started-stamp,scoring_started_utc=now())
        write_json(out/"start.json",start_record)
        with TemporaryDirectory(prefix="discard_checkpoints_",dir=out) as directory:
            scratch=Path(directory)/"pilot_checkpoint.pt"
            for job in JOBS:
                job_records.append(run_job(byzfl,job,data,out,scratch,device,rows))
                write_json(out/"job_records.json",job_records)
        validate_matrix(rows)
    except Exception as exc:
        failure=f"{type(exc).__name__}: {exc}"
    finally:
        signal.setitimer(signal.ITIMER_REAL,0)
        finished=time.time()
        summarize(rows,job_records,out)
        write_json(out/"pilot_finished.json",dict(complete=failure is None,reason=failure,rounds_complete=len(rows),
            expected_rounds=34,command_started_utc=start_utc,work_finished_utc=now(),
            time_from_switch_request_to_work_end_seconds=finished-switch_seconds,
            pre_runner_elapsed_seconds=stamp-switch_seconds,
            program_setup_seconds=measured_started-stamp if measured_started is not None else None,
            round_wall_seconds=sum(r["round_wall_seconds"] for r in rows),
            extra_equivalence_seconds=sum(j["clean_equivalence"].get("wall_seconds",0) for j in job_records),
            estimated_charge_until_work_end_credits=(finished-switch_seconds)/3600*RATE,
            actual_paid_end_utc=None,closing_balance=None,recorded_billing="unavailable_pending_dashboard",
            cpu_project_after_switch=True))
        print("TIMING WORK FINISHED. RETURN THE STUDIO TO FREE CPU NOW.",flush=True)
    if failure:
        raise SystemExit(failure)


def main():
    from decimal import Decimal
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--opening-balance",required=True,type=Decimal)
    parser.add_argument("--displayed-rate",required=True,type=Decimal)
    parser.add_argument("--switch-requested-utc",required=True)
    parser.add_argument("--out",required=True)
    parser.set_defaults(minimum_balance=Decimal("7.30"),required_rate=Decimal("0.55"))
    timing_main(parser.parse_args())


if __name__=="__main__":
    main()
