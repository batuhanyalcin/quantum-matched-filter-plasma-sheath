"""Hardware campaign: circuit generation, submission to IBM Quantum devices, result collection and readout calibration.

The script is executed on a computer on which an IBM Quantum account is saved (QiskitRuntimeService.save_account):

    python hw_campaign.py devices                                     # backends reachable with the saved account(s)
    python hw_campaign.py submit --backend ibm_rensselaer --tag day1   # build, submit, wait, collect
    python hw_campaign.py submit --backend ibm_rensselaer ibm_fez --tag day1   # several devices, one after another
    python hw_campaign.py status                                      # job status of every session
    python hw_campaign.py collect                                     # download of finished jobs (after an interrupted wait)
    python hw_campaign.py snapshot                                    # execution times and device calibration at run time (no QPU use)
    python hw_campaign.py submit --backend ibm_rensselaer --tag day2 --reuse day1   # same chains on a later day (drift)
    python hw_campaign.py submit --backend ibm_rensselaer --fake --tag dryrun   # local dry run on the digital twin

Accounts: ibm_accounts.example.json is copied to ibm_accounts.json (kept private and excluded from version control), in
which the backends that each saved IBM Quantum account (QiskitRuntimeService(name=...)) may use and, optionally, an
instance are listed. The account that owns the requested backend is selected automatically; without ibm_accounts.json,
the default saved account is used.

Steps of `submit` (timestamped progress is printed):
  1. the backend is connected, and its status and queue length are reported;
  2. for each N in --N (default 8 and 16), --layouts linear qubit chains spanning the current error range of the device are
     selected, H0 / H1@4dB / H1@8dB received vectors are drawn (--trials each), and the circuits are built and transpiled
     (with --n-cal calibration circuits per chain);
  3. all batches are submitted in one Qiskit Runtime Batch (SamplerV2, --shots shots);
  4. while the QPU is busy, the same circuits are simulated locally with a noise model built from the live calibration of
     the device (the "live_model" prediction);
  5. the jobs are awaited, with one status line every --poll seconds (an interruption with Ctrl+C is safe: the jobs keep
     running and are collected later with `collect`);
  6. readout calibration: by default, no QPU job is used. Since the devices are recalibrated every few hours, the device
     calibration valid when each job ran (backend.properties at the start and end times of the job) is downloaded at
     `collect`, the execution times are recorded, and the M3 readout correction is built from the reported assignment
     errors (--readout snapshot). With --readout job, a dedicated M3 calibration job is run instead; with --readout skip,
     only raw counts are kept;
  7. the results are collected into results/campaign/<date>_<backend>_<tag>/.
Every session found is analysed by hw_analysis.py.
"""
import argparse, datetime, json, pathlib, sys, time
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from qmf_lib import template, draw_returns, overlap_circuit, approx_overlap_circuit, truncated_vector, linear_chains, two_qubit_count  # noqa: E402

ROOT = HERE.parent
CAMP = ROOT / "results" / "campaign"

# Saved IBM Quantum accounts and the backends each may use, read from ibm_accounts.json next to this script
# (see ibm_accounts.example.json). Without that file, the default saved account is used for every backend.
_CFG = HERE / "ibm_accounts.json"
_cfg = json.load(open(_CFG)) if _CFG.exists() else {"accounts": {}}
ACCOUNTS = {k: v.get("backends", []) for k, v in _cfg["accounts"].items()}
INSTANCES = {k: v.get("instance") for k, v in _cfg["accounts"].items()}
FAKE_TWIN = {"ibm_rensselaer": "FakeNighthawk", "ibm_pittsburgh": "FakePittsburgh", "ibm_boston": "FakeBoston",
             "ibm_fez": "FakeFez", "ibm_marrakesh": "FakeMarrakesh", "ibm_kingston": "FakeKingston"}

TEMPLATES_2D = pathlib.Path(__file__).resolve().parent.parent / "results" / "vie" / "templates_2d.npz"


def make_template(kind, N):
    """'2d': backscatter of the sheathed cylinder from the two-dimensional volume-integral solver, in which the reflection
    of the sheath itself is included (vie_templates_2d.py). '1d': the transmission-only transfer-matrix template (Campaign 1)."""
    if kind == "1d":
        return template(np.linspace(8e9, 12e9, N))
    T = np.load(TEMPLATES_2D)
    if f"s{N}" not in T.files:
        raise SystemExit(f"no 2-D template for N={N} in {TEMPLATES_2D}; run: python vie_templates_2d.py nominal")
    return T[f"s{N}"]


def chain_pass_manager(backend, lay, seed):
    """Two-stage transpilation by which every gate is kept on the requested linear chain.

    In stage 1, the circuit is compiled for an abstract line of len(lay) qubits in the native basis of the backend (all
    routing SWAPs occur on that line). In stage 2, the line is placed on the physical chain; every two-qubit gate then acts
    between chain neighbours, so that no further routing is needed. With a single preset pass manager and only
    initial_layout, routing through qubits off the chain is possible (it occurred on ibm_rensselaer for 43% of the
    circuits transpiled in that way)."""
    from qiskit.transpiler import CouplingMap, generate_preset_pass_manager
    n, tgt = len(lay), backend.target
    two = [g for g in ("cz", "ecr", "cx") if g in tgt.operation_names][0]
    pm1 = generate_preset_pass_manager(optimization_level=3, basis_gates=[two, "rz", "sx", "x"],
                                       coupling_map=CouplingMap.from_line(n), initial_layout=list(range(n)),
                                       seed_transpiler=seed)
    pm2 = generate_preset_pass_manager(optimization_level=1, backend=backend, initial_layout=list(lay),
                                       seed_transpiler=seed)
    chain = set(int(q) for q in lay)

    def run(circ):
        out = pm2.run(pm1.run(circ))
        used = {out.find_bit(q).index for ins in out.data if ins.operation.name != "barrier" for q in ins.qubits}
        if not used <= chain:
            raise RuntimeError(f"circuit left its chain {sorted(chain)}: uses {sorted(used)}")
        return out
    return run


def _reuse_layouts(tag_or_dir, backend_name, N):
    """Chains used for this backend and N in an earlier session (given by folder name or by a tag such as 'day2')."""
    camp = pathlib.Path(__file__).resolve().parent.parent / "results" / "campaign"
    cands = sorted(d for d in camp.iterdir() if d.is_dir() and (d.name == tag_or_dir or
                   (d.name.endswith("_" + tag_or_dir) and backend_name in d.name)))
    if not cands:
        raise RuntimeError(f"--reuse {tag_or_dir}: no session folder for {backend_name} in {camp}")
    info = json.load(open(cands[-1] / "session.json"))
    for b in info["batches"]:
        if int(b["N"]) == N:
            return b["layouts"]
    raise RuntimeError(f"--reuse {tag_or_dir}: session {cands[-1].name} has no N={N} batch")

NET_MARKERS = ("NameResolution", "getaddrinfo", "Max retries", "ConnectionError", "ConnectTimeout", "ReadTimeout",
               "Connection aborted", "Connection reset", "RemoteDisconnected")


def is_network_error(e):
    """True if e (or any exception in its cause/context chain) is a lost-connection or DNS error, not an account error."""
    seen = set()
    while e is not None and id(e) not in seen:
        seen.add(id(e))
        if any(m in type(e).__name__ or m in str(e) for m in NET_MARKERS):
            return True
        e = e.__cause__ or e.__context__
    return False


def with_retry(fn, what, tries=20, wait=30):
    """fn() is called; after a network error, the call is retried (by default for up to 10 minutes). Other errors are raised at once."""
    for k in range(1, tries + 1):
        try:
            return fn()
        except Exception as e:
            if not is_network_error(e) or k == tries:
                raise
            log(f"network error during {what} (internet down?); retry {k}/{tries - 1} in {wait}s")
            time.sleep(wait)


def connect(acct):
    """The saved account `acct` is opened; if it does not exist, the default account is opened on the matching instance."""
    from qiskit_ibm_runtime import QiskitRuntimeService
    try:
        service = with_retry(lambda: QiskitRuntimeService(name=acct), f"connect ({acct})")
        how = f"saved account '{acct}'"
    except Exception as e:
        if is_network_error(e):
            raise SystemExit(f"cannot reach IBM Quantum (no internet / DNS) after 10 minutes of retries; "
                             f"nothing was submitted for this backend. The same command can be re-run once the connection is restored.")
        inst = INSTANCES.get(acct)
        log(f"no saved account named '{acct}' ({type(e).__name__}); using the default saved account"
            + (f" on instance '{inst}'" if inst else ""))
        service = QiskitRuntimeService(instance=inst) if inst else QiskitRuntimeService()
        how = "default saved account" + (f", instance '{inst}'" if inst else "")
    return service, how


def account_for(backend_name, override=None):
    """Saved-account name that owns a backend (allowlist check)."""
    if override:
        if backend_name not in ACCOUNTS.get(override, []):
            raise ValueError(f"{backend_name} is not on the allowlist of account {override}: {ACCOUNTS.get(override)}")
        return override
    for acct, names in ACCOUNTS.items():
        if backend_name in names:
            return acct
    if not ACCOUNTS:
        return "default"          # no ibm_accounts.json: default saved account for every backend
    raise ValueError(f"{backend_name} is not on any allowlist {ACCOUNTS}; add it to ACCOUNTS to use it")
T0 = time.time()


# ----------------------------------------------------------------------------- printing helpers
def fmt_dt(seconds):
    seconds = int(max(seconds, 0))
    h, rem = divmod(seconds, 3600); m, s = divmod(rem, 60)
    return f"{h}h{m:02d}m{s:02d}s" if h else f"{m}m{s:02d}s"

def log(msg):
    """Timestamped line: [wall clock | elapsed since start] message."""
    print(f"[{datetime.datetime.now():%H:%M:%S} | +{fmt_dt(time.time() - T0)}] {msg}", flush=True)

def step(i, total, title):
    print("", flush=True)
    log(f"===== STEP {i}/{total}: {title} =====")

def job_status(job):
    s = with_retry(job.status, "job status check")
    return getattr(s, "name", str(s)).upper()


# ----------------------------------------------------------------------------- backend helpers
def get_backend(args, name):
    if args.fake:
        import qiskit_ibm_runtime.fake_provider as fp
        twin = FAKE_TWIN.get(name, "FakeNighthawk")
        log(f"dry run: using {twin} (digital twin of {name}); nothing is sent to IBM")
        return None, getattr(fp, twin)()
    acct = account_for(name, args.account)
    log(f"connecting to IBM Quantum for {name} (account '{acct}') ...")
    service, how = connect(acct)
    log(f"connected via {how}")
    backend = service.backend(name)
    return service, backend


def device_summary(backend):
    """Name, size, processor family, status, queue, median 2-qubit and readout error."""
    t = backend.target
    two_q = "ecr" if "ecr" in t.operation_names else ("cz" if "cz" in t.operation_names else "cx")
    e2 = [v.error for v in t[two_q].values() if v is not None and v.error is not None]
    ro = [t["measure"][k].error for k in t["measure"] if t["measure"][k] is not None and t["measure"][k].error is not None]
    proc = getattr(backend, "processor_type", None) or {}
    fam = f"{proc.get('family', '?')} {proc.get('revision', '')}".strip() if isinstance(proc, dict) else str(proc)
    try:
        st = backend.status(); op, pend = st.operational, st.pending_jobs
    except Exception:
        op, pend = "?", "?"
    return dict(name=backend.name, qubits=backend.num_qubits, processor=fam, two_qubit_gate=two_q,
                median_2q_error=float(np.median(e2)) if e2 else None,
                median_readout_error=float(np.median(ro)) if ro else None, operational=op, pending_jobs=pend)


def devices(args):
    """Every backend reachable with the saved account is listed (all instances, if the account has several)."""
    from qiskit_ibm_runtime import QiskitRuntimeService
    rows = []
    for acct, names in ACCOUNTS.items():
        try:
            service, how = connect(acct)
            log(f"account '{acct}': connected via {how}")
        except Exception as e:
            log(f"account '{acct}': could not connect ({type(e).__name__}: {e})")
            continue
        for b in service.backends():
            try:
                rows.append(dict(account=acct, allowed=b.name in names, **device_summary(b)))
            except Exception as e:
                rows.append(dict(account=acct, allowed=b.name in names, name=b.name, qubits=getattr(b, "num_qubits", "?"),
                                 processor=f"(summary failed: {type(e).__name__})"))
    rows.sort(key=lambda r: (str(r.get("processor")), r["name"]))
    print(f"{'account':<12}{'backend':<17}{'allowed':<8}{'qubits':>7}  {'processor':<13}{'2q':<4}{'med 2q err':>11}{'med RO err':>11}{'queue':>7}  operational")
    for r in rows:
        f = lambda x: f"{x:.4f}" if isinstance(x, float) else str(x)
        print(f"{r['account']:<12}{r['name']:<17}{('yes' if r['allowed'] else 'no'):<8}{str(r['qubits']):>7}  {r.get('processor', ''):<13}"
              f"{r.get('two_qubit_gate', ''):<4}{f(r.get('median_2q_error')):>11}{f(r.get('median_readout_error')):>11}"
              f"{str(r.get('pending_jobs', '')):>7}  {r.get('operational', '')}")
    CAMP.mkdir(parents=True, exist_ok=True)
    json.dump(rows, open(CAMP / "devices.json", "w"), indent=2, default=str)
    log(f"saved {CAMP / 'devices.json'}. Submit to several at once: --backend name1 name2 ...")

def backend_report(backend):
    try:
        st = backend.status()
        log(f"backend {backend.name}: {backend.num_qubits} qubits | operational={st.operational} | "
            f"pending jobs in queue={st.pending_jobs} | {st.status_msg}")
    except Exception:
        log(f"backend {backend.name}: {backend.num_qubits} qubits (status not available)")

def snapshot(backend, qubits):
    """Calibration snapshot of the qubits used (readout error, T1, T2), stored with the session."""
    t, out = backend.target, {}
    props = backend.qubit_properties if hasattr(backend, "qubit_properties") else None
    for q in sorted(qubits):
        ro = t["measure"][(q,)].error if (q,) in t["measure"] and t["measure"][(q,)] is not None else None
        try:
            qp = props(q) if props else None
        except Exception:
            qp = None
        out[int(q)] = dict(readout_error=ro, t1=getattr(qp, "t1", None), t2=getattr(qp, "t2", None))
    return out

def _ts(x):
    """ISO time stamp (or datetime) -> timezone-aware datetime; None if missing or unparsable."""
    if not x:
        return None
    if isinstance(x, datetime.datetime):
        return x
    try:
        return datetime.datetime.fromisoformat(str(x).replace("Z", "+00:00"))
    except ValueError:
        return None


def job_execution(job):
    """When a job was created, started and finished on the QPU, and its billed QPU seconds (IBM job metrics)."""
    try:
        m = with_retry(job.metrics, "job metrics") or {}
    except Exception as e:
        log(f"job metrics not available ({type(e).__name__}); execution times not recorded")
        return {}
    ts, us = m.get("timestamps") or {}, m.get("usage") or {}
    return dict(created=ts.get("created"), running=ts.get("running"), finished=ts.get("finished"),
                quantum_seconds=us.get("quantum_seconds"))


def properties_at(backend, when):
    """Device calibration valid at `when` (from the calibration history of the provider); the current one if `when` is None."""
    try:
        return with_retry(lambda: backend.properties(datetime=when), "calibration data") if when else backend.properties()
    except TypeError:                                   # backends without a history (local twins)
        return backend.properties()
    except Exception as e:
        log(f"calibration data for {when} not available ({type(e).__name__})")
        return None


def readout_snapshot(props, qubits):
    """Per-qubit assignment errors P(1|0), P(0|1), readout error, T1 and T2 from a BackendProperties object."""
    out = {}
    for q in sorted({int(x) for x in qubits}):
        try:
            qp = props.qubit_property(q) or {}
        except Exception:
            qp = {}
        val = lambda k: (qp.get(k) or (None,))[0]
        out[q] = dict(p10=val("prob_meas1_prep0"), p01=val("prob_meas0_prep1"), readout_error=val("readout_error"),
                      t1=val("T1"), t2=val("T2"))
    return out


def record_execution(sess_dir, b, job, backend, measured):
    """<batch>_calibration.json is written: execution times and the device calibration in force when the job ran.
    No QPU job is sent; a recalibration between the start and the end of the job is flagged."""
    ex = job_execution(job)
    start, end = _ts(ex.get("running")), _ts(ex.get("finished"))
    p0 = properties_at(backend, start)
    if p0 is None:
        return {}
    p1 = properties_at(backend, end) if end is not None else None
    lu0 = str(getattr(p0, "last_update_date", "") or "")
    lu1 = str(getattr(p1, "last_update_date", "") or "") if p1 is not None else ""
    cal = dict(job=ex, calibration_at_start=lu0, calibration_at_end=lu1 or None,
               recalibrated_during_job=bool(lu1 and lu1 != lu0), qubits=readout_snapshot(p0, measured))
    json.dump(cal, open(sess_dir / f"{b['name']}_calibration.json", "w"), indent=1, default=str)
    log(f"{b['name']}: ran {ex.get('running')} to {ex.get('finished')} ({ex.get('quantum_seconds')} s on the QPU); "
        f"device calibration of {lu0}" + ("; IBM recalibrated during the job" if cal["recalibrated_during_job"] else ""))
    return cal


def m3_from_snapshot(backend, qcal):
    """M3 mitigator built from reported per-qubit assignment errors, instead of a calibration job."""
    import mthree
    mats = []
    for q in range(backend.num_qubits):
        c = qcal.get(q) or qcal.get(str(q))
        if c is None:                                   # qubit not measured in this batch
            mats.append(None)
            continue
        p10, p01 = c.get("p10"), c.get("p01")
        if p10 is None or p01 is None:                  # only the symmetric readout error is reported
            p10 = p01 = c.get("readout_error") or 0.0
        mats.append(np.array([[1 - p10, p01], [p10, 1 - p01]], dtype=np.float32))   # columns: prepared 0, 1 (M3)
    mit = mthree.M3Mitigation(backend)
    mit.cals_from_matrices(mats)
    return mit


def rough_qpu_estimate(n_circuits, shots, sec_per_shot=3e-4, overhead_per_circuit=0.05):
    """Very rough QPU execution time (excludes queue): ~0.3 ms per shot plus per-circuit overhead (typical IBM device)."""
    return n_circuits * (shots * sec_per_shot + overhead_per_circuit)


# ----------------------------------------------------------------------------- waiting
def wait_for_jobs(jobs, poll):
    """One status line per job is printed every `poll` seconds until all jobs are finished; the final statuses are returned."""
    t_start = time.time()
    last = {}
    while True:
        statuses = {}
        for name, job in jobs.items():
            try:
                statuses[name] = job_status(job)
            except Exception as e:                      # network hiccup: keep waiting
                statuses[name] = f"UNKNOWN ({type(e).__name__})"
        parts = []
        for name, job in jobs.items():
            extra = ""
            try:
                m = job.metrics() if hasattr(job, "metrics") else {}
                pos = m.get("position_in_queue") if isinstance(m, dict) else None
                est = m.get("estimated_start_time") if isinstance(m, dict) else None
                if pos is not None:
                    extra += f", queue position {pos}"
                if est:
                    extra += f", est. start {est}"
            except Exception:
                pass
            parts.append(f"{name}: {statuses[name]}{extra}")
        changed = statuses != last
        log(f"waiting {fmt_dt(time.time() - t_start)} | " + " | ".join(parts) + ("" if changed else " (no change)"))
        last = statuses
        if all(s in ("DONE", "ERROR", "CANCELLED") for s in statuses.values()):
            return statuses
        time.sleep(poll)


# ----------------------------------------------------------------------------- submit
def submit(args):
    """The full campaign is run on each backend given with --backend, one after another."""
    names = args.backend
    if not args.fake:
        for nm in names:
            account_for(nm, args.account)                  # allowlist checked before any work
    seed_given = args.seed
    for k, name in enumerate(names, 1):
        args.seed = seed_given          # a fresh data seed per backend unless --seed is given (the two c2day2 sessions share one seed)
        if len(names) > 1:
            print("", flush=True)
            log(f"################ BACKEND {k}/{len(names)}: {name} ################")
        submit_one(args, name)


def submit_one(args, backend_name):
    import mthree
    from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
    from qiskit_aer import AerSimulator
    from qiskit_ibm_runtime import SamplerV2, Batch
    TOTAL = 7

    step(1, TOTAL, "connect")
    service, backend = get_backend(args, backend_name)
    backend_report(backend)
    try:
        d = device_summary(backend)
        log(f"processor {d['processor']}, native 2-qubit gate {d['two_qubit_gate']}, median 2q error "
            f"{d['median_2q_error']:.4f}, median readout error {d['median_readout_error']:.4f}")
    except Exception:
        pass
    name = backend.name
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M")
    sess_dir = CAMP / f"{stamp}_{name}_{args.tag}"
    sess_dir.mkdir(parents=True, exist_ok=False)
    log(f"session folder: {sess_dir}")
    if args.seed is None:                                     # fresh data set per session (all Campaign-1 sessions used seed 2028)
        args.seed = int(time.time() * 1000) % (2 ** 31)
    log(f"random seed {args.seed} (recorded in session.json); template '{args.template}'; routing '{args.routing}'")
    rng = np.random.default_rng(args.seed)

    n_per_batch = len(args.sets) * args.trials + args.layouts * (args.n_cal + args.n_cal0 + args.n_calt * len(args.cal_grid))
    n_total = n_per_batch * len(args.N)
    log(f"plan: N = {args.N}, {args.layouts} qubit chains, {args.trials} trials x {len(args.sets)} sets ({', '.join(args.sets)}) + "
        f"{args.n_cal} calibration circuits per chain -> {n_per_batch} circuits per batch, {n_total} total, "
        f"{args.shots} shots each")
    log(f"rough QPU execution time (excluding queue): ~{fmt_dt(rough_qpu_estimate(n_total, args.shots))}; "
        f"local transpile ~1-3 min; local noise-model simulation ~2-10 min; M3 calibration ~1-3 min + queue")

    step(2, TOTAL, "build and transpile circuits")
    batches, isa_all, used_qubits = [], {}, set()
    for N in args.N:
        n = int(np.log2(N))
        freqs = np.linspace(8e9, 12e9, N)
        s = make_template(args.template, N)
        chains = linear_chains(backend, n)
        if args.reuse:                                                  # chains of an earlier session reused (drift study)
            prev = _reuse_layouts(args.reuse, name, N)
            score_of = {tuple(c[1]): float(c[0]) for c in chains}
            layouts = [list(map(int, lay)) for lay in prev]
            scores = [score_of.get(tuple(lay), float("nan")) for lay in layouts]
            log(f"N={N}: reusing {len(layouts)} chains from {args.reuse}; today's error scores "
                + ", ".join("n/a" if np.isnan(x) else f"{x:.3f}" for x in scores))
        else:
            if len(chains) < args.layouts:
                raise RuntimeError(f"only {len(chains)} usable {n}-qubit chains on {name}")
            top = int(args.layout_quantile * (len(chains) - 1))            # pathological outlier chains excluded
            pick = np.linspace(0, top, args.layouts).astype(int)
            layouts = [list(chains[i][1]) for i in pick]
            scores = [float(chains[i][0]) for i in pick]
            log(f"N={N}: {len(chains)} usable {n}-qubit chains; using {args.layouts} with error scores "
                f"{scores[0]:.3f} ... {scores[-1]:.3f}")
        # hypothesis sets, drawn in the original order (H0, H1@4dB, H1@8dB), so with the default --sets a given seed
        # reproduces the data of earlier sessions
        SET_SNR = {"H0": (0, False), "H1@4dB": (4, True), "H1@8dB": (8, True)}
        sets = {k: draw_returns(s, args.trials, *SET_SNR[k], rng) for k in SET_SNR if k in args.sets}
        circ, meta = [], []
        if args.loading == "rank1":     # template unloaded at Schmidt rank 1 (fewer gates); data still loaded exactly
            data_circ = lambda r: approx_overlap_circuit(r, s, chi_r=None, chi_s=1)
            s1 = truncated_vector(s, 1)
            # calibration: load the rank-1 template with a generic StatePreparation (as for data) and unload it at rank 1;
            # ideal P(0) = 1 and the gate count matches the data circuits (a rank-1 load + unload would cancel to ~nothing)
            cal_circ = lambda: approx_overlap_circuit(s1, s, chi_r=None, chi_s=1)
            log(f"N={N}: rank-1 template loading (Schmidt-truncated template, exact data loading)")
        else:
            data_circ = lambda r: overlap_circuit(r, s)
            cal_circ = lambda: overlap_circuit(s, s)
        for k, R in sets.items():
            for i in range(args.trials):
                l = int(rng.integers(len(layouts))); circ.append((data_circ(R[i]), l)); meta.append((k, i, l))
        for l in range(len(layouts)):
            for j in range(args.n_cal):
                circ.append((cal_circ(), l)); meta.append(("CAL", j, l))
        # second calibration point: a random return orthogonal to the (loaded) template, ideal P(0) = 0, so the
        # measured P(0) is the chain's noise floor directly (it need not equal (1 - f)/N, e.g. under T1 decay to |0>)
        t_cal = truncated_vector(s, 1) if args.loading == "rank1" else s
        for l in range(len(layouts)):
            for j in range(args.n_cal0):
                w = rng.normal(size=N) + 1j * rng.normal(size=N)
                w = w - (np.vdot(t_cal, w) / np.vdot(t_cal, t_cal)) * t_cal
                circ.append((data_circ(w), l)); meta.append(("CAL0", j, l))
        # optional calibration at known overlaps T0: r = sqrt(T0) e^{i phi} t + sqrt(1 - T0) w_perp, ideal
        # P(0) = T0, so slope, intercept and residual variance can be fitted per chain on circuits like the data ones
        for gi, Tk in enumerate(args.cal_grid):
            th = t_cal / np.linalg.norm(t_cal)
            for l in range(len(layouts)):
                for j in range(args.n_calt):
                    w = rng.normal(size=N) + 1j * rng.normal(size=N)
                    w = w - np.vdot(th, w) * th; w /= np.linalg.norm(w)
                    r = np.sqrt(Tk) * np.exp(1j * rng.uniform(0, 2 * np.pi)) * th + np.sqrt(1 - Tk) * w
                    circ.append((data_circ(r), l)); meta.append(("CALT", gi * args.n_calt + j, l))
        if not args.no_shuffle:         # data and calibration circuits interleaved, so that drift within a job is not confounded
            order = rng.permutation(len(circ))
            circ = [circ[i] for i in order]; meta = [meta[i] for i in order]
        if args.routing == "chain":
            pms = [chain_pass_manager(backend, lay, args.seed) for lay in layouts]
        else:
            pms = [generate_preset_pass_manager(optimization_level=3, backend=backend, initial_layout=lay,
                                                seed_transpiler=args.seed).run for lay in layouts]
        isa, t_tr = [], time.time()
        for j, (c, l) in enumerate(circ, 1):
            isa.append(pms[l](c))
            if j % 25 == 0 or j == len(circ):
                rate = j / (time.time() - t_tr)
                log(f"  N={N}: transpiled {j}/{len(circ)} ({100 * j / len(circ):.0f}%), "
                    f"ETA {fmt_dt((len(circ) - j) / rate)}")
        bname = f"N{N}"
        isa_all[bname] = isa
        used_qubits |= {q for lay in layouts for q in lay}
        maps = [mthree.utils.final_measurement_mapping(c) for c in isa]   # clbit -> measured physical qubit
        used_qubits |= {int(q) for m in maps for q in m.values()}         # calibration of the qubits actually measured
        maps_arr = np.array([[m[i] for i in range(n)] for m in maps])
        np.savez(sess_dir / f"{bname}_inputs.npz", meta=np.array(meta, dtype=object), s=s, meas_map=maps_arr,
                 **{f"R_{k}": v for k, v in sets.items()})
        batches.append(dict(name=bname, N=N, layouts=layouts, layout_scores=scores, sets=list(sets),
                            n_circuits=len(isa), ecr_mean=float(np.mean([two_qubit_count(c) for c in isa]))))
        log(f"{bname}: {len(isa)} circuits ready, mean two-qubit gates {batches[-1]['ecr_mean']:.1f}")

    step(3, TOTAL, "submit to the QPU")
    backend_report(backend)
    jobs = {}
    if args.fake:
        sampler = SamplerV2(mode=backend)
        for b in batches:
            jobs[b["name"]] = sampler.run(isa_all[b["name"]], shots=args.shots)
    else:
        with Batch(backend=backend) as batch:
            sampler = SamplerV2(mode=batch)
            sampler.options.max_execution_time = args.max_exec_seconds   # hard cap on QPU time per job
            log(f"QPU time cap per job: {args.max_exec_seconds}s (IBM stops a job that exceeds it)")
            for b in batches:
                jobs[b["name"]] = sampler.run(isa_all[b["name"]], shots=args.shots)
    for b in batches:
        b["job_id"] = jobs[b["name"]].job_id()
        log(f"submitted {b['name']}: job {b['job_id']} ({b['n_circuits']} circuits)")
    info = dict(backend=name, account=(None if args.fake else account_for(backend_name, args.account)),
                fake=bool(args.fake), device=device_summary(backend), tag=args.tag, submitted=stamp, shots=args.shots,
                seed=args.seed, batches=batches, loading=args.loading, template=args.template, routing=args.routing,
                    shuffled=not args.no_shuffle, cal_grid=list(args.cal_grid), n_calt=args.n_calt, calibration_snapshot=snapshot(backend, used_qubits),
                used_qubits=sorted(int(q) for q in used_qubits))
    json.dump(info, open(sess_dir / "session.json", "w"), indent=2, default=str)
    log("job IDs saved to session.json (also visible at https://quantum.cloud.ibm.com)")

    step(4, TOTAL, "live-calibration noise-model prediction (local, runs while the QPU works)")
    sim = AerSimulator.from_backend(backend)
    for b in batches:
        n = int(np.log2(b["N"])); t_b = time.time()
        log(f"simulating {b['name']} ({b['n_circuits']} circuits) ...")
        res = SamplerV2(mode=sim).run(isa_all[b["name"]], shots=args.shots).result()
        p_live = np.array([p.data.meas.get_counts().get("0" * n, 0) / args.shots for p in res])
        np.save(sess_dir / f"{b['name']}_P_live_model.npy", p_live)
        log(f"{b['name']} noise-model prediction saved ({fmt_dt(time.time() - t_b)})")

    step(5, TOTAL, "wait for the QPU jobs")
    if args.no_wait:
        log("--no-wait given: stopping here; results are collected later with  python hw_campaign.py collect")
        return
    log(f"polling every {args.poll}s; Ctrl+C is safe (jobs keep running); results can be collected later with `collect`")
    final = wait_for_jobs(jobs, args.poll)
    if any(v != "DONE" for v in final.values()):
        log(f"some jobs did not finish successfully: {final}. Check https://quantum.cloud.ibm.com")

    if args.readout == "job":
        step(6, TOTAL, "M3 readout calibration job (fresh, right after the data)")
        if not calibrate_m3(backend, info["used_qubits"], args.shots, sess_dir):
            log("the data jobs are unaffected; `python hw_campaign.py collect` can be run once the connection is restored")
            return
    else:
        step(6, TOTAL, f"readout calibration: --readout {args.readout} (no QPU job)")

    step(7, TOTAL, "collect results")
    collect_session(sess_dir, service=service, jobs=jobs, backend=backend, readout=args.readout)
    log(f"ALL DONE in {fmt_dt(time.time() - T0)}. The session {sess_dir.name} is analysed by hw_analysis.py.")


def calibrate_m3(backend, qubits, shots, sess_dir):
    import mthree
    t_m = time.time()
    log(f"M3 calibration on {len(qubits)} qubits ({shots} shots; this is a short QPU job, may queue) ...")
    def run():
        mit = mthree.M3Mitigation(backend)
        mit.cals_from_system(sorted(qubits), shots=shots)
        mit.cals_to_file(str(sess_dir / "m3_cals.json"))
    try:
        with_retry(run, "M3 calibration")
    except Exception as e:
        if not is_network_error(e):
            raise
        log(f"M3 calibration failed: lost connection to IBM ({type(e).__name__})")
        return False
    log(f"M3 calibration saved ({fmt_dt(time.time() - t_m)})")
    return True


# ----------------------------------------------------------------------------- collect / status
def collect_session(sess_dir, service, jobs=None, backend=None, skip_m3=False, readout="snapshot"):
    import mthree
    readout = "skip" if skip_m3 else readout
    info = json.load(open(sess_dir / "session.json"))
    be = backend if backend is not None else service.backend(info["backend"])
    for b in info["batches"]:
        out = sess_dir / f"{b['name']}_data.npz"
        if out.exists():
            log(f"{sess_dir.name} {b['name']}: already collected")
            continue
        job = jobs[b["name"]] if jobs else service.job(b["job_id"])
        status = job_status(job)
        log(f"{sess_dir.name} {b['name']}: job {b['job_id']} status {status}")
        if status != "DONE":
            continue
        if readout == "skip":
            log("--readout skip: saving raw counts only (no readout correction for this batch)")
        elif readout == "job" and not (sess_dir / "m3_cals.json").exists():
            log("no M3 calibration in this session yet (waiting was interrupted): calibrating now; note it is "
                "later than the data")
            if not calibrate_m3(be, info.get("used_qubits") or sorted({q for bb in info["batches"] for lay in bb["layouts"] for q in lay}),
                                info["shots"], sess_dir):
                log(f"{sess_dir.name}: skipped; `collect` can be re-run once the connection is restored")
                return
        log(f"downloading {b['name']} results ...")
        res = with_retry(job.result, f"download {b['name']}")
        n = int(np.log2(b["N"]))
        counts = [p.data.meas.get_counts() for p in res]
        p_raw = np.array([c.get("0" * n, 0) / sum(c.values()) for c in counts])
        inp = np.load(sess_dir / f"{b['name']}_inputs.npz", allow_pickle=True)
        cal = {} if readout == "skip" else record_execution(sess_dir, b, job, be, {int(q) for row in inp["meas_map"] for q in row})
        m3, mit = {}, None
        if readout != "skip" and (sess_dir / "m3_cals.json").exists():       # measured by an M3 job in this session
            mit = mthree.M3Mitigation(be)
            mit.cals_from_file(str(sess_dir / "m3_cals.json"))
        elif readout == "snapshot" and cal.get("qubits"):
            mit = m3_from_snapshot(be, cal["qubits"])
            log(f"{b['name']}: M3 correction from IBM's reported readout errors at execution time")
        elif readout != "skip":
            log(f"{b['name']}: no readout calibration available, raw counts only")
        if cal:
            cal["readout_correction"] = ("m3_job" if (sess_dir / "m3_cals.json").exists() and readout != "skip"
                                         else "m3_from_reported_errors" if mit is not None else "none")
            json.dump(cal, open(sess_dir / f"{b['name']}_calibration.json", "w"), indent=1, default=str)
        if mit is not None:
            p_m3 = []
            for c, row in zip(counts, inp["meas_map"]):
                mapping = {i: int(q) for i, q in enumerate(row)}        # clbit -> measured physical qubit
                p_m3.append(mit.apply_correction(c, mapping).get("0" * n, 0.0))
            m3 = {"P_M3": np.array(p_m3)}
        live = sess_dir / f"{b['name']}_P_live_model.npy"
        extra = {"P_live_model": np.load(live)} if live.exists() else {}
        np.savez(out, P_raw=p_raw, **m3, meta=inp["meta"], s=inp["s"],
                 **{k: inp[k] for k in inp.files if k.startswith("R_")}, **extra)
        cal = [p for p, m in zip(p_raw, inp["meta"]) if m[0] == "CAL"]
        f_mean = (np.mean(cal) - 1 / b["N"]) / (1 - 1 / b["N"])
        log(f"saved {out.name}: {len(counts)} circuits, mean calibrated fidelity (raw) f = {f_mean:.3f}")


def get_service(info):
    from qiskit_ibm_runtime import QiskitRuntimeService
    return connect(info.get("account") or account_for(info["backend"]))[0]


def collect(args):
    sessions = sorted(CAMP.glob("*/session.json"))
    if not sessions:
        log(f"no sessions found under {CAMP}")
        return
    for sess in sessions:
        info = json.load(open(sess))
        if all((sess.parent / f"{b['name']}_data.npz").exists() for b in info["batches"]):
            log(f"{sess.parent.name}: complete")
            continue
        if info.get("fake"):
            log(f"{sess.parent.name}: local dry run, nothing to collect")
            continue
        collect_session(sess.parent, get_service(info), skip_m3=getattr(args, "skip_m3", False), readout=args.readout)


def snapshot_sessions(args):
    """Backfill <batch>_calibration.json (execution times + device calibration when each job ran) for collected
    sessions. Reads IBM's job metrics and calibration history only; sends no job."""
    for sess in sorted(CAMP.glob("*/session.json")):
        info = json.load(open(sess))
        if info.get("fake"):
            continue
        service = be = None
        for b in info["batches"]:
            if (sess.parent / f"{b['name']}_calibration.json").exists() or not (sess.parent / f"{b['name']}_inputs.npz").exists():
                continue
            service = service or get_service(info)
            be = be or service.backend(info["backend"])
            inp = np.load(sess.parent / f"{b['name']}_inputs.npz", allow_pickle=True)
            record_execution(sess.parent, b, service.job(b["job_id"]), be, {int(q) for row in inp["meas_map"] for q in row})
        if service is None:
            log(f"{sess.parent.name}: nothing to add")


def status(args):
    sessions = sorted(CAMP.glob("*/session.json"))
    if not sessions:
        log(f"no sessions found under {CAMP}")
        return
    for sess in sessions:
        info = json.load(open(sess))
        service = None
        for b in info["batches"]:
            done = (sess.parent / f"{b['name']}_data.npz").exists()
            if done:
                log(f"{sess.parent.name} {b['name']}: collected")
                continue
            if info.get("fake") or info["backend"].startswith("fake"):
                log(f"{sess.parent.name} {b['name']}: local dry run, not collected")
                continue
            service = service or get_service(info)
            try:
                st = job_status(service.job(b["job_id"]))
            except Exception as e:
                st = f"unavailable ({type(e).__name__})"
            log(f"{sess.parent.name} {b['name']}: job {b['job_id']} -> {st}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["devices", "submit", "collect", "status", "snapshot"],
                    help="snapshot: for collected sessions, download (no QPU job) when each job ran and the device "
                         "calibration valid at that time, into <batch>_calibration.json")
    ap.add_argument("--backend", nargs="+", default=["ibm_rensselaer"],
                    help="one or more backend names (see `devices`); run one after another")
    ap.add_argument("--account", default=None, help="saved account name; default: chosen from ACCOUNTS by backend")
    ap.add_argument("--fake", action="store_true", help="local dry run on the backend's digital twin (no QPU use)")
    ap.add_argument("--max-exec-seconds", dest="max_exec_seconds", type=int, default=900,
                    help="QPU-time cap per job (seconds); IBM stops a job that exceeds it")
    ap.add_argument("--tag", default="run")
    ap.add_argument("--N", type=int, nargs="+", default=[8, 16])
    ap.add_argument("--layouts", type=int, default=8)
    ap.add_argument("--reuse", default=None, help="reuse the qubit chains of an earlier session of the same backend "
                    "(folder name or tag, e.g. day2) instead of picking new ones")
    ap.add_argument("--layout-quantile", dest="layout_quantile", type=float, default=0.9,
                    help="choose chains from the best up to this quantile of error score")
    ap.add_argument("--trials", type=int, default=40)
    ap.add_argument("--sets", nargs="+", choices=["H0", "H1@4dB", "H1@8dB"], default=["H0", "H1@4dB", "H1@8dB"],
                    help="hypothesis sets to draw, --trials each (default all three); '--sets H0' runs null trials only, "
                         "e.g. to measure low false-alarm rates directly")
    ap.add_argument("--loading", choices=["exact", "rank1"], default="exact",
                    help="template loading: exact StatePreparation, or Schmidt rank 1 (fewer two-qubit gates)")
    ap.add_argument("--n-cal", dest="n_cal", type=int, default=8)
    ap.add_argument("--cal-grid", dest="cal_grid", type=float, nargs="*", default=[],
                    help="known-overlap calibration points T0 (e.g. 0.25 0.5 0.75); ideal P0 = T0")
    ap.add_argument("--n-calt", dest="n_calt", type=int, default=2, help="circuits per chain per --cal-grid point")
    ap.add_argument("--no-shuffle", dest="no_shuffle", action="store_true",
                    help="submit in block order (all H0, H1@4dB, H1@8dB, then calibration) instead of a random interleaving")
    ap.add_argument("--n-cal0", dest="n_cal0", type=int, default=4,
                    help="orthogonal calibration circuits per chain (ideal P0 = 0): measure the noise floor")
    ap.add_argument("--shots", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=None, help="data seed; default: a fresh one per session")
    ap.add_argument("--template", choices=["2d", "1d"], default="2d",
                    help="2d: sheathed-cylinder backscatter from the VIE solver (default); 1d: transmission-only model")
    ap.add_argument("--routing", choices=["chain", "free"], default="chain",
                    help="chain: every gate on the requested linear chain (checked); free: unconstrained routing (Campaign 1)")
    ap.add_argument("--poll", type=int, default=30, help="seconds between status lines while waiting")
    ap.add_argument("--readout", choices=["snapshot", "job", "skip"], default="snapshot",
                    help="readout correction. snapshot (default): no QPU job; at collect, download the device "
                         "calibration valid when each job ran (IBM recalibrates every few hours) and build the M3 "
                         "correction from its reported assignment errors. job: a dedicated M3 calibration job on the "
                         "QPU after the data. skip: raw counts only. The reported analyses use raw counts with in-run "
                         "calibration circuits, so that this choice does not affect them")
    ap.add_argument("--skip-m3", dest="skip_m3", action="store_true", help="same as --readout skip")
    ap.add_argument("--no-wait", dest="no_wait", action="store_true", help="submit and exit; collect later")
    a = ap.parse_args()
    {"devices": devices, "submit": submit, "collect": collect, "status": status, "snapshot": snapshot_sessions}[a.action](a)
