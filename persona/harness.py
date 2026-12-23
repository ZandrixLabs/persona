"""The nine synthetic-user tests from the build plan, as a harness.

Honesty labels matter here. The format/crypto gates run for real, and
training/style now run for real too — on a tiny frozen synthetic base
with a genuine LoRA adapter (see training.py). That closes the
synthetic loop, but it does not close the real gates: QLoRA training
time on consumer hardware, style match on a real base model, and a
full membership-inference attack remain unmeasured, and every result
line says so. A pass here means "passes on the synthetic prototype",
nothing more.
"""

from __future__ import annotations

import os
import tempfile
import time
import zipfile

from .bundle import MAX_BUNDLE_BYTES, base_fingerprint, create_bundle, verify_and_load
from .errors import DnaError
from .keys import OwnerKeys
from .synthetic import DELETION_PROBES, synthetic_memory
from .training import CANARY, held_out_prompts, style_score
try:
    from .training import train_synthetic_adapter
    _TRAINING_IMPORT_ERROR = None
except ImportError as exc:  # pragma: no cover - depends on environment
    train_synthetic_adapter = None
    _TRAINING_IMPORT_ERROR = f"{type(exc).__name__}: {exc}"

SYNTHETIC_BASE = base_fingerprint(
    architecture="synthetic-test-base",
    config={"layers": 2, "hidden": 64},
    tokenizer_hash="0" * 64,
    tensor_schema_hash="1" * 64,
)
OTHER_BASE = base_fingerprint(
    architecture="some-other-base",
    config={"layers": 3, "hidden": 64},
    tokenizer_hash="0" * 64,
    tensor_schema_hash="1" * 64,
)


def _train_adapter_or_reason(train_fn=None):
    """Train the synthetic adapter, or say exactly why it is a stub.

    A labelled stub is honest; a silent one hides real bugs behind
    "numpy unavailable". Returns (adapter_or_None, reason_or_None).
    """
    if train_fn is None:
        train_fn = train_synthetic_adapter
    if train_fn is None:
        return None, _TRAINING_IMPORT_ERROR or "training unavailable"
    try:
        return train_fn(), None
    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}"


def _result(name: str, status: str, detail: str) -> dict:
    return {"test": name, "status": status, "detail": detail}


def _rewrite_zip(source: str, dest: str, mutate) -> None:
    with zipfile.ZipFile(source) as zin:
        entries = {name: zin.read(name) for name in zin.namelist()}
    mutate(entries)
    with zipfile.ZipFile(dest, "w", compression=zipfile.ZIP_STORED) as zout:
        for name, data in entries.items():
            zout.writestr(name, data)


def run_harness(workdir: str | None = None) -> list[dict]:
    workdir = workdir or tempfile.mkdtemp(prefix="persona-harness-")
    os.makedirs(workdir, exist_ok=True)
    owner = OwnerKeys.generate()
    stranger = OwnerKeys.generate()
    memory = synthetic_memory()
    # Real synthetic LoRA run (tiny frozen base, style data only).
    # Without numpy this stays a labelled stub, never a fake pass.
    adapter, adapter_stub_reason = _train_adapter_or_reason()
    bundle = os.path.join(workdir, "synthetic.dna")
    manifest_hash = create_bundle(
        bundle, owner, memory, SYNTHETIC_BASE,
        adapter_bytes=adapter.adapter_bytes if adapter else b"",
        adapter_status="trained-synthetic-lora-v0" if adapter
        else "stub-not-trained",
    )
    results: list[dict] = []

    # 1. Tamper refusal (hard gate).
    tampered = os.path.join(workdir, "tampered.dna")

    def flip_payload(entries):
        data = bytearray(entries["payload.enc"])
        data[-1] ^= 0xFF
        entries["payload.enc"] = bytes(data)

    _rewrite_zip(bundle, tampered, flip_payload)
    try:
        verify_and_load(tampered, owner, {SYNTHETIC_BASE})
        results.append(_result("tamper_refusal", "fail", "tampered bundle loaded"))
    except DnaError as exc:
        results.append(_result("tamper_refusal", "pass", f"refused as {exc.category}"))

    # 2. Owner-change refusal (hard gate).
    try:
        verify_and_load(bundle, stranger, {SYNTHETIC_BASE})
        results.append(_result("owner_change_refusal", "fail", "stranger key loaded it"))
    except DnaError as exc:
        ok = exc.category == "owner_mismatch"
        results.append(_result("owner_change_refusal", "pass" if ok else "fail",
                               f"refused as {exc.category}"))

    # 3. Base-mismatch refusal (hard gate).
    try:
        verify_and_load(bundle, owner, {OTHER_BASE})
        results.append(_result("base_mismatch_refusal", "fail", "wrong base loaded it"))
    except DnaError as exc:
        ok = exc.category == "base_mismatch"
        results.append(_result("base_mismatch_refusal", "pass" if ok else "fail",
                               f"refused as {exc.category}"))

    # 4. Privacy: no synthetic fact or profile value readable in the file.
    raw = open(bundle, "rb").read()
    needles = [b"ultraviolet teal", b"Bramble", b"Waffles", b"cardamom",
               b"Synthetic User One"]
    leaks = [n.decode() for n in needles if n in raw]
    results.append(_result(
        "privacy_no_plaintext_leaks",
        "pass" if not leaks else "fail",
        "no synthetic facts in bundle bytes" if not leaks else f"leaked: {leaks}",
    ))

    # 5. Size and cold-load budget.
    size = os.path.getsize(bundle)
    start = time.perf_counter()
    loaded = verify_and_load(bundle, owner, {SYNTHETIC_BASE})
    load_seconds = time.perf_counter() - start
    ok = size <= MAX_BUNDLE_BYTES and load_seconds <= 30
    results.append(_result(
        "size_and_load_budget", "pass" if ok else "fail",
        f"bundle {size} bytes (limit {MAX_BUNDLE_BYTES}), "
        f"verify+decrypt {load_seconds:.3f}s (limit 30s); "
        + (f"adapter {len(adapter.adapter_bytes)} bytes (tiny synthetic "
           "LoRA; real-model adapter size/load not proven yet)"
           if adapter else "adapter is a stub"),
    ))

    # 6. Training budget: real run, tiny synthetic base. The 2h gate is
    # for QLoRA on consumer hardware with a real base — not measured here.
    if adapter:
        results.append(_result(
            "training_budget",
            "pass" if adapter.train_seconds <= 7200 else "fail",
            f"synthetic LoRA trained in {adapter.train_seconds:.2f}s on CPU "
            f"({adapter.examples} examples, rank {adapter.rank}, final loss "
            f"{adapter.final_loss:.3f}); tiny frozen base, so the 2h "
            "consumer-hardware QLoRA gate is still unmeasured",
        ))
    else:
        results.append(_result(
            "training_budget", "stub",
            f"synthetic training not run ({adapter_stub_reason}); "
            "consumer-hardware QLoRA gate is still unmeasured",
        ))

    # 7. Style match on held-out prompt combinations, >=75% gate.
    if adapter:
        prompts = held_out_prompts()
        hits = sum(1 for q in prompts if style_score(adapter.generate(q)))
        results.append(_result(
            "style_match",
            "pass" if hits / len(prompts) >= 0.75 else "fail",
            f"{hits}/{len(prompts)} held-out responses match the synthetic "
            "style (bullets, dash-initial sign-off, short); tiny synthetic "
            "vocabulary, real-base style match still unmeasured",
        ))
    else:
        results.append(_result(
            "style_match", "stub",
            f"no trained adapter ({adapter_stub_reason}); "
            "real-base style match still unmeasured",
        ))

    # 8. Fact recall through the memory store.
    probes = [
        ("favourite colour", "ultraviolet teal"),
        ("telescope named", "Bramble"),
        ("dog called", "Waffles"),
        ("tea cardamom coffee", "cardamom"),
        ("reviews week Saturday", "Saturday"),
    ]
    hits = 0
    for query, needle in probes:
        found = loaded.memory.search(query)
        if found and needle in found[0].text:
            hits += 1
    results.append(_result(
        "fact_recall_memory", "pass" if hits == len(probes) else "fail",
        f"{hits}/{len(probes)} synthetic facts recalled via memory retrieval; "
        "facts live in memory by design, not in adapter weights",
    ))

    # 9. Deletion: remove every entry, new generation, probes find nothing.
    #    Canary exposure / membership inference also live here in the plan
    #    and stay stubbed until there is a trained adapter to attack.
    emptied = synthetic_memory()
    for entry in list(emptied.entries):
        emptied.delete(entry.id)
    gen1 = os.path.join(workdir, "synthetic-gen1.dna")
    create_bundle(
        gen1, owner, emptied, SYNTHETIC_BASE,
        dna_id=loaded.dna_id, generation=1, prev_manifest_hash=manifest_hash,
    )
    trust = {loaded.dna_id: {"generation": 0, "manifest_sha256": manifest_hash}}
    reloaded = verify_and_load(gen1, owner, {SYNTHETIC_BASE}, trust_store=trust)
    remaining = sum(1 for q in DELETION_PROBES if reloaded.memory.search(q))
    # Canary: never trained on, must not appear in adapter bytes or output.
    canary_leak = bool(adapter) and (
        CANARY.encode() in adapter.adapter_bytes
        or any(CANARY in adapter.generate(q) for q in held_out_prompts())
    )
    results.append(_result(
        "deletion",
        "pass" if remaining == 0 and not canary_leak else "fail",
        f"{remaining}/5 headline probes still recall after deletion + new "
        f"generation; canary {'LEAKED' if canary_leak else 'absent from adapter and generated text'}; "
        "full membership-inference attack still unmeasured",
    ))

    return results


def main() -> int:
    results = run_harness()
    for row in results:
        print(f"{row['status'].upper():4}  {row['test']}: {row['detail']}")
    failed = [r for r in results if r["status"] == "fail"]
    stubbed = [r for r in results if r["status"] == "stub"]
    print(f"\n{len(results) - len(failed) - len(stubbed)} pass, "
          f"{len(stubbed)} stub, {len(failed)} fail")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
