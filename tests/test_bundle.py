import json
import os
import zipfile

import pytest

from persona.bundle import base_fingerprint, create_bundle, verify_and_load
from persona.errors import (
    BaseMismatchError,
    ForkError,
    MissingKeyError,
    OwnerMismatchError,
    RollbackError,
    TamperedError,
    TierBlockedError,
)
from persona.harness import OTHER_BASE, SYNTHETIC_BASE, run_harness
from persona.keys import OwnerKeys
from persona.memory import MemoryStore, scan_tier0
from persona.synthetic import synthetic_memory


@pytest.fixture()
def owner():
    return OwnerKeys.generate()


@pytest.fixture()
def bundle(tmp_path, owner):
    path = str(tmp_path / "synthetic.dna")
    create_bundle(path, owner, synthetic_memory(), SYNTHETIC_BASE)
    return path


def rewrite(source, dest, mutate):
    with zipfile.ZipFile(source) as zin:
        entries = {name: zin.read(name) for name in zin.namelist()}
    mutate(entries)
    with zipfile.ZipFile(dest, "w", compression=zipfile.ZIP_STORED) as zout:
        for name, data in entries.items():
            zout.writestr(name, data)
    return dest


def test_roundtrip(bundle, owner):
    loaded = verify_and_load(bundle, owner, {SYNTHETIC_BASE})
    assert loaded.generation == 0
    assert loaded.adapter_status == "stub-not-trained"
    assert len(loaded.memory.entries) == 6
    assert loaded.memory.profile["assistant_name"] == "Pico"


def test_tampered_payload_refused(bundle, owner, tmp_path):
    def flip(entries):
        data = bytearray(entries["payload.enc"])
        data[-1] ^= 0xFF
        entries["payload.enc"] = bytes(data)

    bad = rewrite(bundle, str(tmp_path / "bad.dna"), flip)
    with pytest.raises(TamperedError):
        verify_and_load(bad, owner, {SYNTHETIC_BASE})


def test_tampered_manifest_refused(bundle, owner, tmp_path):
    def flip(entries):
        data = bytearray(entries["manifest.dsse.json"])
        data[len(data) // 2] ^= 0xFF
        entries["manifest.dsse.json"] = bytes(data)

    bad = rewrite(bundle, str(tmp_path / "bad.dna"), flip)
    with pytest.raises((TamperedError, Exception)):
        verify_and_load(bad, owner, {SYNTHETIC_BASE})


def test_unlisted_file_refused(bundle, owner, tmp_path):
    bad = rewrite(bundle, str(tmp_path / "bad.dna"),
                  lambda e: e.update({"extra.txt": b"hello"}))
    with pytest.raises(TamperedError):
        verify_and_load(bad, owner, {SYNTHETIC_BASE})


def test_owner_change_refused(bundle):
    with pytest.raises(OwnerMismatchError):
        verify_and_load(bundle, OwnerKeys.generate(), {SYNTHETIC_BASE})


def test_missing_key_refused(bundle):
    with pytest.raises(MissingKeyError):
        verify_and_load(bundle, None, {SYNTHETIC_BASE})


def test_base_mismatch_refused(bundle, owner):
    with pytest.raises(BaseMismatchError):
        verify_and_load(bundle, owner, {OTHER_BASE})
    with pytest.raises(BaseMismatchError):
        verify_and_load(bundle, owner, set())


def test_no_plaintext_in_bundle(bundle):
    raw = open(bundle, "rb").read()
    for needle in (b"ultraviolet teal", b"Bramble", b"Waffles", b"Synthetic User One"):
        assert needle not in raw


def test_generation_chain_rollback_and_fork(tmp_path, owner):
    gen0 = str(tmp_path / "gen0.dna")
    hash0 = create_bundle(gen0, owner, synthetic_memory(), SYNTHETIC_BASE)
    loaded0 = verify_and_load(gen0, owner, {SYNTHETIC_BASE})

    gen1 = str(tmp_path / "gen1.dna")
    hash1 = create_bundle(
        gen1, owner, synthetic_memory(), SYNTHETIC_BASE,
        dna_id=loaded0.dna_id, generation=1, prev_manifest_hash=hash0,
    )
    trust = {loaded0.dna_id: {"generation": 0, "manifest_sha256": hash0}}
    loaded1 = verify_and_load(gen1, owner, {SYNTHETIC_BASE}, trust_store=trust)
    assert loaded1.generation == 1

    # Rolling back to generation 0 after seeing generation 1 refuses.
    with pytest.raises(RollbackError):
        verify_and_load(gen0, owner, {SYNTHETIC_BASE}, trust_store=trust)

    # A different generation-1 bundle (fork) refuses against the same store.
    fork = str(tmp_path / "fork.dna")
    other = synthetic_memory()
    other.add("The synthetic user also collects brass compasses.")
    create_bundle(
        fork, owner, other, SYNTHETIC_BASE,
        dna_id=loaded0.dna_id, generation=1, prev_manifest_hash=hash0,
    )
    with pytest.raises(ForkError):
        verify_and_load(fork, owner, {SYNTHETIC_BASE}, trust_store=trust)
    assert hash1 != hash0


def test_tier0_scanner_blocks_secrets():
    store = MemoryStore()
    for text in (
        "my password: hunter2example",
        "api_key = abcdef123456",
        "card 4111 1111 1111 1111 on file",
        "-----BEGIN PRIVATE KEY-----",
    ):
        with pytest.raises(TierBlockedError):
            store.add(text)
    assert scan_tier0("The synthetic user likes tea.") == []


def test_memory_delete_and_export():
    store = synthetic_memory()
    entry = store.entries[0]
    assert store.delete(entry.id)
    assert not store.search("favourite colour ultraviolet")
    exported = store.export_readable()
    assert "Pico" in exported
    assert "ultraviolet" not in exported


def test_key_file_roundtrip_and_permissions(tmp_path, owner):
    path = str(tmp_path / "owner.keys.json")
    owner.save(path)
    assert oct(os.stat(path).st_mode)[-3:] == "600"
    assert OwnerKeys.load(path).public_dict() == owner.public_dict()
    assert "private" in open(path).read()  # it is the owner's own key file


def test_base_fingerprint_is_content_based():
    a = base_fingerprint("arch", {"layers": 2}, "0" * 64, "1" * 64)
    b = base_fingerprint("arch", {"layers": 3}, "0" * 64, "1" * 64)
    assert a != b
    assert a == base_fingerprint("arch", {"layers": 2}, "0" * 64, "1" * 64)


def test_harness_all_nine_pass_on_synthetic_loop(tmp_path):
    # Training/style run for real on a tiny synthetic base now. Without
    # numpy they report "stub" instead of a fake pass; either way no
    # gate may fail, and the caveats stay in the detail lines.
    results = run_harness(str(tmp_path))
    by_name = {r["test"]: r for r in results}
    assert len(results) == 9
    for gate in ("tamper_refusal", "owner_change_refusal",
                 "base_mismatch_refusal", "privacy_no_plaintext_leaks",
                 "size_and_load_budget", "fact_recall_memory", "deletion"):
        assert by_name[gate]["status"] == "pass", by_name[gate]
    for gate in ("training_budget", "style_match"):
        assert by_name[gate]["status"] in ("pass", "stub"), by_name[gate]
        assert "unmeasured" in by_name[gate]["detail"]
    assert not [r for r in results if r["status"] == "fail"]


# --- security review: container, key file, versions ---

def test_zip_bomb_refused_before_decompression(bundle, owner, tmp_path):
    # A deflated entry that expands to ~200 MB of zeros compresses to
    # almost nothing. The loader must refuse it from the central
    # directory (compressed entries are not v0 bundles), not after
    # expanding it in memory ahead of the signature checks.
    bomb = str(tmp_path / "bomb.dna")
    with zipfile.ZipFile(bundle) as zin:
        entries = {name: zin.read(name) for name in zin.namelist()}
    with zipfile.ZipFile(bomb, "w", compression=zipfile.ZIP_DEFLATED) as zout:
        for name, data in entries.items():
            if name == "payload.enc":
                data = b"\x00" * (200 * 1024 * 1024)
            zout.writestr(name, data)
    assert os.path.getsize(bomb) < 5 * 1024 * 1024  # small on disk
    from persona.errors import InvalidBundleError
    with pytest.raises(InvalidBundleError):
        verify_and_load(bomb, owner, {SYNTHETIC_BASE})


def test_oversized_envelope_declared_size_refused(bundle, owner, tmp_path):
    # Stored (so no compression issue) but the genesis entry declares
    # far more than the 64 KiB envelope cap: refused before reading.
    def pad(entries):
        entries["genesis.dsse.json"] = entries["genesis.dsse.json"] + b" " * (128 * 1024)

    bad = rewrite(bundle, str(tmp_path / "bad.dna"), pad)
    from persona.errors import InvalidBundleError
    with pytest.raises(InvalidBundleError):
        verify_and_load(bad, owner, {SYNTHETIC_BASE})


def test_key_save_tightens_preexisting_permissions(tmp_path, owner):
    path = str(tmp_path / "owner.keys.json")
    with open(path, "w") as fh:
        fh.write("old contents, world readable\n")
    os.chmod(path, 0o644)
    owner.save(path)
    assert oct(os.stat(path).st_mode)[-3:] == "600"
    assert OwnerKeys.load(path).public_dict() == owner.public_dict()


def test_key_save_refuses_symlink(tmp_path, owner):
    target = tmp_path / "elsewhere.txt"
    target.write_text("do not overwrite\n")
    link = str(tmp_path / "owner.keys.json")
    os.symlink(target, link)
    with pytest.raises(OSError):
        owner.save(link)
    assert target.read_text() == "do not overwrite\n"


def test_unsupported_format_version_refused(tmp_path, owner, monkeypatch):
    import persona.bundle as bundle_mod
    path = str(tmp_path / "future.dna")
    with monkeypatch.context() as m:
        m.setattr(bundle_mod, "FORMAT_VERSION", 99)
        create_bundle(path, owner, synthetic_memory(), SYNTHETIC_BASE)
    from persona.errors import InvalidBundleError
    with pytest.raises(InvalidBundleError):
        verify_and_load(path, owner, {SYNTHETIC_BASE})


def _resign_with_payload_status(bundle, owner, dest, payload_status,
                                adapter_bytes=b""):
    """Rebuild a bundle whose encrypted payload claims a different
    adapter_status than the signed manifest, with valid signatures and
    hashes, so only the cross-check can catch it."""
    import base64
    import hashlib

    import persona.bundle as b

    with zipfile.ZipFile(bundle) as zin:
        entries = {name: zin.read(name) for name in zin.namelist()}
    manifest_env = json.loads(entries["manifest.dsse.json"])
    manifest = json.loads(base64.b64decode(manifest_env["payload"]))
    payload_obj = {
        "memory": synthetic_memory().to_dict(),
        "adapter_status": payload_status,
        "adapter_b64": base64.b64encode(adapter_bytes).decode(),
    }
    payload_enc = b._encrypt_payload(
        b._canonical(payload_obj), owner.public_dict()["x25519"])
    manifest["files"]["payload.enc"] = hashlib.sha256(payload_enc).hexdigest()
    entries["payload.enc"] = payload_enc
    entries["manifest.dsse.json"] = b._dsse_sign(manifest, owner)
    with zipfile.ZipFile(dest, "w", compression=zipfile.ZIP_STORED) as zout:
        for name, data in entries.items():
            zout.writestr(name, data)
    return dest


def test_adapter_status_mismatch_refused(bundle, owner, tmp_path):
    # Manifest says stub-not-trained; payload claims trained (with
    # bytes). Signatures and hashes are all valid.
    bad = _resign_with_payload_status(
        bundle, owner, str(tmp_path / "bad.dna"),
        "trained-synthetic-lora-v0", adapter_bytes=b"smuggled-weights")
    with pytest.raises(TamperedError):
        verify_and_load(bad, owner, {SYNTHETIC_BASE})


def test_stub_status_with_adapter_bytes_refused(bundle, owner, tmp_path):
    bad = _resign_with_payload_status(
        bundle, owner, str(tmp_path / "bad.dna"),
        "stub-not-trained", adapter_bytes=b"smuggled-weights")
    with pytest.raises(TamperedError):
        verify_and_load(bad, owner, {SYNTHETIC_BASE})


def test_create_bundle_refuses_inconsistent_adapter_status(tmp_path, owner):
    with pytest.raises(ValueError):
        create_bundle(str(tmp_path / "x.dna"), owner, synthetic_memory(),
                      SYNTHETIC_BASE, adapter_bytes=b"weights",
                      adapter_status="stub-not-trained")
    with pytest.raises(ValueError):
        create_bundle(str(tmp_path / "x.dna"), owner, synthetic_memory(),
                      SYNTHETIC_BASE, adapter_status="trained-whatever")
