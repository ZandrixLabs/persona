"""The .dna bundle: signed, encrypted, owner-bound, fail-closed.

Layout (ZIP container, stored entries):

    assistant.dna
    ├── genesis.dsse.json   owner keys + dna_id, signed by the owner key
    ├── manifest.dsse.json  file hashes, base fingerprint, generation
    │                       chain, signed by the same owner key
    └── payload.enc         profile + memory (+ adapter placeholder in
                            v0), encrypted to the owner's X25519 key

Verification order matters and is deliberate: container safety, genesis
signature, manifest signature against the genesis key, owner match,
generation chain, per-file hashes, no unlisted files, base fingerprint
against the caller's allow-list, then decrypt. Nothing is decrypted
before the signatures and hashes check out, and any failure refuses the
whole bundle with a specific category. There is no partial load.

Honest limits, same as the research report: copying the file cannot be
prevented, encryption makes a copy unusable without the private key; a
modified loader can ignore these checks; a stolen private key is
owner-equivalent.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import uuid
import zipfile
from dataclasses import dataclass
from datetime import datetime, timezone

import fastjsonschema
from cryptography.exceptions import InvalidSignature, InvalidTag
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey
from cryptography.hazmat.primitives.ciphers.aead import ChaCha20Poly1305
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

from .errors import (
    BaseMismatchError,
    ForkError,
    InvalidBundleError,
    MissingKeyError,
    OwnerMismatchError,
    RollbackError,
    TamperedError,
)
from .keys import OwnerKeys, ed25519_public_from_b64, x25519_public_from_b64
from .genome import GENOME_ABSENT, GENOME_STATUS, Genome, GenomeError
from .memory import MemoryStore

FORMAT_VERSION = 0
PAYLOAD_TYPE = "application/vnd.zandrix.persona+json"
GENESIS_NAME = "genesis.dsse.json"
MANIFEST_NAME = "manifest.dsse.json"
PAYLOAD_NAME = "payload.enc"
KNOWN_FILES = {GENESIS_NAME, MANIFEST_NAME, PAYLOAD_NAME}
MAX_BUNDLE_BYTES = 150 * 1024 * 1024
# DSSE envelopes are small JSON. Capping them separately means a hostile
# container is rejected from its central directory, before any entry is
# read, let alone decompressed or signature-checked.
MAX_ENVELOPE_BYTES = 64 * 1024
# Adapter statuses this loader understands. An unknown status refuses
# rather than loading an adapter whose meaning we cannot check.
KNOWN_ADAPTER_STATUSES = {"stub-not-trained", "trained-synthetic-lora-v0",
                          "trained-realbase-lora-v0"}
# Same idea for the genome section. Bundles written before the genome
# existed carry no genome_status at all; those load with genome=None.
# A bundle that does declare a status must match its payload exactly.
KNOWN_GENOME_STATUSES = {GENOME_ABSENT, GENOME_STATUS}

# Strict shapes for the signed records and the decrypted payload,
# checked after signature verification (genesis/manifest) and after
# decryption (payload). The hand-written checks below verify meaning
# (owner match, hash chain, status agreement); these schemas verify
# types first, so e.g. generation=true or files as a list refuses
# instead of slipping past isinstance checks (bool is an int).
# fastjsonschema (BSD-3-Clause, no runtime dependencies) compiles
# these fixed schemas; bundle contents never supply a schema.
# genome_status/genome are allowed but not interpreted here so this
# loader does not reject bundles from the genome work (PR #6); that
# branch owns validating the genome section itself.
_HEX64 = {"type": "string", "pattern": "^[0-9a-f]{64}$"}
GENESIS_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "required": ["format_version", "dna_id", "owner", "transfer",
                 "recovery_key", "issuer_countersignature", "created_at"],
    "properties": {
        "format_version": {"type": "integer", "const": FORMAT_VERSION},
        "dna_id": {"type": "string", "minLength": 1},
        "owner": {
            "type": "object", "additionalProperties": False,
            "required": ["ed25519", "x25519"],
            "properties": {
                "ed25519": {"type": "string", "minLength": 1},
                "x25519": {"type": "string", "minLength": 1},
            },
        },
        "transfer": {"const": "none"},
        "recovery_key": {"type": "null"},
        "issuer_countersignature": {"type": "null"},
        "created_at": {"type": "string", "minLength": 1},
    },
}
MANIFEST_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "required": ["format_version", "dna_id", "generation",
                 "prev_manifest_sha256", "genesis_sha256",
                 "base_fingerprint", "adapter_status", "files",
                 "created_at"],
    "properties": {
        "format_version": {"type": "integer", "const": FORMAT_VERSION},
        "dna_id": {"type": "string", "minLength": 1},
        "generation": {"type": "integer", "minimum": 0},
        "prev_manifest_sha256": {"anyOf": [_HEX64, {"type": "null"}]},
        "genesis_sha256": _HEX64,
        "base_fingerprint": {"type": "string", "minLength": 1},
        "adapter_status": {"enum": sorted(KNOWN_ADAPTER_STATUSES)},
        "genome_status": {"enum": ["absent", "genome-v1"]},
        "files": {
            "type": "object", "additionalProperties": False,
            "required": [GENESIS_NAME, PAYLOAD_NAME],
            "properties": {GENESIS_NAME: _HEX64, PAYLOAD_NAME: _HEX64},
        },
        "created_at": {"type": "string", "minLength": 1},
    },
}
PAYLOAD_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "required": ["memory", "adapter_status", "adapter_b64"],
    "properties": {
        "memory": {"type": "object"},
        "adapter_status": {"enum": sorted(KNOWN_ADAPTER_STATUSES)},
        "adapter_b64": {"type": "string"},
        "genome_status": {"enum": ["absent", "genome-v1"]},
        "genome": {"type": ["object", "null"]},
    },
}
_validate_genesis = fastjsonschema.compile(GENESIS_SCHEMA)
_validate_manifest = fastjsonschema.compile(MANIFEST_SCHEMA)
_validate_payload = fastjsonschema.compile(PAYLOAD_SCHEMA)


def _check_schema(validator, data, what):
    try:
        validator(data)
    except fastjsonschema.JsonSchemaException as exc:
        raise InvalidBundleError(f"{what}: invalid shape: {exc}") from exc


def _b64(raw: bytes) -> str:
    return base64.b64encode(raw).decode("ascii")


def _unb64(text: str) -> bytes:
    return base64.b64decode(text.encode("ascii"), validate=True)


def _canonical(obj: dict) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _pae(payload_type: str, payload: bytes) -> bytes:
    """DSSE pre-auth encoding."""
    return (
        b"DSSEv1 "
        + str(len(payload_type)).encode()
        + b" "
        + payload_type.encode()
        + b" "
        + str(len(payload)).encode()
        + b" "
        + payload
    )


def _dsse_sign(payload_obj: dict, keys: OwnerKeys) -> bytes:
    payload = _canonical(payload_obj)
    signature = keys.signing.sign(_pae(PAYLOAD_TYPE, payload))
    envelope = {
        "payloadType": PAYLOAD_TYPE,
        "payload": _b64(payload),
        "signatures": [{"keyid": "", "sig": _b64(signature)}],
    }
    return _canonical(envelope)


def _dsse_verify(raw: bytes, public_key: Ed25519PublicKey, what: str) -> dict:
    try:
        envelope = json.loads(raw.decode("utf-8"))
        if envelope.get("payloadType") != PAYLOAD_TYPE:
            raise TamperedError(f"{what}: unexpected payload type")
        payload = _unb64(envelope["payload"])
        signatures = envelope["signatures"]
        if len(signatures) != 1:
            raise TamperedError(f"{what}: expected exactly one signature")
        signature = _unb64(signatures[0]["sig"])
    except TamperedError:
        raise
    except Exception as exc:
        raise InvalidBundleError(f"{what}: malformed envelope") from exc
    try:
        public_key.verify(signature, _pae(PAYLOAD_TYPE, payload))
    except InvalidSignature as exc:
        raise TamperedError(f"{what}: signature does not verify") from exc
    try:
        return json.loads(payload.decode("utf-8"))
    except Exception as exc:
        raise InvalidBundleError(f"{what}: payload is not JSON") from exc


def base_fingerprint(architecture: str, config: dict, tokenizer_hash: str,
                     tensor_schema_hash: str) -> str:
    """Fingerprint of the base model an adapter was trained against.

    A model name or path is not a check. The fingerprint covers the
    architecture, config, tokenizer and tensor schema, and the loader
    only accepts fingerprints on its allow-list.
    """
    material = _canonical({
        "architecture": architecture,
        "config": config,
        "tokenizer_sha256": tokenizer_hash,
        "tensor_schema_sha256": tensor_schema_hash,
    })
    return hashlib.sha256(material).hexdigest()


def _encrypt_payload(plaintext: bytes, owner_x25519_b64: str) -> bytes:
    file_key = os.urandom(32)
    ephemeral = X25519PrivateKey.generate()
    shared = ephemeral.exchange(x25519_public_from_b64(owner_x25519_b64))
    wrap_key = HKDF(
        algorithm=hashes.SHA256(), length=32, salt=None,
        info=b"persona-dna-v0-file-key-wrap",
    ).derive(shared)
    wrap_nonce = os.urandom(12)
    wrapped = ChaCha20Poly1305(wrap_key).encrypt(wrap_nonce, file_key, None)
    payload_nonce = os.urandom(12)
    ciphertext = ChaCha20Poly1305(file_key).encrypt(payload_nonce, plaintext, None)
    header = {
        "format": "persona-payload-v0",
        "ephemeral_x25519": _b64(ephemeral.public_key().public_bytes_raw()),
        "wrap_nonce": _b64(wrap_nonce),
        "wrapped_file_key": _b64(wrapped),
        "payload_nonce": _b64(payload_nonce),
    }
    return _canonical(header) + b"\n" + ciphertext


def _decrypt_payload(raw: bytes, owner_encryption: X25519PrivateKey) -> bytes:
    try:
        header_line, ciphertext = raw.split(b"\n", 1)
        header = json.loads(header_line.decode("utf-8"))
        if header.get("format") != "persona-payload-v0":
            raise InvalidBundleError("payload: unknown format")
        ephemeral_public = x25519_public_from_b64(header["ephemeral_x25519"])
        shared = owner_encryption.exchange(ephemeral_public)
        wrap_key = HKDF(
            algorithm=hashes.SHA256(), length=32, salt=None,
            info=b"persona-dna-v0-file-key-wrap",
        ).derive(shared)
        file_key = ChaCha20Poly1305(wrap_key).decrypt(
            _unb64(header["wrap_nonce"]), _unb64(header["wrapped_file_key"]), None
        )
        return ChaCha20Poly1305(file_key).decrypt(
            _unb64(header["payload_nonce"]), ciphertext, None
        )
    except InvalidBundleError:
        raise
    except InvalidTag as exc:
        # Wrong key and tampered ciphertext look the same here, which is
        # the point of authenticated encryption. The owner check earlier
        # in verification is what separates the two cases for callers.
        raise TamperedError("payload: decryption failed") from exc
    except Exception as exc:
        raise InvalidBundleError("payload: malformed") from exc


@dataclass
class LoadedDna:
    dna_id: str
    generation: int
    manifest_hash: str
    base_fingerprint: str
    memory: MemoryStore
    adapter_status: str
    adapter_bytes: bytes
    genome: Genome | None = None


def create_bundle(
    path: str,
    keys: OwnerKeys,
    memory: MemoryStore,
    base_fp: str,
    adapter_bytes: bytes = b"",
    adapter_status: str = "stub-not-trained",
    genome: Genome | None = None,
    dna_id: str | None = None,
    generation: int = 0,
    prev_manifest_hash: str | None = None,
    genesis_created_at: str | None = None,
) -> str:
    """Create a .dna bundle. Returns the manifest hash for chaining.

    Generation 0 is genesis. Later generations must reuse the same
    dna_id and owner keys and point at the previous manifest hash; the
    loader checks the chain against its trust store.
    """
    # Refuse to create a bundle our own loader would reject.
    if adapter_status not in KNOWN_ADAPTER_STATUSES:
        raise ValueError(f"unknown adapter_status: {adapter_status!r}")
    if adapter_status == "stub-not-trained" and adapter_bytes:
        raise ValueError("stub adapter_status with adapter bytes present")
    if adapter_status != "stub-not-trained" and not adapter_bytes:
        raise ValueError("trained adapter_status with no adapter bytes")
    if genome is not None and not isinstance(genome, Genome):
        raise ValueError("genome must be a persona.genome.Genome or None")
    genome_status = GENOME_STATUS if genome is not None else GENOME_ABSENT
    dna_id = dna_id or uuid.uuid4().hex
    created = genesis_created_at or datetime.now(timezone.utc).isoformat()
    genesis = {
        "format_version": FORMAT_VERSION,
        "dna_id": dna_id,
        "owner": keys.public_dict(),
        "transfer": "none",
        "recovery_key": None,
        "issuer_countersignature": None,
        "created_at": created,
    }
    payload_obj = {
        "memory": memory.to_dict(),
        "genome_status": genome_status,
        "genome": genome.to_dict() if genome is not None else None,
        "adapter_status": adapter_status,
        "adapter_b64": _b64(adapter_bytes),
    }
    payload_enc = _encrypt_payload(_canonical(payload_obj), keys.public_dict()["x25519"])
    genesis_raw = _dsse_sign(genesis, keys)
    manifest = {
        "format_version": FORMAT_VERSION,
        "dna_id": dna_id,
        "generation": generation,
        "prev_manifest_sha256": prev_manifest_hash,
        "genesis_sha256": hashlib.sha256(genesis_raw).hexdigest(),
        "base_fingerprint": base_fp,
        "adapter_status": adapter_status,
        "genome_status": genome_status,
        "files": {
            GENESIS_NAME: hashlib.sha256(genesis_raw).hexdigest(),
            PAYLOAD_NAME: hashlib.sha256(payload_enc).hexdigest(),
        },
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    manifest_raw = _dsse_sign(manifest, keys)
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED) as zf:
        zf.writestr(GENESIS_NAME, genesis_raw)
        zf.writestr(MANIFEST_NAME, manifest_raw)
        zf.writestr(PAYLOAD_NAME, payload_enc)
    return hashlib.sha256(manifest_raw).hexdigest()


def _read_container(path: str) -> dict[str, bytes]:
    """Read the three container entries, rejecting hostile containers
    from the central directory before reading any entry bytes.

    The v0 format stores entries uncompressed, so a compressed entry is
    not a bundle we produced and refuses outright. That closes the
    zip-bomb path entirely: nothing is ever decompressed, so there is
    no decompression step an attacker can blow up before the signature
    checks run. Declared uncompressed sizes are also capped per entry
    and in total, and each entry is then read with a hard byte cap in
    case a header understates its real size.
    """
    if os.path.getsize(path) > MAX_BUNDLE_BYTES:
        raise InvalidBundleError("bundle exceeds the 150 MB limit")
    caps = {
        GENESIS_NAME: MAX_ENVELOPE_BYTES,
        MANIFEST_NAME: MAX_ENVELOPE_BYTES,
        PAYLOAD_NAME: MAX_BUNDLE_BYTES,
    }
    try:
        with zipfile.ZipFile(path) as zf:
            infos = zf.infolist()
            names = [info.filename for info in infos]
            if len(names) != len(set(names)):
                raise InvalidBundleError("duplicate entries in bundle")
            for name in names:
                if name.startswith("/") or ".." in name.split("/"):
                    raise InvalidBundleError(f"unsafe entry name: {name}")
            unknown = set(names) - KNOWN_FILES
            if unknown:
                raise TamperedError(f"unlisted files in bundle: {sorted(unknown)}")
            missing = KNOWN_FILES - set(names)
            if missing:
                raise InvalidBundleError(f"missing files in bundle: {sorted(missing)}")
            total_declared = 0
            for info in infos:
                if info.compress_type != zipfile.ZIP_STORED:
                    raise InvalidBundleError(
                        f"entry {info.filename} is compressed; "
                        "v0 bundles store entries uncompressed"
                    )
                if info.flag_bits & 0x1:
                    raise InvalidBundleError(
                        f"entry {info.filename} is zip-encrypted"
                    )
                if info.file_size > caps[info.filename]:
                    raise InvalidBundleError(
                        f"entry {info.filename} declares {info.file_size} "
                        f"bytes, over its {caps[info.filename]} byte limit"
                    )
                total_declared += info.file_size
            if total_declared > MAX_BUNDLE_BYTES:
                raise InvalidBundleError("bundle contents exceed the 150 MB limit")
            files: dict[str, bytes] = {}
            for info in infos:
                cap = caps[info.filename]
                chunks = []
                read = 0
                with zf.open(info) as entry:
                    while True:
                        chunk = entry.read(min(1024 * 1024, cap + 1 - read))
                        if not chunk:
                            break
                        read += len(chunk)
                        if read > cap:
                            raise InvalidBundleError(
                                f"entry {info.filename} exceeds its "
                                f"{cap} byte limit"
                            )
                        chunks.append(chunk)
                files[info.filename] = b"".join(chunks)
            return files
    except (InvalidBundleError, TamperedError):
        raise
    except Exception as exc:
        raise InvalidBundleError("not a readable .dna container") from exc


def verify_and_load(
    path: str,
    keys: OwnerKeys | None,
    allowed_base_fingerprints: set[str],
    trust_store: dict | None = None,
) -> LoadedDna:
    """Verify a bundle end to end and decrypt it. Fail closed.

    trust_store, when given, is a dict the caller persists between loads:
    {dna_id: {"generation": int, "manifest_sha256": str}}. A lower
    generation than recorded is a rollback; the same generation with a
    different manifest hash is a fork. Both refuse.

    Persisting that dict is the caller's job, and rollback/fork
    protection is only as good as that persistence: write it back
    atomically (temp file + rename, owner-only permissions) after every
    successful load, keep it across restarts and bundle copies, and
    never reset it on request from the bundle itself. A fresh or lost
    trust store accepts the first generation it sees, including an old
    one — that is the documented v0 limit, not a silent guarantee.
    Passing no trust store at all disables rollback/fork checks.
    """
    if keys is None:
        raise MissingKeyError("owner private key is required to load a .dna")
    files = _read_container(path)

    # Genesis first: it defines who the owner is. Its signature is checked
    # against the key inside it, which proves the record is self-consistent
    # and unmodified; the owner match below ties it to the key we hold.
    try:
        genesis_envelope = json.loads(files[GENESIS_NAME].decode("utf-8"))
        genesis_payload = json.loads(_unb64(genesis_envelope["payload"]).decode("utf-8"))
        genesis_owner = genesis_payload["owner"]
    except Exception as exc:
        raise InvalidBundleError("genesis: malformed") from exc
    owner_public = ed25519_public_from_b64(genesis_owner["ed25519"])
    genesis = _dsse_verify(files[GENESIS_NAME], owner_public, "genesis")
    _check_schema(_validate_genesis, genesis, "genesis")
    if genesis.get("format_version") != FORMAT_VERSION or \
            isinstance(genesis.get("format_version"), bool):
        raise InvalidBundleError(
            f"genesis format_version {genesis.get('format_version')!r} "
            f"is not supported (this loader reads v{FORMAT_VERSION})"
        )
    if genesis.get("transfer") != "none":
        raise OwnerMismatchError("genesis does not declare no-transfer")

    manifest = _dsse_verify(files[MANIFEST_NAME], owner_public, "manifest")
    _check_schema(_validate_manifest, manifest, "manifest")
    if manifest.get("format_version") != FORMAT_VERSION or \
            isinstance(manifest.get("format_version"), bool):
        raise InvalidBundleError(
            f"manifest format_version {manifest.get('format_version')!r} "
            f"is not supported (this loader reads v{FORMAT_VERSION})"
        )
    if manifest.get("adapter_status") not in KNOWN_ADAPTER_STATUSES:
        raise TamperedError(
            f"manifest adapter_status {manifest.get('adapter_status')!r} "
            "is not a status this loader understands"
        )

    # Absent means a pre-genome bundle; present must be a known status.
    manifest_genome_status = manifest.get("genome_status", GENOME_ABSENT)
    if manifest_genome_status not in KNOWN_GENOME_STATUSES:
        raise TamperedError(
            f"manifest genome_status {manifest_genome_status!r} "
            "is not a status this loader understands"
        )

    if manifest.get("dna_id") != genesis.get("dna_id"):
        raise TamperedError("manifest dna_id does not match genesis")
    if manifest.get("genesis_sha256") != hashlib.sha256(files[GENESIS_NAME]).hexdigest():
        raise TamperedError("manifest does not point at this genesis")
    for name, expected in manifest.get("files", {}).items():
        if name not in files:
            raise TamperedError(f"manifest lists missing file {name}")
        if hashlib.sha256(files[name]).hexdigest() != expected:
            raise TamperedError(f"hash mismatch for {name}")
    if set(manifest.get("files", {})) != {GENESIS_NAME, PAYLOAD_NAME}:
        raise TamperedError("manifest file list is not the v0 set")

    if keys.public_dict() != genesis_owner:
        raise OwnerMismatchError(
            "this DNA belongs to a different owner key and cannot be transferred"
        )

    if manifest.get("base_fingerprint") not in allowed_base_fingerprints:
        raise BaseMismatchError(
            "base model fingerprint is not on the allow-list for this DNA"
        )

    manifest_hash = hashlib.sha256(files[MANIFEST_NAME]).hexdigest()
    generation = manifest.get("generation")
    if not isinstance(generation, int) or generation < 0:
        raise InvalidBundleError("manifest generation is invalid")
    if generation == 0 and manifest.get("prev_manifest_sha256") is not None:
        raise TamperedError("generation 0 must not point at a previous manifest")
    if generation > 0 and not manifest.get("prev_manifest_sha256"):
        raise TamperedError("later generations must chain to the previous manifest")
    if trust_store is not None:
        seen = trust_store.get(genesis["dna_id"])
        if seen is not None:
            if generation < seen["generation"]:
                raise RollbackError("bundle generation is older than the last one seen")
            if generation == seen["generation"] and manifest_hash != seen["manifest_sha256"]:
                raise ForkError("same generation, different manifest: forked DNA")
            if generation == seen["generation"] + 1 and \
                    manifest.get("prev_manifest_sha256") != seen["manifest_sha256"]:
                raise ForkError("generation does not chain to the last manifest seen")

    plaintext = _decrypt_payload(files[PAYLOAD_NAME], keys.encryption)
    try:
        payload_obj = json.loads(plaintext.decode("utf-8"))
        _check_schema(_validate_payload, payload_obj, "payload")
        memory = MemoryStore.from_dict(payload_obj["memory"])
        adapter_bytes = _unb64(payload_obj.get("adapter_b64", ""))
    except Exception as exc:
        raise InvalidBundleError("payload contents are malformed") from exc

    # The signed manifest and the encrypted payload both carry the
    # adapter status; they must agree, and the status must match what
    # adapter bytes are actually present. Otherwise a bundle could
    # claim "stub" in the signed record while smuggling trained
    # weights in the payload, or claim "trained" over an empty slot.
    if payload_obj.get("adapter_status") != manifest["adapter_status"]:
        raise TamperedError(
            "payload adapter_status does not match the signed manifest"
        )
    if manifest["adapter_status"] == "stub-not-trained" and adapter_bytes:
        raise TamperedError("stub adapter_status but adapter bytes are present")
    if manifest["adapter_status"] != "stub-not-trained" and not adapter_bytes:
        raise TamperedError("trained adapter_status but no adapter bytes present")

    # Genome section, same discipline as the adapter: the signed
    # manifest and the encrypted payload must agree, and a declared
    # genome must parse strictly (known genes, in bounds) or the
    # whole bundle refuses. Pre-genome bundles have neither field
    # and load with genome=None.
    payload_genome_status = payload_obj.get("genome_status", GENOME_ABSENT)
    if payload_genome_status != manifest_genome_status:
        raise TamperedError(
            "payload genome_status does not match the signed manifest"
        )
    genome = None
    if manifest_genome_status == GENOME_ABSENT:
        if payload_obj.get("genome") is not None:
            raise TamperedError(
                "genome_status is absent but a genome section is present"
            )
    else:
        try:
            genome = Genome.from_dict(payload_obj.get("genome"))
        except GenomeError as exc:
            raise InvalidBundleError(
                f"genome section is invalid: {exc}") from exc

    if trust_store is not None:
        trust_store[genesis["dna_id"]] = {
            "generation": generation,
            "manifest_sha256": manifest_hash,
        }
    return LoadedDna(
        dna_id=genesis["dna_id"],
        generation=generation,
        manifest_hash=manifest_hash,
        base_fingerprint=manifest["base_fingerprint"],
        memory=memory,
        adapter_status=payload_obj.get("adapter_status", "unknown"),
        adapter_bytes=adapter_bytes,
        genome=genome,
    )


# Load/save names for the DNA as a whole. verify_and_load stays the
# implementation; these exist so genome-era callers read naturally.
save_dna = create_bundle
load_dna = verify_and_load
