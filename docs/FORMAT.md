# .dna format v0

New to the format? Start with `docs/DNA_FILE.md` for a plain-language
overview.

As implemented in `persona/bundle.py`, shipping with 0.1.0
This
describes the prototype, not
a frozen spec; the format freezes after the training step proves the
adapter fits the size budget.

## Container

ZIP with stored (uncompressed) entries, exactly three files. Unlisted
files, duplicates, absolute paths and `..` entries refuse the bundle.
Compressed or zip-encrypted entries also refuse, and they refuse from
the central directory, before any entry bytes are read: the loader
never decompresses anything, so a zip bomb has no decompression step
to blow up ahead of the signature checks. Declared entry sizes are
capped there too (64 KiB per DSSE envelope, 150 MB total), and each
entry is read under the same cap in case a header understates it.

| File | Contents |
|---|---|
| `genesis.dsse.json` | DSSE envelope: dna_id, owner Ed25519 + X25519 public keys, `transfer: "none"`, recovery key (null in v0), issuer countersignature (null in v0), created-at. Signed by the owner Ed25519 key. |
| `manifest.dsse.json` | DSSE envelope: dna_id, generation, previous manifest SHA-256 (null at generation 0), genesis SHA-256, base-model fingerprint, adapter status, genome status, SHA-256 of genesis and payload. Signed by the same owner key. |
| `payload.enc` | One JSON header line, then ChaCha20-Poly1305 ciphertext of the payload JSON (memory/profile, genome section + genome status, adapter status, adapter bytes base64 — a trained synthetic LoRA adapter (npz of A/B matrices) in the current prototype; a labelled stub when training has not run). |

DSSE payload type is `application/vnd.zandrix.persona+json`; signatures
use the standard DSSE pre-auth encoding over the canonical JSON payload.

## Encryption

Per-generation random 32-byte file key. The file key is wrapped with a
key derived (HKDF-SHA256) from an ephemeral X25519 exchange with the
owner's X25519 public key, age-style. The header carries the ephemeral
public key and both nonces. Private keys are never in the bundle.

## Generations and trust

Generation N points at the SHA-256 of generation N−1's manifest and at
the genesis hash. The loader keeps a trust store of the highest
generation seen per dna_id: a lower generation is a rollback, the same
generation with a different manifest hash is a fork, and a next
generation that does not chain to the recorded manifest is also a fork.
All three refuse.

The trust store is a plain dict the caller owns and must persist:
`{dna_id: {"generation": int, "manifest_sha256": str}}`, updated in
place after every successful load. Callers have to write it back
atomically (temp file plus rename, owner-only permissions), keep it
across restarts, and never reset it because a bundle asked. This is
the honest limit of the design: a lost or fresh trust store accepts
the first generation it sees, including an old one, and passing no
trust store disables rollback/fork checks entirely. The bundle alone
cannot prove it is the newest generation; only the caller's persisted
record can.

## Verification order

Container safety and the 150 MB cap (stored entries only, size caps
from the central directory, nothing decompressed), genesis signature,
genesis `format_version`, manifest signature against the genesis owner
key, manifest `format_version` and a known `adapter_status`, dna_id and
hash cross-checks, owner-key match against the key presented, base
fingerprint against the caller's allow-list, generation chain against
the trust store, then decrypt. After decrypt, the payload's
`adapter_status` must match the signed manifest, a stub status must
carry no adapter bytes, and a trained status must carry some. The
genome section gets the same treatment: payload `genome_status` must
match the manifest, `absent` must carry no genome section, and
`genome-v1` must parse strictly (exactly the known genes, in bounds)
or the bundle refuses. Bundles written before the genome existed
carry no `genome_status` and load with no genome. Any failure refuses the whole bundle with a category:
`tampered`, `owner_mismatch`, `base_mismatch`, `missing_key`,
`rollback`, `fork`, `invalid_bundle`. Nothing decrypts before the
signatures and hashes pass.

## Base fingerprint

SHA-256 over canonical JSON of architecture, config, tokenizer hash and
tensor-schema hash. A model name or path is never the check.
