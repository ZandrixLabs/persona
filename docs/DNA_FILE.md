# What is a .dna file?

A `.dna` file is one personal assistant's identity in a single file.
It carries the traits that make that assistant yours, its encrypted
memory/profile, and optionally a LoRA adapter. The file is signed by
your owner key and encrypted so that only the matching private key
can open it.

If you want the byte-level details, read `docs/FORMAT.md` after this
page. For the trait genome, see `docs/GENOME.md`.

## What is inside

The file is a ZIP archive with exactly three stored (uncompressed)
entries:

- `genesis.dsse.json` records who owns the DNA: the DNA id, the
  owner's public signing and encryption keys, a created-at timestamp,
  and two placeholders that are null in 0.1.0 (recovery key and
  issuer countersignature). It is signed by the owner key.
- `manifest.dsse.json` records what this generation contains: the
  generation number, a link to the previous generation's manifest,
  the hash of the genesis file, hashes of the files in this bundle,
  the base-model fingerprint, and the adapter and genome status. It
  is signed by the same owner key.
- `payload.enc` holds the actual contents: the memory/profile store,
  the genome (or a marker saying there is none), and an optional
  adapter or a labelled stub. This entry is encrypted.

Every new save is a new generation that points at the hash of the
previous manifest, forming a hash chain.

## What signing protects

Signing proves that the genesis and manifest records were made by
the owner key and have not been changed. It covers the DNA id, the
owner's public keys, the file hashes, the base-model fingerprint,
the generation chain, and the adapter and genome statuses.

During loading, the signatures and hashes are checked before anything
is decrypted. The loader compares the owner public key in the signed
genesis against the key you present, checks every file hash against
the manifest, and checks that the manifest and payload agree about
the adapter and genome status. A tampered, wrong-owner, or
base-mismatched bundle is refused as a whole. There is no partial
load.

## What encryption protects

Encryption protects the contents of `payload.enc`: your memory and
profile, the genome values, and any adapter bytes. Anyone can copy
or inspect the outer ZIP structure and the signed metadata, but the
payload cannot be read without the owner's private encryption key.

The implementation uses Ed25519 for the genesis and manifest
signatures, and X25519 key agreement with ChaCha20-Poly1305 for the
payload. Each save uses a fresh random file key, wrapped to the
owner's X25519 public key. Private keys are never stored in the
`.dna` file; they live in the owner key file outside the bundle.

## If the owner key is lost

In 0.1.0 there is no recovery key, no owner-key rotation, and no
ownership transfer. The genesis record has a recovery-key field, but
it is null in v0 and the loader rejects any other value. Losing the
owner private key means losing the DNA. That is the cost of strict
owner binding, and we state it plainly rather than ship a soft
fallback.

## What the format does not claim

- Copying a `.dna` file cannot be prevented. A copy is unusable
  without the owner private key, but it still exists as a file.
- A stolen owner private key is owner-equivalent. The format cannot
  tell you apart from an attacker who holds it.
- A modified loader can ignore every check described here. The claim
  is only about what our loader refuses.
- Rollback and fork detection depends on the caller keeping the trust
  store. A fresh or lost trust store accepts the first generation it
  sees, even an old one, and passing no trust store disables those
  checks entirely. The bundle alone cannot prove it is the newest
  generation.
- The format does not encrypt the genesis or manifest metadata. It
  encrypts the payload and authenticates the metadata with signatures.
- Nothing here has seen real user data; 0.1.0 is synthetic-only.

## Privacy limits

The genome core is trained on trait targets and feedback ratings,
not on examples. There is therefore no example set for a membership
inference attack against the core to be about. That removes that
surface by construction, but it is not a measured privacy claim:
trait values still come from the user's signals and can reveal
preferences, which is why the genome stays inside the encrypted,
owner-bound payload.

The optional LoRA adapter is different. It is trained on style
examples, and the latest synthetic membership-inference screening
measured AUC 0.908 against a gate of 0.55. That is a fail. We make
no privacy claim for the adapter, and the gate stays in place for
any adapter we ship.
