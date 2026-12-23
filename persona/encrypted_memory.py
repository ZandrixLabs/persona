"""Stage B spike: HKDF key hierarchy for the encrypted memory store.

Encrypted-memory spike, synthetic data only. The stage B design
(SQLCipher + HKDF) was approved with conditions; this spike tests the
HKDF half end to end and is honest about the half it cannot test:
there is no SQLCipher binding in this environment, so the store below
is stdlib sqlite3 holding per-entry AEAD ciphertext. That is NOT
SQLCipher and must not be described as it. What transfers to the
SQLCipher build is the key hierarchy and the loader contract; what
does not transfer is page-level encryption, and the spike report
says so.

Key hierarchy (all HKDF-SHA256, domain-separated info strings):

    owner master key (32 bytes, held by the owner, never stored)
      |- info "persona-stageb-v0/sqlcipher"  -> database key
      |    (handed to SQLCipher in the real build; unused here
      |     except to prove derivation separation)
      |- info "persona-stageb-v0/entry"      -> entry wrapping key
      |- info "persona-stageb-v0/index"      -> blind index key
           (HMAC-SHA256 over normalised keywords, so keyword search
            never needs plaintext keywords on disk)

Salt: a random 16-byte per-store salt, stored in the clear in the
store header. It is not a secret; it stops the same master key from
deriving the same subkeys across stores. Re-keying rotates the salt
and re-encrypts every entry; the old master key then opens nothing.

Entry encryption: ChaCha20Poly1305, random 12-byte nonce per entry,
associated data binds ciphertext to entry id + kind, so swapping
ciphertexts between rows fails authentication. A header canary
(known plaintext encrypted under the entry key) lets open() fail
closed with a specific error on the wrong master key instead of
returning garbage or an empty store.

Loader contract: open() either returns a
store whose canary verifies, or raises. No partial load, no
plaintext fallback, no silent empty store on a bad key. Tier 0
scanner runs on ingest exactly as in memory.MemoryStore.
"""
from __future__ import annotations

import hashlib
import hmac
import os
import re
import sqlite3
import uuid

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.ciphers.aead import ChaCha20Poly1305
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

from .errors import DnaError
from .memory import assert_trainable_or_storable

MASTER_KEY_BYTES = 32
SALT_BYTES = 16
_INFO_SQLCIPHER = b"persona-stageb-v0/sqlcipher"
_INFO_ENTRY = b"persona-stageb-v0/entry"
_INFO_INDEX = b"persona-stageb-v0/index"
_CANARY_PLAINTEXT = b"persona-stageb-v0-canary"
_CANARY_AAD = b"persona-stageb-v0/header-canary"


class EncryptedStoreError(DnaError):
    """Wrong key, tampered store, or malformed header. Fail closed."""


def derive_subkeys(master_key: bytes, salt: bytes) -> dict[str, bytes]:
    """HKDF-SHA256 domain separation. Pure function, testable alone."""
    if len(master_key) != MASTER_KEY_BYTES:
        raise EncryptedStoreError(
            f"master key must be {MASTER_KEY_BYTES} bytes, "
            f"got {len(master_key)}")
    if len(salt) != SALT_BYTES:
        raise EncryptedStoreError(
            f"salt must be {SALT_BYTES} bytes, got {len(salt)}")
    out = {}
    for name, info in (("sqlcipher", _INFO_SQLCIPHER),
                       ("entry", _INFO_ENTRY),
                       ("index", _INFO_INDEX)):
        out[name] = HKDF(algorithm=hashes.SHA256(), length=32,
                         salt=salt, info=info).derive(master_key)
    return out


def _keywords(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) > 2}


class EncryptedMemoryStore:
    """sqlite3 file, AEAD-encrypted entries, blind keyword index."""

    def __init__(self, path: str, master_key: bytes,
                 create: bool = False):
        self.path = path
        exists = os.path.exists(path) and os.path.getsize(path) > 0
        if exists and create:
            raise EncryptedStoreError("store already exists; refusing "
                                      "to overwrite")
        if not exists and not create:
            raise EncryptedStoreError("store does not exist")
        self._conn = sqlite3.connect(path)
        try:
            if create:
                self._salt = os.urandom(SALT_BYTES)
                self._keys = derive_subkeys(master_key, self._salt)
                self._init_schema()
            else:
                row = self._conn.execute(
                    "SELECT value FROM header WHERE key='salt'").fetchone()
                if row is None:
                    raise EncryptedStoreError("store header missing salt")
                self._salt = bytes(row[0])
                self._keys = derive_subkeys(master_key, self._salt)
                self._verify_canary()
        except Exception:
            self._conn.close()
            raise

    # -- header / canary -------------------------------------------------
    def _init_schema(self) -> None:
        nonce = os.urandom(12)
        canary = ChaCha20Poly1305(self._keys["entry"]).encrypt(
            nonce, _CANARY_PLAINTEXT, _CANARY_AAD)
        with self._conn:
            self._conn.execute(
                "CREATE TABLE header (key TEXT PRIMARY KEY, value BLOB)")
            self._conn.execute(
                "CREATE TABLE entries (id TEXT PRIMARY KEY, kind TEXT, "
                "nonce BLOB, ciphertext BLOB)")
            self._conn.execute(
                "CREATE TABLE blind_index (token BLOB, entry_id TEXT)")
            self._conn.execute("INSERT INTO header VALUES ('salt', ?)",
                               (self._salt,))
            self._conn.execute("INSERT INTO header VALUES ('canary_nonce', ?)",
                               (nonce,))
            self._conn.execute("INSERT INTO header VALUES ('canary', ?)",
                               (canary,))
            self._conn.execute(
                "INSERT INTO header VALUES ('format', ?)",
                (b"persona-stageb-spike-v0",))

    def _verify_canary(self) -> None:
        rows = dict(self._conn.execute(
            "SELECT key, value FROM header").fetchall())
        if rows.get("format") != b"persona-stageb-spike-v0":
            raise EncryptedStoreError("unknown store format")
        try:
            plain = ChaCha20Poly1305(self._keys["entry"]).decrypt(
                bytes(rows["canary_nonce"]), bytes(rows["canary"]),
                _CANARY_AAD)
        except (InvalidTag, KeyError) as exc:
            raise EncryptedStoreError(
                "canary does not verify: wrong master key or "
                "tampered store") from exc
        if plain != _CANARY_PLAINTEXT:
            raise EncryptedStoreError("canary mismatch")

    # -- entries ----------------------------------------------------------
    def _aad(self, entry_id: str, kind: str) -> bytes:
        return f"persona-stageb-v0/entry/{entry_id}/{kind}".encode()

    def _token(self, word: str) -> bytes:
        return hmac.new(self._keys["index"], word.encode(),
                        hashlib.sha256).digest()

    def add(self, text: str, kind: str = "fact") -> str:
        assert_trainable_or_storable(text)
        entry_id = uuid.uuid4().hex
        nonce = os.urandom(12)
        ciphertext = ChaCha20Poly1305(self._keys["entry"]).encrypt(
            nonce, text.encode("utf-8"), self._aad(entry_id, kind))
        with self._conn:
            self._conn.execute(
                "INSERT INTO entries VALUES (?, ?, ?, ?)",
                (entry_id, kind, nonce, ciphertext))
            for word in _keywords(text):
                self._conn.execute(
                    "INSERT INTO blind_index VALUES (?, ?)",
                    (self._token(word), entry_id))
        return entry_id

    def get(self, entry_id: str) -> tuple[str, str]:
        row = self._conn.execute(
            "SELECT kind, nonce, ciphertext FROM entries WHERE id=?",
            (entry_id,)).fetchone()
        if row is None:
            raise EncryptedStoreError(f"no entry {entry_id}")
        kind, nonce, ciphertext = row
        try:
            plain = ChaCha20Poly1305(self._keys["entry"]).decrypt(
                bytes(nonce), bytes(ciphertext),
                self._aad(entry_id, kind))
        except InvalidTag as exc:
            raise EncryptedStoreError(
                f"entry {entry_id} fails authentication") from exc
        return kind, plain.decode("utf-8")

    def search(self, query: str, limit: int = 5) -> list[tuple[str, str]]:
        """Blind-index keyword search; plaintext never touches disk."""
        scores: dict[str, int] = {}
        for word in _keywords(query):
            for (entry_id,) in self._conn.execute(
                    "SELECT entry_id FROM blind_index WHERE token=?",
                    (self._token(word),)):
                scores[entry_id] = scores.get(entry_id, 0) + 1
        ranked = sorted(scores, key=lambda i: -scores[i])[:limit]
        return [self.get(i) for i in ranked]

    def delete(self, entry_id: str) -> bool:
        with self._conn:
            cur = self._conn.execute(
                "DELETE FROM entries WHERE id=?", (entry_id,))
            self._conn.execute(
                "DELETE FROM blind_index WHERE entry_id=?", (entry_id,))
        return cur.rowcount > 0

    def count(self) -> int:
        return self._conn.execute(
            "SELECT COUNT(*) FROM entries").fetchone()[0]

    def rekey(self, new_master_key: bytes) -> None:
        """Rotate master key + salt, re-encrypt everything atomically."""
        rows = self._conn.execute(
            "SELECT id, kind, nonce, ciphertext FROM entries").fetchall()
        plain = []
        for entry_id, kind, nonce, ciphertext in rows:
            try:
                text = ChaCha20Poly1305(self._keys["entry"]).decrypt(
                    bytes(nonce), bytes(ciphertext),
                    self._aad(entry_id, kind))
            except InvalidTag as exc:
                raise EncryptedStoreError(
                    "rekey aborted: entry fails authentication") from exc
            plain.append((entry_id, kind, text))
        new_salt = os.urandom(SALT_BYTES)
        new_keys = derive_subkeys(new_master_key, new_salt)
        nonce = os.urandom(12)
        canary = ChaCha20Poly1305(new_keys["entry"]).encrypt(
            nonce, _CANARY_PLAINTEXT, _CANARY_AAD)
        with self._conn:
            self._conn.execute(
                "UPDATE header SET value=? WHERE key='salt'", (new_salt,))
            self._conn.execute(
                "UPDATE header SET value=? WHERE key='canary_nonce'",
                (nonce,))
            self._conn.execute(
                "UPDATE header SET value=? WHERE key='canary'", (canary,))
            self._conn.execute("DELETE FROM blind_index")
            for entry_id, kind, text in plain:
                entry_nonce = os.urandom(12)
                ciphertext = ChaCha20Poly1305(new_keys["entry"]).encrypt(
                    entry_nonce, text, self._aad(entry_id, kind))
                self._conn.execute(
                    "UPDATE entries SET nonce=?, ciphertext=? WHERE id=?",
                    (entry_nonce, ciphertext, entry_id))
                for word in _keywords(text.decode("utf-8")):
                    token = hmac.new(new_keys["index"], word.encode(),
                                     hashlib.sha256).digest()
                    self._conn.execute(
                        "INSERT INTO blind_index VALUES (?, ?)",
                        (token, entry_id))
        self._salt, self._keys = new_salt, new_keys

    def close(self) -> None:
        self._conn.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
