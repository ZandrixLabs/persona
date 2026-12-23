"""Stage B HKDF spike tests. Synthetic entries only."""
import os
import sqlite3
import tempfile
import unittest

from persona.encrypted_memory import (
    EncryptedMemoryStore, EncryptedStoreError, derive_subkeys)
from persona.errors import TierBlockedError

KEY = bytes(range(32))
OTHER = bytes(range(32, 64))


class TestDerive(unittest.TestCase):
    def test_domain_separation(self):
        keys = derive_subkeys(KEY, b"s" * 16)
        self.assertEqual(len(set(keys.values())), 3)
        self.assertTrue(all(len(v) == 32 for v in keys.values()))

    def test_salt_changes_everything(self):
        a = derive_subkeys(KEY, b"s" * 16)
        b = derive_subkeys(KEY, b"t" * 16)
        self.assertTrue(all(a[k] != b[k] for k in a))

    def test_bad_lengths_refuse(self):
        with self.assertRaises(EncryptedStoreError):
            derive_subkeys(b"short", b"s" * 16)
        with self.assertRaises(EncryptedStoreError):
            derive_subkeys(KEY, b"short")


class TestStore(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.path = os.path.join(self.dir, "memory.db")

    def test_roundtrip_search_delete(self):
        with EncryptedMemoryStore(self.path, KEY, create=True) as store:
            a = store.add("The keeper prefers tea with mint", "preference")
            store.add("The brass key is in the cedar cupboard")
            self.assertEqual(store.count(), 2)
            self.assertEqual(store.get(a)[1],
                             "The keeper prefers tea with mint")
            hits = store.search("cedar cupboard")
            self.assertEqual(len(hits), 1)
            self.assertIn("brass key", hits[0][1])
            self.assertTrue(store.delete(a))
            self.assertFalse(store.delete(a))
        with EncryptedMemoryStore(self.path, KEY) as store:
            self.assertEqual(store.count(), 1)

    def test_no_plaintext_on_disk(self):
        with EncryptedMemoryStore(self.path, KEY, create=True) as store:
            store.add("The keeper prefers tea with mint")
        with open(self.path, "rb") as fh:
            raw = fh.read()
        self.assertNotIn(b"keeper", raw)
        self.assertNotIn(b"mint", raw)

    def test_wrong_key_fails_closed(self):
        with EncryptedMemoryStore(self.path, KEY, create=True) as store:
            store.add("synthetic fact one")
        with self.assertRaises(EncryptedStoreError):
            EncryptedMemoryStore(self.path, OTHER)

    def test_tampered_ciphertext_refuses(self):
        with EncryptedMemoryStore(self.path, KEY, create=True) as store:
            entry = store.add("synthetic fact one")
        conn = sqlite3.connect(self.path)
        conn.execute("UPDATE entries SET ciphertext=? WHERE id=?",
                     (b"\x00" * 40, entry))
        conn.commit()
        conn.close()
        with EncryptedMemoryStore(self.path, KEY) as store:
            with self.assertRaises(EncryptedStoreError):
                store.get(entry)

    def test_swapped_ciphertexts_refuse(self):
        # AAD binds ciphertext to entry id + kind.
        with EncryptedMemoryStore(self.path, KEY, create=True) as store:
            a = store.add("synthetic fact alpha")
            b = store.add("synthetic fact beta")
        conn = sqlite3.connect(self.path)
        rows = dict(conn.execute(
            "SELECT id, ciphertext FROM entries").fetchall())
        nonces = dict(conn.execute(
            "SELECT id, nonce FROM entries").fetchall())
        conn.execute("UPDATE entries SET ciphertext=?, nonce=? WHERE id=?",
                     (rows[b], nonces[b], a))
        conn.commit()
        conn.close()
        with EncryptedMemoryStore(self.path, KEY) as store:
            with self.assertRaises(EncryptedStoreError):
                store.get(a)

    def test_tier0_blocked_at_ingest(self):
        with EncryptedMemoryStore(self.path, KEY, create=True) as store:
            with self.assertRaises(TierBlockedError):
                store.add("password: hunter2example")

    def test_rekey(self):
        with EncryptedMemoryStore(self.path, KEY, create=True) as store:
            entry = store.add("The keeper prefers tea with mint")
            store.rekey(OTHER)
            self.assertIn("mint", store.get(entry)[1])
            self.assertEqual(len(store.search("mint")), 1)
        with self.assertRaises(EncryptedStoreError):
            EncryptedMemoryStore(self.path, KEY)
        with EncryptedMemoryStore(self.path, OTHER) as store:
            self.assertEqual(store.count(), 1)

    def test_create_refuses_overwrite_and_missing(self):
        with self.assertRaises(EncryptedStoreError):
            EncryptedMemoryStore(self.path, KEY)
        with EncryptedMemoryStore(self.path, KEY, create=True):
            pass
        with self.assertRaises(EncryptedStoreError):
            EncryptedMemoryStore(self.path, KEY, create=True)


if __name__ == "__main__":
    unittest.main()
