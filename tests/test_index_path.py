import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from backend.lib.utils import is_trained_index, resolve_index_path


class IndexPathTest(unittest.TestCase):
    """Only the empty trained_*.index of older versions is swapped for added_*.

    Replacing "trained" anywhere in the path pointed models or folders with
    that word in their name to a missing file, so the index was not used.
    """

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def _index(self, *parts):
        path = os.path.join(self.tmp.name, *parts)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        open(path, "w").close()
        return path

    def test_model_or_folder_named_trained_is_kept(self):
        for path in (
            self._index("trained_bob", "trained_bob.index"),
            self._index("my_trained_models", "bob", "bob.index"),
        ):
            self.assertFalse(is_trained_index(path))
            self.assertEqual(resolve_index_path(path), path)

    def test_old_trained_index_becomes_added(self):
        for name in ("IVF256_Flat_nprobe_1_trained_bob_v2.index", "bob_v2.index"):
            added = self._index("trained_bob", f"added_{name}")
            trained = self._index("trained_bob", f"trained_{name}")
            self.assertTrue(is_trained_index(trained))
            self.assertFalse(is_trained_index(added))
            self.assertEqual(resolve_index_path(trained), added)

    def test_quotes_and_empty_values(self):
        self.assertEqual(resolve_index_path(' "logs/bob.index"\n'), "logs/bob.index")
        self.assertEqual(resolve_index_path(""), "")
        self.assertEqual(resolve_index_path(None), "")


if __name__ == "__main__":
    unittest.main()
