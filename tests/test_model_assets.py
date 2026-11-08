import unittest

from hf_app.app import MODEL_PATH


class ModelAssetTests(unittest.TestCase):
    def test_gesture_recognizer_model_is_present(self):
        self.assertTrue(MODEL_PATH.is_file())


if __name__ == "__main__":
    unittest.main()
