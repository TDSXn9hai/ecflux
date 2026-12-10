import unittest
import torch


class StrictTeacherEmbeddingTests(unittest.TestCase):
    def test_missing_key_does_not_fall_back(self):
        from ecflux.distill.trainer import require_teacher_embeddings
        with self.assertRaises(KeyError):
            require_teacher_embeddings({"prompt_embeds": torch.zeros(1, 2, 8)}, "teacher_prompt_embeds", 12)

    def test_wrong_teacher_width_refused(self):
        from ecflux.distill.trainer import require_teacher_embeddings
        with self.assertRaises(ValueError):
            require_teacher_embeddings({"teacher_prompt_embeds": torch.zeros(1, 2, 8)}, "teacher_prompt_embeds", 12)

    def test_correct_4b_and_9b_keys_preserved(self):
        from ecflux.distill.trainer import require_teacher_embeddings
        for key, width in (("prompt_embeds", 8), ("teacher_prompt_embeds", 12)):
            value = torch.zeros(1, 2, width)
            self.assertIs(require_teacher_embeddings({key: value}, key, width), value)


if __name__ == "__main__":
    unittest.main()
