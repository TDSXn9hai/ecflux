"""有效文本与padding的误差诊断只做统计，不修改原目标。"""

import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch


class AttentionPaddingTests(unittest.TestCase):
    def test_padding_error_fraction_and_mass(self):
        from ecflux.distill.diagnostics import attention_padding_report

        student = torch.tensor([[[[0.2, 0.3, 0.1, 0.1]]]])
        teacher = torch.tensor([[[[0.1, 0.3, 0.2, 0.2]]]])
        mask = torch.tensor([[1, 1, 0, 0]])
        original = student.clone()
        report = attention_padding_report(student, teacher, mask, mask)
        # 总文本质量：学生0.7，教师0.8；仅有效文本：0.5/0.4。
        self.assertAlmostEqual(report["student_valid_mass"], 0.5, places=6)
        self.assertAlmostEqual(report["student_padding_mass"], 0.2, places=6)
        self.assertAlmostEqual(report["teacher_valid_mass"], 0.4, places=6)
        self.assertAlmostEqual(report["teacher_padding_mass"], 0.4, places=6)
        # 三个差值均为±0.1，两个来自padding：2/3。
        self.assertAlmostEqual(report["padding_error_fraction"], 2 / 3, places=5)
        self.assertTrue(torch.equal(student, original))

    def test_zero_error_fraction_is_null(self):
        from ecflux.distill.diagnostics import attention_padding_report

        attention = torch.full((1, 2, 3, 4), 0.1)
        mask = torch.ones((1, 4), dtype=torch.long)
        report = attention_padding_report(attention, attention, mask, mask)
        self.assertIsNone(report["padding_error_fraction"])


if __name__ == "__main__":
    unittest.main()
