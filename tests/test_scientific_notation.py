import unittest

from cosyvoice.utils.frontend_utils import number_to_chinese, tn_scientific_notation


class ScientificNotationTest(unittest.TestCase):
    def test_signed_fraction(self):
        self.assertEqual(tn_scientific_notation("读作-0.50×10^-3。"), "读作负零点五乘十的负三次方。")
        self.assertEqual(number_to_chinese(-0.125), "负零点一二五")
        self.assertEqual(number_to_chinese("-0.000"), "零")

    def test_small_and_precise_decimals(self):
        self.assertEqual(tn_scientific_notation("0.00001*10^5"), "零点零零零零一乘十的五次方")
        self.assertEqual(number_to_chinese(0.00001), "零点零零零零一")
        self.assertEqual(number_to_chinese("1.0000000000000001"), "一点" + "零" * 15 + "一")

    def test_multiple_expressions(self):
        self.assertEqual(
            tn_scientific_notation("从2x10^3到3.5×10^-0.5"),
            "从二乘十的三次方到三点五乘十的负零点五次方",
        )
        self.assertEqual(tn_scientific_notation("温度是-0.5度。"), "温度是-0.5度。")
