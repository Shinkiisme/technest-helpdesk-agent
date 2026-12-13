import unittest

from pydantic import ValidationError

from helpdesk.classifier import classify
from helpdesk.schemas import Intent, IntentClassification
from helpdesk.tools import CheckInventoryArgs, LookupOrderArgs, check_inventory, lookup_order


class SchemaTest(unittest.TestCase):
    def test_normalizes_order_id_and_phone(self):
        c = IntentClassification(intent="order_status", order_id=" tn 1024 ", phone="+84 901.234.567")
        self.assertEqual(c.order_id, "TN1024")
        self.assertEqual(c.phone, "0901234567")

    def test_rejects_bad_values(self):
        for bad in [dict(intent="refund_now"), dict(intent="other", order_id="AB12"),
                    dict(intent="other", phone="0123")]:
            with self.assertRaises(ValidationError):
                IntentClassification(**bad)

    def test_optional_fields_default_to_none(self):
        c = IntentClassification(intent="other")
        self.assertIsNone(c.order_id)
        self.assertIsNone(c.phone)


class ClassifierTest(unittest.TestCase):
    CASES = {
        "Đơn TN1024 của mình giao tới đâu rồi? SĐT 0901234567": Intent.ORDER_STATUS,
        "Shop còn tai nghe AirBuds Pro không?": Intent.STOCK_CHECK,
        "Sạc mình nhận bị lỗi, muốn đổi cái khác": Intent.RETURN_REFUND,
        "Cho mình đổi địa chỉ giao đơn TN1031 sang Thủ Đức": Intent.CHANGE_DELIVERY,
        "Bàn phím mua tháng trước bị liệt phím, bảo hành sao?": Intent.WARRANTY,
        "Xin chào shop": Intent.OTHER,
    }

    def test_five_request_types(self):
        for text, intent in self.CASES.items():
            with self.subTest(text=text):
                self.assertEqual(classify(text).intent, intent)

    def test_extracts_entities(self):
        c = classify("Đơn TN1024 của mình giao tới đâu rồi? SĐT 0901234567")
        self.assertEqual((c.order_id, c.phone), ("TN1024", "0901234567"))

    def test_bad_llm_json_falls_back_to_rules(self):
        c = classify("Shop còn tai nghe AirBuds Pro không?", llm=lambda s, u: "not json")
        self.assertEqual(c.intent, Intent.STOCK_CHECK)

    def test_valid_llm_json_is_used(self):
        c = classify("bất kỳ", llm=lambda s, u: '{"intent": "warranty", "order_id": "tn1007", "phone": null}')
        self.assertEqual((c.intent, c.order_id), (Intent.WARRANTY, "TN1007"))


class ToolsTest(unittest.TestCase):
    def test_lookup_order_found(self):
        r = lookup_order("TN1024", "0901234567")
        self.assertEqual(r["status"], "shipping")

    def test_lookup_order_phone_mismatch_hides_order(self):
        r = lookup_order("TN1024", "0999999999")
        self.assertIn("error", r)
        self.assertNotIn("items", r)

    def test_lookup_order_not_found(self):
        self.assertIn("error", lookup_order("TN9999", "0901234567"))

    def test_check_inventory_by_name_without_accents_and_by_sku(self):
        self.assertEqual(check_inventory("sac nhanh gan")["sku"], "CHG-065")
        self.assertFalse(check_inventory("KBD-087")["in_stock"])
        self.assertIn("error", check_inventory("loa bluetooth"))

    def test_args_models(self):
        self.assertEqual(LookupOrderArgs(order_id="tn1024").order_id, "TN1024")
        with self.assertRaises(ValidationError):
            LookupOrderArgs(order_id="1024")
        with self.assertRaises(ValidationError):
            CheckInventoryArgs(product="")


if __name__ == "__main__":
    unittest.main()
