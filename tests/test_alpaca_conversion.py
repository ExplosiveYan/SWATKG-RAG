import unittest

from dataset.Alpaca.convert_swat_qa_to_alpaca import convert_records


class AlpacaConversionTests(unittest.TestCase):
    def test_convert_records_maps_query_and_answer(self) -> None:
        records = [
            {
                "nl_query": "请问如何查看 CN2？",
                "nl_answer": "可以查看 .MGT 中的 CN2。",
                "ground_truth_paths": [{"file": ".MGT", "parameter": "CN2"}],
            }
        ]

        converted = convert_records(records)

        self.assertEqual(
            converted,
            [
                {
                    "instruction": "请问如何查看 CN2？",
                    "input": "",
                    "output": "可以查看 .MGT 中的 CN2。",
                    "history": [],
                }
            ],
        )

    def test_convert_records_falls_back_to_ground_truth_paths(self) -> None:
        records = [
            {
                "nl_query": "请问如何查看 CN2？",
                "nl_answer": "",
                "ground_truth_paths": [{"file": ".MGT", "parameter": "CN2"}],
            }
        ]

        converted = convert_records(records)

        self.assertEqual(converted[0]["output"], "可重点查看 .MGT 中的 CN2。")


if __name__ == "__main__":
    unittest.main()
