import unittest

from app import app, model_metrics


class PredictionApiTests(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()

    def test_predicts_each_species(self):
        examples = [
            (
                {"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2},
                "setosa",
            ),
            (
                {"sepal_length": 7.0, "sepal_width": 3.2, "petal_length": 4.7, "petal_width": 1.4},
                "versicolor",
            ),
            (
                {"sepal_length": 6.3, "sepal_width": 3.3, "petal_length": 6.0, "petal_width": 2.5},
                "virginica",
            ),
        ]

        for measurements, expected in examples:
            with self.subTest(species=expected):
                response = self.client.post("/api/predict", json=measurements)
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.json["prediction"], expected)

    def test_rejects_missing_and_non_numeric_measurements(self):
        invalid_payloads = [
            {"sepal_length": 5.1},
            {
                "sepal_length": "five",
                "sepal_width": 3.5,
                "petal_length": 1.4,
                "petal_width": 0.2,
            },
        ]

        for payload in invalid_payloads:
            with self.subTest(payload=payload):
                response = self.client.post("/api/predict", json=payload)
                self.assertEqual(response.status_code, 400)
                self.assertIn("error", response.json)

    def test_rejects_out_of_range_measurements(self):
        for bad in (-5, 0, 99):
            with self.subTest(value=bad):
                payload = {"sepal_length": bad, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2}
                response = self.client.post("/api/predict", json=payload)
                self.assertEqual(response.status_code, 400)

    def test_metrics_report_dataset_and_cross_validation_results(self):
        response = self.client.get("/api/metrics")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json["dataset"]["rows"], 149)
        self.assertAlmostEqual(model_metrics["comparisons"][0]["cv_accuracy"], 0.966304, places=5)

    def test_notebook_link_downloads_the_source_notebook(self):
        response = self.client.get("/notebook")
        response_data = response.get_data()
        response.close()
        self.assertEqual(response.status_code, 200)
        self.assertIn("attachment", response.headers["Content-Disposition"])
        self.assertTrue(response_data.startswith(b"{"))


if __name__ == "__main__":
    unittest.main()
