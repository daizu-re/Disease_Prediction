import unittest
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bayes_network import predict_diseases, DISEASES


class BayesianNetworkTests(unittest.TestCase):
    def test_probabilities_sum_to_100(self):
        symptoms = {"fever": True, "headache": True}
        risks = {"mosquito_exposure": True}
        results = predict_diseases(symptoms, risks)
        self.assertAlmostEqual(sum(x["probability"] for x in results), 100.0, places=6)

    def test_all_diseases_returned(self):
        results = predict_diseases({}, {})
        self.assertEqual({x["disease"] for x in results}, set(DISEASES.keys()))

    def test_results_sorted_descending(self):
        results = predict_diseases({"cough": True, "sore_throat": True}, {})
        values = [x["probability"] for x in results]
        self.assertEqual(values, sorted(values, reverse=True))


if __name__ == "__main__":
    unittest.main()
