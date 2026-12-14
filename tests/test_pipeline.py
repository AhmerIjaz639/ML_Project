import unittest

from src.pipeline import (
    PROJECT_ROOT,
    calculate_metrics,
    get_paper_features,
    load_config,
    load_dataset,
    make_dataset_variants,
)


class PaperReproductionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = load_config()
        cls.features, cls.target = load_dataset(
            PROJECT_ROOT / cls.config["data_path"],
            cls.config["target_column"],
            cls.config["id_column"],
        )

    def test_dataset_shape_and_phishing_label_orientation(self):
        self.assertEqual(self.features.shape, (11055, 30))
        self.assertEqual(int((self.target == 1).sum()), 4898)
        self.assertEqual(int((self.target == 0).sum()), 6157)

    def test_data_variants_match_documented_row_counts(self):
        variants = make_dataset_variants(self.features, self.target, self.config)
        self.assertEqual(len(variants["A_full_data"][0]), 11055)
        self.assertEqual(len(variants["B_no_duplicates"][0]), 5849)
        self.assertEqual(len(variants["C_paper_size_subsample"][0]), 5126)

    def test_paper_feature_names_are_available(self):
        selected = get_paper_features(self.features, self.config)
        self.assertEqual(selected, self.config["paper_features"])
        self.assertEqual(len(selected), 9)

    def test_table_iii_confusion_matrix_reproduces_table_iv_metrics(self):
        # Table III is printed as TP/FN/FP/TN = 560/18/29/419.
        y_true = [1] * 437 + [0] * 589
        y_pred = [1] * 419 + [0] * 18 + [1] * 29 + [0] * 560
        result = calculate_metrics(
            y_true,
            y_pred,
            run="paper_table_iii",
            model="reported_confusion_matrix",
            seed=8888,
        )
        self.assertEqual((result["tn"], result["fp"], result["fn"], result["tp"]), (560, 29, 18, 419))
        self.assertAlmostEqual(result["accuracy"], 0.954, places=3)
        self.assertAlmostEqual(result["precision"], 0.935, places=3)
        self.assertAlmostEqual(result["recall"], 0.959, places=3)
        self.assertAlmostEqual(result["f1"], 0.947, places=3)


if __name__ == "__main__":
    unittest.main()


