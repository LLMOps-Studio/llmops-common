import pytest

from llmops_common.eval.validate_judge import (
    LABELING_CSV_FIELDS,
    bin_continuous_score,
    build_validation_report,
    cohens_kappa,
    compute_judge_kappa,
    interpret_kappa,
    read_labeled_csv,
    sample_for_labeling,
    write_labeling_csv,
)


class TestCohensKappa:
    def test_matches_known_worked_example(self):
        # Classic Cohen's kappa worked example (Wikipedia: "Cohen's kappa"):
        # a 2x2 confusion matrix of [[20, 5], [10, 15]] out of n=50 gives
        # p_o=0.7, p_e=0.5, kappa=0.4 -- computed independently by hand
        # from the closed-form definition, not by re-running this module.
        rater_a = ["yes"] * 25 + ["no"] * 25
        rater_b = ["yes"] * 20 + ["no"] * 5 + ["yes"] * 10 + ["no"] * 15

        kappa = cohens_kappa(rater_a, rater_b)

        assert kappa == pytest.approx(0.4, abs=1e-9)

    def test_perfect_agreement_is_one(self):
        raters = [0, 1, 1, 0, 1, 0, 0, 1]

        assert cohens_kappa(raters, raters) == 1.0

    def test_systematic_disagreement_is_negative(self):
        rater_a = [0, 0, 0, 0, 1, 1, 1, 1]
        rater_b = [1, 1, 1, 1, 0, 0, 0, 0]

        assert cohens_kappa(rater_a, rater_b) < 0

    def test_rejects_mismatched_lengths(self):
        with pytest.raises(ValueError, match="same length"):
            cohens_kappa([0, 1], [0])

    def test_rejects_empty_input(self):
        with pytest.raises(ValueError, match="not be empty"):
            cohens_kappa([], [])


class TestInterpretKappa:
    @pytest.mark.parametrize(
        "kappa,expected",
        [
            (-0.1, "no agreement"),
            (0.1, "slight agreement"),
            (0.3, "fair agreement"),
            (0.5, "moderate agreement"),
            (0.7, "substantial agreement"),
            (0.9, "almost perfect agreement"),
        ],
    )
    def test_landis_koch_scale(self, kappa, expected):
        assert interpret_kappa(kappa) == expected


class TestBinContinuousScore:
    def test_default_binary_threshold(self):
        assert bin_continuous_score(0.4) == 0
        assert bin_continuous_score(0.5) == 1
        assert bin_continuous_score(0.6) == 1

    def test_multiple_thresholds_produce_ordinal_labels(self):
        thresholds = (0.33, 0.66)
        assert bin_continuous_score(0.2, thresholds) == 0
        assert bin_continuous_score(0.5, thresholds) == 1
        assert bin_continuous_score(0.9, thresholds) == 2


class TestComputeJudgeKappa:
    def test_binned_judge_scores_match_human_labels_perfectly(self):
        judge_scores = [0.9, 0.1, 0.8, 0.2]
        human_labels = [1, 0, 1, 0]

        assert compute_judge_kappa(judge_scores, human_labels) == 1.0

    def test_rejects_mismatched_lengths(self):
        with pytest.raises(ValueError, match="same length"):
            compute_judge_kappa([0.9, 0.1], [1])


class TestSampleForLabeling:
    def test_returns_requested_sample_size(self):
        judge_outputs = [{"query": f"q{i}"} for i in range(100)]

        sampled = sample_for_labeling(judge_outputs, n=10, seed=42)

        assert len(sampled) == 10
        # No duplicates -- sampling is without replacement.
        assert len({item["query"] for item in sampled}) == 10

    def test_returns_all_when_n_exceeds_population(self):
        judge_outputs = [{"query": f"q{i}"} for i in range(5)]

        sampled = sample_for_labeling(judge_outputs, n=50)

        assert len(sampled) == 5

    def test_same_seed_is_reproducible(self):
        judge_outputs = [{"query": f"q{i}"} for i in range(100)]

        first = sample_for_labeling(judge_outputs, n=10, seed=7)
        second = sample_for_labeling(judge_outputs, n=10, seed=7)

        assert first == second

    def test_rejects_non_positive_n(self):
        with pytest.raises(ValueError, match="must be > 0"):
            sample_for_labeling([{"query": "q1"}], n=0)


class TestLabelingCsvRoundtrip:
    def test_write_then_read_preserves_judge_fields_and_blanks_human_fields(
        self, tmp_path
    ):
        records = [
            {
                "query": "What is the refund policy?",
                "context": "14-day refund window.",
                "actual": "You can get a refund within 14 days.",
                "judge_faithfulness": 0.9,
                "judge_relevance": 0.85,
            }
        ]
        csv_path = tmp_path / "labeling.csv"

        write_labeling_csv(records, csv_path)
        rows = read_labeled_csv(csv_path)

        assert len(rows) == 1
        assert set(rows[0].keys()) == set(LABELING_CSV_FIELDS)
        assert rows[0]["query"] == "What is the refund policy?"
        assert rows[0]["judge_faithfulness"] == "0.9"
        assert rows[0]["human_faithfulness"] == ""
        assert rows[0]["human_relevance"] == ""


class TestBuildValidationReport:
    def test_computes_kappa_only_for_labeled_rows(self):
        labeled_records = [
            {
                "judge_faithfulness": "0.9",
                "human_faithfulness": "1",
                "judge_relevance": "0.8",
                "human_relevance": "",
            },
            {
                "judge_faithfulness": "0.1",
                "human_faithfulness": "0",
                "judge_relevance": "0.2",
                "human_relevance": "",
            },
        ]

        report = build_validation_report(labeled_records)

        assert report.faithfulness is not None
        assert report.faithfulness.kappa == 1.0
        assert report.faithfulness.n == 2
        # No relevance rows were labeled -- that dimension is skipped, not
        # crashed on or silently given a fake 0.
        assert report.relevance is None
