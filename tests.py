import json
import os
import tempfile
import unittest
from unittest.mock import patch

from export_review_data import (
    apply_workflow_for_app_id,
    concatenate_reviews,
    deduplicate_texts,
    download_recent_reviews,
    filter_out_reviews_not_detected_as_written_in_english,
    filter_out_reviews_not_written_in_english,
    filter_out_short_reviews,
    filter_reviews,
    get_line_separator,
    get_model_token_end,
    get_model_token_start,
    get_review_url,
    get_txt_output_file_name,
    load_config,
    main,
    parse_args,
    similarity_ratio,
    trim_review_content,
    validate_app_id,
)


def make_reviews():
    long_review = (
        "This is a long enough English review to pass all filters easily. " * 3
    )
    return {
        "1": {
            "review": long_review,
            "language": "english",
            "author": {"steamid": "111"},
        },
        "2": {
            "review": "short",
            "language": "english",
            "author": {"steamid": "222"},
        },
        "3": {
            "review": "Ceci est un avis en français, donc il ne devrait pas passer le filtre anglais.",
            "language": "french",
            "author": {"steamid": "333"},
        },
    }


class TestUtilityFunctions(unittest.TestCase):
    def test_get_review_url_with_app_id(self):
        url = get_review_url("123", app_id=456)
        self.assertEqual(
            url, "https://steamcommunity.com/profiles/123/recommended/456/"
        )

    def test_get_review_url_without_app_id(self):
        url = get_review_url("123")
        self.assertEqual(url, "https://steamcommunity.com/profiles/123/recommended/")

    def test_get_line_separator(self):
        self.assertEqual(get_line_separator(), "\n")

    def test_model_tokens(self):
        self.assertEqual(get_model_token_start(), "<|startoftext|>")
        self.assertEqual(get_model_token_end(), "<|endoftext|>")

    def test_get_txt_output_file_name(self):
        self.assertEqual(get_txt_output_file_name(583950), "data/583950.txt")

    def test_trim_review_content(self):
        content = "line1\n\n  \nline2\n"
        self.assertEqual(trim_review_content(content), "line1\nline2")

    def test_similarity_ratio_identical(self):
        self.assertEqual(similarity_ratio("hello world", "hello world"), 1.0)

    def test_similarity_ratio_different(self):
        self.assertLess(similarity_ratio("abc", "xyz"), 0.5)


class TestFilters(unittest.TestCase):
    def setUp(self):
        self.reviews = make_reviews()

    def test_filter_out_reviews_not_written_in_english(self):
        ids = filter_out_reviews_not_written_in_english(self.reviews)
        self.assertIn("1", ids)
        self.assertIn("2", ids)
        self.assertNotIn("3", ids)

    def test_filter_out_short_reviews(self):
        ids = filter_out_short_reviews(self.reviews, length_threshold=20)
        self.assertIn("1", ids)
        self.assertNotIn("2", ids)

    def test_filter_reviews(self):
        with patch(
            "export_review_data.filter_out_reviews_not_detected_as_written_in_english",
            side_effect=lambda reviews, ids, app_id=None: ids,
        ):
            ids = filter_reviews(self.reviews)
        self.assertIn("1", ids)
        self.assertNotIn("2", ids)
        self.assertNotIn("3", ids)

    def test_filter_reviews_with_detected_language(self):
        with patch(
            "export_review_data.detect_language",
            return_value={"1": "en"},
        ):
            ids = filter_reviews(self.reviews)
        self.assertEqual(ids, ["1"])

    def test_filter_detected_language(self):
        with patch(
            "export_review_data.detect_language",
            return_value={"1": "en", "2": "en", "3": "fr"},
        ):
            ids = filter_out_reviews_not_detected_as_written_in_english(
                self.reviews, list(self.reviews.keys())
            )
        self.assertIn("1", ids)
        self.assertIn("2", ids)
        self.assertNotIn("3", ids)


class TestConcatenate(unittest.TestCase):
    def test_concatenate_with_delimiters(self):
        reviews = make_reviews()
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "out.txt")
            concatenate_reviews(path, reviews, ["1"])
            with open(path, "r", encoding="utf8") as f:
                content = f.read()
        self.assertTrue(content.startswith("<|startoftext|>"))
        self.assertTrue(content.strip().endswith("<|endoftext|>"))

    def test_concatenate_without_delimiters(self):
        reviews = make_reviews()
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "out.txt")
            concatenate_reviews(
                path, reviews, ["1"], use_model_token_delimiters=False
            )
            with open(path, "r", encoding="utf8") as f:
                content = f.read()
        self.assertNotIn("<|startoftext|>", content)


class TestDeduplication(unittest.TestCase):
    def test_deduplicate_removes_near_duplicates(self):
        texts = [
            "This is a unique review about the game.",
            "This is a unique review about the game!",
            "Completely different content here.",
        ]
        result = deduplicate_texts(texts, threshold=0.8)
        self.assertEqual(len(result), 2)

    def test_deduplicate_keeps_all_unique(self):
        texts = ["alpha", "beta", "gamma"]
        result = deduplicate_texts(texts, threshold=0.95)
        self.assertEqual(len(result), 3)


class TestConfig(unittest.TestCase):
    def test_load_config_missing_file(self):
        self.assertEqual(load_config("/nonexistent/path.json"), {})

    def test_load_config_valid(self):
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".json", delete=False
        ) as f:
            json.dump({"num_days": 14, "use_model_token_delimiters": False}, f)
            path = f.name
        try:
            config = load_config(path)
            self.assertEqual(config["num_days"], 14)
            self.assertFalse(config["use_model_token_delimiters"])
        finally:
            os.unlink(path)


class TestCLI(unittest.TestCase):
    def test_parse_args_single_app_id(self):
        args = parse_args(["583950"])
        self.assertEqual(args.app_ids, [583950])
        self.assertEqual(args.num_days, 28)

    def test_parse_args_multiple_app_ids(self):
        args = parse_args(["583950", "203770", "--num-days", "7"])
        self.assertEqual(args.app_ids, [583950, 203770])
        self.assertEqual(args.num_days, 7)

    def test_parse_args_no_delimiters(self):
        args = parse_args(["583950", "--no-delimiters"])
        self.assertTrue(args.no_delimiters)

    def test_main_with_mock(self):
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".json", delete=False
        ) as f:
            json.dump({}, f)
            config_path = f.name
        try:
            with patch(
                "export_review_data.apply_workflow_for_app_id"
            ) as mock_workflow:
                main(["583950", "--config", config_path])
                mock_workflow.assert_called_once()
        finally:
            os.unlink(config_path)

    def test_main_continues_on_error(self):
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".json", delete=False
        ) as f:
            json.dump({}, f)
            config_path = f.name
        try:
            with patch(
                "export_review_data.apply_workflow_for_app_id",
                side_effect=Exception("API down"),
            ) as mock_workflow:
                main(["583950", "203770", "--config", config_path])
                self.assertEqual(mock_workflow.call_count, 2)
        finally:
            os.unlink(config_path)


class TestValidateAppId(unittest.TestCase):
    def test_valid_app_id_int(self):
        self.assertEqual(validate_app_id(583950), 583950)

    def test_valid_app_id_string(self):
        self.assertEqual(validate_app_id("583950"), 583950)

    def test_invalid_app_id_non_numeric(self):
        with self.assertRaises(ValueError):
            validate_app_id("abc")

    def test_invalid_app_id_zero(self):
        with self.assertRaises(ValueError):
            validate_app_id(0)

    def test_invalid_app_id_negative(self):
        with self.assertRaises(ValueError):
            validate_app_id(-5)

    def test_invalid_app_id_none(self):
        with self.assertRaises(ValueError):
            validate_app_id(None)


class TestDownloadWithRetry(unittest.TestCase):
    def test_succeeds_on_first_attempt(self):
        with patch(
            "export_review_data.steamreviews.download_reviews_for_app_id",
            return_value=({"reviews": {"1": {}}}, None),
        ) as mock_download:
            result = download_recent_reviews(583950)
            self.assertEqual(result, {"1": {}})
            self.assertEqual(mock_download.call_count, 1)

    def test_retries_then_succeeds(self):
        with patch(
            "export_review_data.steamreviews.download_reviews_for_app_id",
            side_effect=[
                Exception("fail 1"),
                Exception("fail 2"),
                ({"reviews": {"1": {}}}, None),
            ],
        ) as mock_download, patch("export_review_data.time.sleep") as mock_sleep:
            result = download_recent_reviews(583950)
            self.assertEqual(result, {"1": {}})
            self.assertEqual(mock_download.call_count, 3)
            self.assertEqual(mock_sleep.call_count, 2)

    def test_raises_after_max_retries(self):
        with patch(
            "export_review_data.steamreviews.download_reviews_for_app_id",
            side_effect=Exception("always fails"),
        ) as mock_download, patch("export_review_data.time.sleep"):
            with self.assertRaises(RuntimeError):
                download_recent_reviews(583950, max_retries=3)
            self.assertEqual(mock_download.call_count, 3)


class TestCLIValidation(unittest.TestCase):
    def test_parse_args_rejects_non_numeric_app_id(self):
        with self.assertRaises(SystemExit):
            parse_args(["not_a_number"])

    def test_parse_args_rejects_negative_app_id(self):
        with self.assertRaises(SystemExit):
            parse_args(["-1"])

    def test_parse_args_rejects_zero_app_id(self):
        with self.assertRaises(SystemExit):
            parse_args(["0"])


class TestWorkflow(unittest.TestCase):
    def test_apply_workflow_with_mocks(self):
        with patch(
            "export_review_data.download_recent_reviews",
            return_value=make_reviews(),
        ), patch(
            "export_review_data.filter_reviews",
            return_value=["1"],
        ), patch(
            "export_review_data.concatenate_reviews"
        ) as mock_concat:
            apply_workflow_for_app_id(583950)
            mock_concat.assert_called_once()


if __name__ == "__main__":
    unittest.main()
