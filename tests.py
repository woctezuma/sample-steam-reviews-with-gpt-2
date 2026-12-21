import json
import os
import tempfile
import unittest
from datetime import datetime, timezone
from unittest.mock import call, patch

import requests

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
    is_transient_error,
    load_config,
    main,
    parse_args,
    similarity_ratio,
    trim_review_content,
    validate_app_id,
    validate_config,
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


def make_http_error(status_code):
    response = requests.Response()
    response.status_code = status_code
    return requests.HTTPError(f"HTTP {status_code}", response=response)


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

    def test_concatenate_skips_empty_review_list(self):
        reviews = make_reviews()
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "out.txt")
            with open(path, "w", encoding="utf8") as f:
                f.write("existing data\n")
            concatenate_reviews(path, reviews, [])
            with open(path, "r", encoding="utf8") as f:
                content = f.read()
        self.assertEqual(content, "existing data\n")


class TestDeduplication(unittest.TestCase):
    def test_deduplicate_removes_near_duplicates(self):
        texts = [
            "This is a unique review about the game.",
            "This is a unique review about the game!",
            "Completely different content here.",
        ]
        result = deduplicate_texts(texts, threshold=0.8)
        self.assertEqual(len(result), 2)

    def test_deduplicate_removes_character_level_near_duplicates(self):
        original = "alpha bravo charlie delta echo foxtrot golf hotel india juliet"
        edited = "alphX bravX charliX deltX echX foxtroX golX hoteX indiX julieX"
        result = deduplicate_texts([original, edited], threshold=0.8)
        self.assertEqual(result, [original])

    def test_deduplicate_keeps_all_unique(self):
        texts = ["alpha", "beta", "gamma"]
        result = deduplicate_texts(texts, threshold=0.95)
        self.assertEqual(len(result), 3)

    def test_exact_duplicates_skip_similarity_comparisons(self):
        with patch("export_review_data.SequenceMatcher") as mock_matcher:
            result = deduplicate_texts(["Same text", " same   text "])
        self.assertEqual(result, ["Same text"])
        mock_matcher.assert_not_called()

    def test_unrelated_long_texts_skip_similarity_comparisons(self):
        texts = [
            "alpha beta gamma delta epsilon zeta",
            "one two three four five six",
        ]
        with patch("export_review_data.SequenceMatcher") as mock_matcher:
            result = deduplicate_texts(texts)
        self.assertEqual(result, texts)
        mock_matcher.assert_not_called()

    def test_deduplicate_rejects_invalid_threshold(self):
        for threshold in (0, -0.1, 1.1):
            with self.subTest(threshold=threshold), self.assertRaises(ValueError):
                deduplicate_texts(["text"], threshold=threshold)


class TestConfig(unittest.TestCase):
    def test_load_config_missing_file(self):
        self.assertEqual(load_config("/nonexistent/path.json"), {})

    def test_load_config_required_missing_file(self):
        with self.assertRaises(FileNotFoundError):
            load_config("/nonexistent/path.json", required=True)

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

    def test_load_config_rejects_non_object(self):
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".json", delete=False
        ) as f:
            json.dump(["num_days", 14], f)
            path = f.name
        try:
            with self.assertRaises(ValueError):
                load_config(path)
        finally:
            os.unlink(path)

    def test_validate_config_accepts_valid_options(self):
        validate_config({"num_days": 0, "use_model_token_delimiters": False})

    def test_validate_config_rejects_invalid_options(self):
        invalid_configs = [
            {"num_days": "14"},
            {"num_days": True},
            {"num_days": 1.5},
            {"use_model_token_delimiters": "false"},
            {"use_model_token_delimiters": 0},
            {"unknown_option": True},
        ]
        for config in invalid_configs:
            with self.subTest(config=config), self.assertRaises(ValueError):
                validate_config(config)


class TestCLI(unittest.TestCase):
    def test_parse_args_single_app_id(self):
        args = parse_args(["583950"])
        self.assertEqual(args.app_ids, [583950])
        self.assertIsNone(args.num_days)

    def test_parse_args_multiple_app_ids(self):
        args = parse_args(["583950", "203770", "--num-days", "7"])
        self.assertEqual(args.app_ids, [583950, 203770])
        self.assertEqual(args.num_days, 7)

    def test_parse_args_no_delimiters(self):
        args = parse_args(["583950", "--no-delimiters"])
        self.assertTrue(args.no_delimiters)

    def test_parse_args_delimiters(self):
        args = parse_args(["583950", "--delimiters"])
        self.assertTrue(args.delimiters)

    def test_parse_args_rejects_conflicting_delimiter_options(self):
        with self.assertRaises(SystemExit):
            parse_args(["583950", "--delimiters", "--no-delimiters"])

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
                result = main(["583950", "--config", config_path])
                self.assertEqual(result, 0)
                mock_workflow.assert_called_once_with(
                    583950, num_days=28, use_model_token_delimiters=True
                )
        finally:
            os.unlink(config_path)

    def test_main_uses_config_values(self):
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".json", delete=False
        ) as f:
            json.dump({"num_days": 14, "use_model_token_delimiters": False}, f)
            config_path = f.name
        try:
            with patch(
                "export_review_data.apply_workflow_for_app_id"
            ) as mock_workflow:
                result = main(["583950", "--config", config_path])
                self.assertEqual(result, 0)
                mock_workflow.assert_called_once_with(
                    583950, num_days=14, use_model_token_delimiters=False
                )
        finally:
            os.unlink(config_path)

    def test_main_cli_overrides_config(self):
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".json", delete=False
        ) as f:
            json.dump({"num_days": 14, "use_model_token_delimiters": False}, f)
            config_path = f.name
        try:
            with patch(
                "export_review_data.apply_workflow_for_app_id"
            ) as mock_workflow:
                result = main(
                    [
                        "583950",
                        "--config",
                        config_path,
                        "--num-days",
                        "7",
                        "--delimiters",
                    ]
                )
                self.assertEqual(result, 0)
                mock_workflow.assert_called_once_with(
                    583950, num_days=7, use_model_token_delimiters=True
                )
        finally:
            os.unlink(config_path)

    def test_main_continues_on_error_and_returns_failure(self):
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
                result = main(["583950", "203770", "--config", config_path])
                self.assertEqual(result, 1)
                self.assertEqual(mock_workflow.call_count, 2)
        finally:
            os.unlink(config_path)

    def test_main_rejects_explicit_missing_config(self):
        with patch("export_review_data.apply_workflow_for_app_id") as mock_workflow:
            result = main(
                ["583950", "--config", "/nonexistent/path.json"]
            )
        self.assertEqual(result, 2)
        mock_workflow.assert_not_called()

    def test_main_rejects_invalid_config_before_processing(self):
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".json", delete=False
        ) as f:
            json.dump({"num_days": "14"}, f)
            config_path = f.name
        try:
            with patch(
                "export_review_data.apply_workflow_for_app_id"
            ) as mock_workflow:
                result = main(["583950", "--config", config_path])
            self.assertEqual(result, 2)
            mock_workflow.assert_not_called()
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

    def test_retries_then_succeeds_with_exponential_backoff(self):
        with patch(
            "export_review_data.steamreviews.download_reviews_for_app_id",
            side_effect=[
                requests.ConnectionError("fail 1"),
                requests.ConnectionError("fail 2"),
                ({"reviews": {"1": {}}}, None),
            ],
        ) as mock_download, patch(
            "export_review_data.time.sleep"
        ) as mock_sleep, patch(
            "export_review_data.random.uniform", side_effect=lambda low, high: high
        ):
            result = download_recent_reviews(583950)
            self.assertEqual(result, {"1": {}})
            self.assertEqual(mock_download.call_count, 3)
            self.assertEqual(mock_sleep.call_args_list, [call(5), call(10)])

    def test_raises_after_max_retries(self):
        with patch(
            "export_review_data.steamreviews.download_reviews_for_app_id",
            side_effect=requests.ConnectionError("always fails"),
        ) as mock_download, patch("export_review_data.time.sleep"), patch(
            "export_review_data.random.uniform", return_value=0
        ):
            with self.assertRaises(RuntimeError):
                download_recent_reviews(583950, max_retries=3)
            self.assertEqual(mock_download.call_count, 3)

    def test_does_not_retry_permanent_error(self):
        with patch(
            "export_review_data.steamreviews.download_reviews_for_app_id",
            side_effect=make_http_error(400),
        ) as mock_download, patch("export_review_data.time.sleep") as mock_sleep:
            with self.assertRaises(requests.HTTPError):
                download_recent_reviews(583950)
            self.assertEqual(mock_download.call_count, 1)
            mock_sleep.assert_not_called()

    def test_retries_rate_limit_error(self):
        with patch(
            "export_review_data.steamreviews.download_reviews_for_app_id",
            side_effect=[
                make_http_error(429),
                ({"reviews": {"1": {}}}, None),
            ],
        ) as mock_download, patch("export_review_data.time.sleep"), patch(
            "export_review_data.random.uniform", return_value=0
        ):
            result = download_recent_reviews(583950)
            self.assertEqual(result, {"1": {}})
            self.assertEqual(mock_download.call_count, 2)

    def test_retry_after_header_overrides_shorter_backoff(self):
        error = make_http_error(429)
        error.response.headers["Retry-After"] = "12"
        with patch(
            "export_review_data.steamreviews.download_reviews_for_app_id",
            side_effect=[error, ({"reviews": {"1": {}}}, None)],
        ), patch("export_review_data.time.sleep") as mock_sleep, patch(
            "export_review_data.random.uniform", return_value=0
        ):
            result = download_recent_reviews(583950)
        self.assertEqual(result, {"1": {}})
        mock_sleep.assert_called_once_with(12.0)

    def test_retry_after_http_date(self):
        error = make_http_error(429)
        error.response.headers["Retry-After"] = "Wed, 01 Jan 2025 00:00:12 GMT"
        with patch(
            "export_review_data.steamreviews.download_reviews_for_app_id",
            side_effect=[error, ({"reviews": {"1": {}}}, None)],
        ), patch("export_review_data.time.sleep") as mock_sleep, patch(
            "export_review_data.random.uniform", return_value=0
        ), patch("export_review_data.datetime") as mock_datetime:
            mock_datetime.now.return_value = datetime(
                2025, 1, 1, tzinfo=timezone.utc
            )
            result = download_recent_reviews(583950)
        self.assertEqual(result, {"1": {}})
        mock_sleep.assert_called_once_with(12.0)

    def test_invalid_retry_after_header_uses_backoff(self):
        error = make_http_error(429)
        error.response.headers["Retry-After"] = "invalid"
        with patch(
            "export_review_data.steamreviews.download_reviews_for_app_id",
            side_effect=[error, ({"reviews": {"1": {}}}, None)],
        ), patch("export_review_data.time.sleep") as mock_sleep, patch(
            "export_review_data.random.uniform", return_value=3.0
        ):
            result = download_recent_reviews(583950)
        self.assertEqual(result, {"1": {}})
        mock_sleep.assert_called_once_with(3.0)

    def test_transient_error_classification(self):
        for status_code in (408, 429, 500, 502, 503, 504):
            with self.subTest(status_code=status_code):
                self.assertTrue(is_transient_error(make_http_error(status_code)))
        for status_code in (400, 401, 403, 404):
            with self.subTest(status_code=status_code):
                self.assertFalse(is_transient_error(make_http_error(status_code)))

    def test_rejects_invalid_retry_options(self):
        with self.assertRaises(ValueError):
            download_recent_reviews(583950, max_retries=0)
        with self.assertRaises(ValueError):
            download_recent_reviews(583950, retry_delay=-1)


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
