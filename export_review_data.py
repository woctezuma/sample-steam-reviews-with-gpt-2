import argparse
import json
import math
import random
import sys
import time
from datetime import datetime, timezone
from difflib import SequenceMatcher
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

import requests
import steamreviews
from langdetect import DetectorFactory, detect, lang_detect_exception
from tqdm import tqdm

DEFAULT_APP_ID = 583950
DEFAULT_NUM_DAYS = 28
DEFAULT_LANGUAGE = "english"
DEFAULT_LENGTH_THRESHOLD = 150
DEFAULT_CONFIG_FILE = "config.json"

DEFAULT_MAX_RETRIES = 3
DEFAULT_RETRY_DELAY_SECONDS = 5

_MIN_SHARED_SHINGLES = 3
_MAX_SHINGLE_FREQUENCY = 50
_MAX_CANDIDATES = 100


def validate_app_id(app_id: int) -> int:
    try:
        app_id_int = int(app_id)
    except (ValueError, TypeError):
        raise ValueError(f"Invalid app_id: {app_id!r}. Must be a positive integer.")
    if app_id_int <= 0:
        raise ValueError(f"Invalid app_id: {app_id_int}. Must be a positive integer.")
    return app_id_int


def is_transient_error(error: Exception) -> bool:
    if isinstance(
        error,
        (requests.ConnectionError, requests.Timeout, ConnectionError, TimeoutError),
    ):
        return True
    response = getattr(error, "response", None)
    status_code = getattr(response, "status_code", None)
    return status_code in {408, 429} or (
        isinstance(status_code, int) and 500 <= status_code <= 599
    )


def _get_retry_after_delay(error: Exception) -> Optional[float]:
    response = getattr(error, "response", None)
    headers = getattr(response, "headers", None) or {}
    retry_after = headers.get("Retry-After")
    if retry_after is None:
        return None

    try:
        delay = float(retry_after)
        if math.isfinite(delay):
            return max(0.0, delay)
    except (TypeError, ValueError):
        pass

    try:
        retry_at = parsedate_to_datetime(str(retry_after))
        if retry_at.tzinfo is None:
            retry_at = retry_at.replace(tzinfo=timezone.utc)
        return max(
            0.0,
            (retry_at - datetime.now(timezone.utc)).total_seconds(),
        )
    except (TypeError, ValueError, OverflowError):
        return None


def download_recent_reviews(
    app_id: int,
    num_days: int = DEFAULT_NUM_DAYS,
    max_retries: int = DEFAULT_MAX_RETRIES,
    retry_delay: int = DEFAULT_RETRY_DELAY_SECONDS,
) -> Dict[str, Any]:
    if max_retries < 1:
        raise ValueError("max_retries must be at least 1.")
    if retry_delay < 0:
        raise ValueError("retry_delay must be non-negative.")

    request_params: Dict[str, str] = {"filter": "recent", "language": "english"}
    if int(num_days) > 0:
        request_params["day_range"] = str(num_days)

    last_exception: Optional[Exception] = None
    for attempt in range(1, max_retries + 1):
        try:
            review_dict, _ = steamreviews.download_reviews_for_app_id(
                app_id=app_id,
                chosen_request_params=request_params,
            )
            return review_dict["reviews"]
        except Exception as e:
            if not is_transient_error(e):
                raise
            last_exception = e
            print(
                f"Attempt {attempt}/{max_retries} failed for app_id={app_id}: {e}",
                file=sys.stderr,
            )
            if attempt < max_retries:
                backoff = retry_delay * (2 ** (attempt - 1))
                delay = random.uniform(0, backoff)
                retry_after_delay = _get_retry_after_delay(e)
                if retry_after_delay is not None:
                    delay = max(delay, retry_after_delay)
                time.sleep(delay)
    raise RuntimeError(
        f"Failed to download reviews for app_id={app_id} after {max_retries} attempts."
    ) from last_exception


def get_review_url(author_id: str, app_id: Optional[int] = None) -> str:
    review_url = (
        "https://steamcommunity.com/profiles/" + str(author_id) + "/recommended/"
    )
    if app_id is not None:
        review_url += str(app_id) + "/"
    return review_url


def detect_language(
    reviews: Dict[str, Any],
    review_ids: Optional[List[str]] = None,
    app_id: Optional[int] = None,
    verbose: bool = True,
) -> Dict[str, str]:
    if review_ids is None:
        review_ids = list(reviews.keys())

    detected_languages: Dict[str, str] = {}
    DetectorFactory.seed = 0

    iterator = tqdm(review_ids, desc="Detecting language", disable=not verbose)
    for count, review_id in enumerate(iterator):
        review_content = reviews[review_id]["review"]
        try:
            detected_languages[review_id] = detect(review_content)
        except lang_detect_exception.LangDetectException:
            detected_languages[review_id] = "unknown"
            author_id = reviews[review_id]["author"]["steamid"]
            review_url = get_review_url(author_id, app_id=app_id)
            print(f"[review n°{review_id}] {review_url}")
            print(review_content)

    return detected_languages


def filter_out_reviews_not_written_in_english(
    reviews: Dict[str, Any],
    review_ids: Optional[List[str]] = None,
    language_str: str = DEFAULT_LANGUAGE,
) -> List[str]:
    if review_ids is None:
        review_ids = list(reviews.keys())

    print(f"Filtering out reviews which were not written in {language_str}.")
    review_ids = list(
        filter(lambda x: reviews[x]["language"] == language_str, review_ids),
    )
    print(f"#reviews = {len(review_ids)}")
    return review_ids


def filter_out_short_reviews(
    reviews: Dict[str, Any],
    review_ids: Optional[List[str]] = None,
    length_threshold: int = DEFAULT_LENGTH_THRESHOLD,
) -> List[str]:
    if review_ids is None:
        review_ids = list(reviews.keys())

    print(
        f"Filtering out reviews with strictly fewer than {length_threshold} characters."
    )
    review_ids = list(
        filter(lambda x: len(reviews[x]["review"]) >= length_threshold, review_ids),
    )
    print(f"#reviews = {len(review_ids)}")
    return review_ids


def filter_out_reviews_not_detected_as_written_in_english(
    reviews: Dict[str, Any],
    review_ids: Optional[List[str]] = None,
    app_id: Optional[int] = None,
    expected_language_code: str = "en",
) -> List[str]:
    if review_ids is None:
        review_ids = list(reviews.keys())

    detected_languages = detect_language(reviews, review_ids, app_id=app_id)

    print(
        f"Filtering out reviews which were not detected as written in {expected_language_code}."
    )
    review_ids = list(
        filter(lambda x: detected_languages[x] == expected_language_code, review_ids),
    )
    print(f"#reviews = {len(review_ids)}")
    return review_ids


def filter_reviews(reviews: Dict[str, Any], app_id: Optional[int] = None) -> List[str]:
    review_ids = list(reviews.keys())
    print(f"#reviews = {len(review_ids)}")

    review_ids = filter_out_reviews_not_written_in_english(reviews, review_ids)
    review_ids = filter_out_short_reviews(reviews, review_ids)
    review_ids = filter_out_reviews_not_detected_as_written_in_english(
        reviews,
        review_ids,
        app_id=app_id,
    )
    return review_ids


def get_data_folder() -> str:
    return "data/"


def get_txt_output_file_name(app_id: int) -> str:
    return get_data_folder() + str(app_id) + ".txt"


def get_line_separator() -> str:
    return "\n"


def trim_review_content(review_content: str) -> str:
    line_separator = get_line_separator()
    review_content_chunks = [
        line.strip()
        for line in review_content.split(line_separator)
        if len(line.strip()) > 0
    ]
    return line_separator.join(review_content_chunks)


def get_model_token_start() -> str:
    return "<|startoftext|>"


def get_model_token_end() -> str:
    return "<|endoftext|>"


def concatenate_reviews(
    output_text_file_name: str,
    reviews: Dict[str, Any],
    review_ids: Optional[List[str]] = None,
    use_model_token_delimiters: bool = True,
    remove_empty_lines: bool = True,
) -> None:
    if review_ids is None:
        review_ids = list(reviews.keys())

    review_list: List[str] = []
    for review_id in tqdm(review_ids, desc="Concatenating reviews"):
        review_content = reviews[review_id]["review"]
        if remove_empty_lines:
            trimmed_review_content = trim_review_content(review_content)
        else:
            trimmed_review_content = review_content
        review_list.append(trimmed_review_content)

    if not review_list:
        print(f"No reviews to export; skipping {output_text_file_name}.")
        return

    line_separator = get_line_separator()
    if use_model_token_delimiters:
        review_separator = (
            get_model_token_end() + line_separator + get_model_token_start()
        )
    else:
        review_separator = line_separator

    concatenated_reviews = review_separator.join(review_list)
    if use_model_token_delimiters:
        concatenated_reviews = (
            get_model_token_start() + concatenated_reviews + get_model_token_end()
        )

    Path(output_text_file_name).parent.mkdir(parents=True, exist_ok=True)
    with open(output_text_file_name, "w", encoding="utf8") as f:
        print(concatenated_reviews, file=f)


def apply_workflow_for_app_id(
    app_id: int,
    num_days: int = DEFAULT_NUM_DAYS,
    use_model_token_delimiters: bool = True,
) -> None:
    output_text_file_name = get_txt_output_file_name(app_id)
    reviews = download_recent_reviews(app_id, num_days)
    review_ids = filter_reviews(reviews, app_id=app_id)
    concatenate_reviews(
        output_text_file_name,
        reviews,
        review_ids,
        use_model_token_delimiters=use_model_token_delimiters,
    )


def similarity_ratio(a: str, b: str) -> float:
    return SequenceMatcher(None, a, b).ratio()


def _get_word_shingles(normalized: str, size: int = 3) -> Set[str]:
    tokens = normalized.split()
    if not tokens:
        return set()
    if len(tokens) <= size:
        return {" ".join(tokens)}
    return {
        " ".join(tokens[index:index + size])
        for index in range(len(tokens) - size + 1)
    }


def _get_shingles(normalized: str) -> Set[str]:
    shingles = {
        f"word:{shingle}" for shingle in _get_word_shingles(normalized)
    }
    width = 5
    if normalized and len(normalized) <= width:
        shingles.add(f"char:{normalized}")
    else:
        shingles.update(
            f"char:{normalized[index:index + width]}"
            for index in range(len(normalized) - width + 1)
        )
    return shingles


def _get_candidate_indices(
    normalized: str,
    unique_normalized: List[str],
    shingle_index: Dict[str, List[int]],
) -> List[int]:
    if len(normalized.split()) < 6:
        return list(range(len(unique_normalized)))

    candidate_counts: Dict[int, int] = {}
    for shingle in _get_shingles(normalized):
        matches = shingle_index.get(shingle, [])
        if len(matches) > _MAX_SHINGLE_FREQUENCY:
            continue
        for index in matches:
            candidate_counts[index] = candidate_counts.get(index, 0) + 1

    ranked_candidates = sorted(
        (
            (index, count)
            for index, count in candidate_counts.items()
            if count >= _MIN_SHARED_SHINGLES
        ),
        key=lambda item: (-item[1], item[0]),
    )
    return [index for index, _ in ranked_candidates[:_MAX_CANDIDATES]]


def _is_near_duplicate(normalized: str, candidate: str, threshold: float) -> bool:
    matcher = SequenceMatcher(None, normalized, candidate)
    return (
        matcher.real_quick_ratio() >= threshold
        and matcher.quick_ratio() >= threshold
        and matcher.ratio() >= threshold
    )


def deduplicate_texts(
    texts: List[str],
    threshold: float = 0.9,
) -> List[str]:
    if not 0 < threshold <= 1:
        raise ValueError("threshold must be greater than 0 and at most 1.")

    unique_texts: List[str] = []
    unique_normalized: List[str] = []
    seen_exact: Set[str] = set()
    shingle_index: Dict[str, List[int]] = {}

    for text in tqdm(texts, desc="Deduplicating texts"):
        normalized = " ".join(text.lower().split())
        if normalized in seen_exact:
            continue
        seen_exact.add(normalized)

        candidates = _get_candidate_indices(
            normalized, unique_normalized, shingle_index
        )
        is_duplicate = any(
            _is_near_duplicate(normalized, unique_normalized[index], threshold)
            for index in candidates
        )

        if not is_duplicate:
            unique_index = len(unique_texts)
            unique_texts.append(text)
            unique_normalized.append(normalized)
            for shingle in _get_shingles(normalized):
                shingle_index.setdefault(shingle, []).append(unique_index)

    return unique_texts


def validate_config(config: Dict[str, Any]) -> None:
    unknown_options = set(config) - {"num_days", "use_model_token_delimiters"}
    if unknown_options:
        raise ValueError(
            "Unknown config option(s): " + ", ".join(sorted(unknown_options))
        )

    if "num_days" in config:
        num_days = config["num_days"]
        if isinstance(num_days, bool) or not isinstance(num_days, int):
            raise ValueError("Config option 'num_days' must be an integer.")

    if "use_model_token_delimiters" in config:
        use_model_token_delimiters = config["use_model_token_delimiters"]
        if not isinstance(use_model_token_delimiters, bool):
            raise ValueError(
                "Config option 'use_model_token_delimiters' must be a boolean."
            )


def load_config(config_path: str, required: bool = False) -> Dict[str, Any]:
    path = Path(config_path)
    if not path.exists():
        if required:
            raise FileNotFoundError(f"Config file not found: {config_path}")
        return {}
    with open(path, "r", encoding="utf8") as f:
        config = json.load(f)
    if not isinstance(config, dict):
        raise ValueError(f"Config file must contain a JSON object: {config_path}")
    validate_config(config)
    return config


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download, filter, and concatenate Steam reviews for GPT-2 training.",
    )
    parser.add_argument(
        "app_ids",
        nargs="+",
        type=validate_app_id,
        help="One or more Steam app IDs (e.g. 583950 for Artifact).",
    )
    parser.add_argument(
        "--num-days",
        type=int,
        default=None,
        help=f"Number of recent days to fetch (default: {DEFAULT_NUM_DAYS}, <=0 for no limit).",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help=f"Path to a JSON config file (default: {DEFAULT_CONFIG_FILE}).",
    )
    delimiter_group = parser.add_mutually_exclusive_group()
    delimiter_group.add_argument(
        "--delimiters",
        action="store_true",
        help="Wrap reviews with <|startoftext|>/<|endoftext|> delimiters.",
    )
    delimiter_group.add_argument(
        "--no-delimiters",
        action="store_true",
        help="Do not wrap reviews with <|startoftext|>/<|endoftext|> delimiters.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)

    config_path = args.config if args.config is not None else DEFAULT_CONFIG_FILE
    try:
        config = load_config(config_path, required=args.config is not None)
    except (OSError, ValueError) as e:
        print(f"Failed to load config {config_path}: {e}", file=sys.stderr)
        return 2

    num_days = (
        args.num_days
        if args.num_days is not None
        else config.get("num_days", DEFAULT_NUM_DAYS)
    )
    if args.no_delimiters:
        use_model_token_delimiters = False
    elif args.delimiters:
        use_model_token_delimiters = True
    else:
        use_model_token_delimiters = config.get("use_model_token_delimiters", True)

    failure_count = 0
    for app_id in args.app_ids:
        print(f"Processing app_id = {app_id}")
        try:
            apply_workflow_for_app_id(
                app_id,
                num_days=num_days,
                use_model_token_delimiters=use_model_token_delimiters,
            )
        except Exception as e:
            failure_count += 1
            print(f"Failed to process app_id {app_id}: {e}", file=sys.stderr)

    return 1 if failure_count else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
