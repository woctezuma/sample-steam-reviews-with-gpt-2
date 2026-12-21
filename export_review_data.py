import argparse
import json
import sys
import time
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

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


def validate_app_id(app_id: int) -> int:
    try:
        app_id_int = int(app_id)
    except (ValueError, TypeError):
        raise ValueError(f"Invalid app_id: {app_id!r}. Must be a positive integer.")
    if app_id_int <= 0:
        raise ValueError(f"Invalid app_id: {app_id_int}. Must be a positive integer.")
    return app_id_int


def download_recent_reviews(
    app_id: int,
    num_days: int = DEFAULT_NUM_DAYS,
    max_retries: int = DEFAULT_MAX_RETRIES,
    retry_delay: int = DEFAULT_RETRY_DELAY_SECONDS,
) -> Dict[str, Any]:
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
            last_exception = e
            print(
                f"Attempt {attempt}/{max_retries} failed for app_id={app_id}: {e}",
                file=sys.stderr,
            )
            if attempt < max_retries:
                time.sleep(retry_delay)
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


def deduplicate_texts(
    texts: List[str],
    threshold: float = 0.9,
) -> List[str]:
    unique_texts: List[str] = []
    seen_signatures: Set[str] = set()
    for text in tqdm(texts, desc="Deduplicating texts"):
        normalized = " ".join(text.lower().split())
        is_duplicate = False
        for seen in seen_signatures:
            if similarity_ratio(normalized, seen) >= threshold:
                is_duplicate = True
                break
        if not is_duplicate:
            seen_signatures.add(normalized)
            unique_texts.append(text)
    return unique_texts


def load_config(config_path: str) -> Dict[str, Any]:
    path = Path(config_path)
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf8") as f:
        return json.load(f)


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
        default=DEFAULT_NUM_DAYS,
        help=f"Number of recent days to fetch (default: {DEFAULT_NUM_DAYS}, <=0 for no limit).",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=DEFAULT_CONFIG_FILE,
        help=f"Path to a JSON config file (default: {DEFAULT_CONFIG_FILE}).",
    )
    parser.add_argument(
        "--no-delimiters",
        action="store_true",
        help="Do not wrap reviews with <|startoftext|>/<|endoftext|> delimiters.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)

    config = load_config(args.config)
    num_days = config.get("num_days", args.num_days)
    use_model_token_delimiters = not args.no_delimiters and config.get(
        "use_model_token_delimiters", True
    )

    for app_id in args.app_ids:
        print(f"Processing app_id = {app_id}")
        try:
            apply_workflow_for_app_id(
                app_id,
                num_days=num_days,
                use_model_token_delimiters=use_model_token_delimiters,
            )
        except Exception as e:
            print(f"Failed to process app_id {app_id}: {e}", file=sys.stderr)
            continue


if __name__ == "__main__":
    main(sys.argv[1:])
