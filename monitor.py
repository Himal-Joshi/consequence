from __future__ import annotations

import io
import json
import logging
import os
import re
import sys
import tempfile
import time
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterator
from urllib.parse import urljoin, urlparse
from zoneinfo import ZoneInfo

import fitz
import pytesseract
import requests
from bs4 import BeautifulSoup
from PIL import Image, ImageEnhance, ImageOps
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


LIST_URL = (
    "https://exam.ioe.tu.edu.np/notices?title=BE&start_date="
    "&nep_start_date=&end_date=&nep_end_date=&notice_type=930"
)
NOTICE_HOST = "exam.ioe.tu.edu.np"
PDF_HOST = "portal.tu.edu.np"
STATE_PATH = Path("state.json")
NEPAL_TZ = ZoneInfo("Asia/Kathmandu")
OCR_CONFIDENCE_THRESHOLD = 45.0
MAX_PDF_BYTES = 80 * 1024 * 1024
MAX_TELEGRAM_PHOTO_BYTES = 9_000_000
logger = logging.getLogger("ioe_monitor")


@dataclass(frozen=True)
class Notice:
    notice_id: str
    title: str
    published: str
    url: str


@dataclass(frozen=True)
class OCRWord:
    text: str
    confidence: float
    orientation_uncertain: bool = False


class MonitorError(RuntimeError):
    pass


def build_session() -> requests.Session:
    retry = Retry(
        total=4,
        connect=4,
        read=4,
        status=4,
        backoff_factor=1,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=frozenset({"GET"}),
        respect_retry_after_header=True,
    )
    adapter = HTTPAdapter(max_retries=retry)
    session = requests.Session()
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    session.headers.update({"User-Agent": "IOE-Result-Monitor/1.0"})
    return session


def configure_tesseract() -> None:
    configured_path = os.environ.get("TESSERACT_CMD")
    if configured_path:
        pytesseract.pytesseract.tesseract_cmd = configured_path
        return
    if os.name == "nt":
        for candidate in (
            Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe"),
            Path(r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe"),
        ):
            if candidate.is_file():
                pytesseract.pytesseract.tesseract_cmd = str(candidate)
                return


def fetch_bytes(
    session: requests.Session,
    url: str,
    max_bytes: int | None = None,
    timeout: tuple[int, int] = (10, 45),
) -> bytes:
    for attempt in range(3):
        response = None
        try:
            response = session.get(url, timeout=timeout, stream=True)
            response.raise_for_status()
            chunks: list[bytes] = []
            size = 0
            for chunk in response.iter_content(chunk_size=64 * 1024):
                if not chunk:
                    continue
                size += len(chunk)
                if max_bytes is not None and size > max_bytes:
                    raise MonitorError("download exceeded configured size limit")
                chunks.append(chunk)
            return b"".join(chunks)
        except requests.exceptions.HTTPError:
            raise
        except requests.exceptions.RequestException:
            if attempt == 2:
                raise
            time.sleep(2**attempt)
        finally:
            if response is not None:
                response.close()
    raise MonitorError("download failed after retries")


def parse_notice_list(html: str, page_url: str = LIST_URL) -> tuple[list[Notice], str | None]:
    soup = BeautifulSoup(html, "html.parser")
    notices: list[Notice] = []
    container = soup.select_one(".notices-warpper.rec-post")
    if container is not None:
        for item in container.select(".recent-post-wrapper"):
            link = item.select_one(".detail a[href]")
            title_node = item.select_one(".detail a h5")
            date_node = item.select_one(".date .nep_date")
            if link is None or title_node is None or date_node is None:
                continue
            href = urljoin(page_url, str(link["href"]))
            parsed = urlparse(href)
            match = re.fullmatch(r"/notices/(\d+)/?", parsed.path)
            if parsed.hostname != NOTICE_HOST or match is None:
                continue
            title = title_node.get_text(" ", strip=True)
            published = date_node.get_text(" ", strip=True)
            if title and published:
                notices.append(Notice(match.group(1), title, published, href))

    next_link = soup.select_one("ul.pagination a[rel='next'][href]")
    next_url = urljoin(page_url, str(next_link["href"])) if next_link else None
    return notices, next_url


def parse_notice_detail(html: str, page_url: str) -> tuple[str, str, list[str]]:
    soup = BeautifulSoup(html, "html.parser")
    content = soup.select_one("section.detail-page .detail-page-inner")
    if content is None:
        raise MonitorError("notice detail content was not found")
    title_node = content.select_one("h4.title")
    date_node = content.select_one(".date .nep_date")
    if title_node is None or date_node is None:
        raise MonitorError("notice title or date was not found")
    pdf_urls: list[str] = []
    for link in content.select("a[href]"):
        href = urljoin(page_url, str(link["href"]))
        parsed = urlparse(href)
        if (
            parsed.scheme == "https"
            and parsed.hostname == PDF_HOST
            and parsed.path.lower().endswith(".pdf")
            and href not in pdf_urls
        ):
            pdf_urls.append(href)
    return (
        title_node.get_text(" ", strip=True),
        date_node.get_text(" ", strip=True),
        pdf_urls,
    )


def _ocr_data(image: Image.Image) -> dict[str, Any]:
    return pytesseract.image_to_data(
        image, config="--psm 6", output_type=pytesseract.Output.DICT
    )


def _ocr_confidence(data: dict[str, Any]) -> float:
    confidences: list[float] = []
    for token, confidence in zip(data["text"], data["conf"]):
        if not token.strip():
            continue
        try:
            value = float(confidence)
        except (TypeError, ValueError):
            continue
        if value >= 0:
            confidences.append(value)
    return sum(confidences) / len(confidences) if confidences else 0.0


def _best_orientation(
    image: Image.Image,
) -> tuple[Image.Image, dict[str, Any], bool]:
    candidates = [(image, _ocr_data(image))]
    for angle in (90, 180, 270):
        rotated = image.rotate(angle, expand=True)
        candidates.append((rotated, _ocr_data(rotated)))
    ranked = sorted(
        candidates,
        key=lambda candidate: _ocr_confidence(candidate[1]),
        reverse=True,
    )
    uncertain = (
        _ocr_confidence(ranked[0][1]) - _ocr_confidence(ranked[1][1]) <= 2
    )
    return ranked[0][0], ranked[0][1], uncertain


def title_matches_target(title: str, target: str) -> bool:
    normalized = re.sub(r"\s+", " ", title).casefold()
    if target == "back":
        part_matches = bool(
            re.search(r"\biii\s+year\s+ii\s+part\b", normalized)
            and re.search(r"\bback\b", normalized)
        )
    elif target == "regular":
        part_matches = bool(
            re.search(r"\biv\s+year\s+i\s+part\b", normalized)
            and re.search(r"\bregular\b", normalized)
        )
    else:
        raise ValueError(f"unknown target: {target}")
    if not part_matches:
        return False
    branch_markers = re.search(
        r"\b(?:arch|civl|comp|info|mech|aero|agri|auto|chem|elec|geom|indu|"
        r"bct|computer)\b",
        normalized,
    )
    return branch_markers is None or bool(
        re.search(r"\b(?:comp|bct|computer)\b", normalized)
    )


def _read_rolls(value: str | None) -> str:
    roll = (value or "").strip()
    if not re.fullmatch(r"\d{4,20}", roll):
        raise MonitorError("roll numbers must contain 4 to 20 digits")
    return roll


def match_roll(page_text: str, roll: str, words: list[OCRWord]) -> str | None:
    roll = _read_rolls(roll)
    if any(word.orientation_uncertain for word in words):
        return "possible"
    numbers = re.findall(r"(?<![A-Za-z0-9])\d+(?![A-Za-z0-9])", page_text)
    word_confidences: dict[str, float] = {}
    for word in words:
        token = word.text.strip()
        if re.fullmatch(r"\d+", token):
            word_confidences[token] = max(word_confidences.get(token, 0), word.confidence)

    exact_confidence = max(
        (word_confidences.get(number, 0.0) for number in numbers if number == roll),
        default=None,
    )
    if exact_confidence is not None:
        return "exact" if exact_confidence >= OCR_CONFIDENCE_THRESHOLD else "possible"
    if any(
        len(number) == len(roll)
        and sum(left != right for left, right in zip(number, roll)) == 1
        for number in numbers
    ):
        return "possible"

    valid_confidences = [word.confidence for word in words if word.text.strip()]
    if not valid_confidences or (
        sum(valid_confidences) / len(valid_confidences)
        < OCR_CONFIDENCE_THRESHOLD
    ):
        return "possible"
    return None


def ocr_pdf(
    pdf_bytes: bytes,
) -> Iterator[tuple[int, bytes, str, list[OCRWord]]]:
    if not pdf_bytes.startswith(b"%PDF"):
        raise MonitorError("downloaded file is not a PDF")
    try:
        document = fitz.open(stream=pdf_bytes, filetype="pdf")
    except Exception as exc:
        raise MonitorError(f"PDF could not be opened ({type(exc).__name__})") from exc
    try:
        for page_index, page in enumerate(document):
            pixmap = page.get_pixmap(
                matrix=fitz.Matrix(300 / 72, 300 / 72),
                colorspace=fitz.csGRAY,
                alpha=False,
            )
            image = Image.frombytes("L", (pixmap.width, pixmap.height), pixmap.samples)
            image = ImageOps.autocontrast(image)
            image = ImageEnhance.Contrast(image).enhance(1.35)
            orientation_uncertain = False
            data = None
            try:
                orientation = pytesseract.image_to_osd(
                    image, output_type=pytesseract.Output.DICT
                )
                rotation = int(orientation["rotate"]) % 360
                confidence = float(orientation["orientation_conf"])
            except pytesseract.TesseractError:
                image, data, orientation_uncertain = _best_orientation(image)
            else:
                if rotation and confidence >= 5:
                    image = image.rotate(-rotation, expand=True)
                elif confidence < 5:
                    image, data, orientation_uncertain = _best_orientation(image)
            if data is None:
                data = _ocr_data(image)
            text = " ".join(token.strip() for token in data["text"] if token.strip())
            words = []
            for token, confidence in zip(data["text"], data["conf"]):
                token = token.strip()
                try:
                    confidence_value = float(confidence)
                except (TypeError, ValueError):
                    continue
                if token and confidence_value >= 0:
                    words.append(OCRWord(token, confidence_value))
            if orientation_uncertain:
                words.append(OCRWord("", 0.0, orientation_uncertain=True))
            output = io.BytesIO()
            image.convert("RGB").save(output, format="JPEG", quality=88, optimize=True)
            photo = output.getvalue()
            if len(photo) > MAX_TELEGRAM_PHOTO_BYTES:
                for dimensions, quality in (
                    ((2200, 3200), 78),
                    ((1800, 2600), 68),
                    ((1400, 2000), 58),
                ):
                    resized = image.copy()
                    resized.thumbnail(dimensions)
                    output = io.BytesIO()
                    resized.convert("RGB").save(
                        output, format="JPEG", quality=quality, optimize=True
                    )
                    photo = output.getvalue()
                    if len(photo) <= MAX_TELEGRAM_PHOTO_BYTES:
                        break
                else:
                    raise MonitorError(
                        "rendered page image exceeds Telegram's upload size limit"
                    )
            yield page_index + 1, photo, text, words
    finally:
        document.close()


class Telegram:
    def __init__(self, token: str, chat_id: str, session: requests.Session):
        if not token or not chat_id:
            raise MonitorError("Telegram credentials are not configured")
        self._base_url = f"https://api.telegram.org/bot{token}"
        self._chat_id = chat_id
        self._session = session

    def send_text(self, text: str) -> None:
        self._post(
            "sendMessage",
            data={"chat_id": self._chat_id, "text": text},
            timeout=(10, 30),
        )

    def send_photo(self, photo: bytes, caption: str) -> None:
        self._post(
            "sendPhoto",
            data={"chat_id": self._chat_id, "caption": caption},
            files={"photo": ("page.jpg", photo, "image/jpeg")},
            timeout=(10, 60),
        )

    def _post(
        self,
        method: str,
        data: dict[str, str],
        timeout: tuple[int, int],
        files: dict[str, tuple[str, bytes, str]] | None = None,
    ) -> None:
        for attempt in range(3):
            response = self._session.post(
                f"{self._base_url}/{method}",
                data=data,
                files=files,
                timeout=timeout,
            )
            if response.status_code == 429 and attempt < 2:
                try:
                    retry_after = int(
                        response.json().get("parameters", {}).get("retry_after", attempt + 1)
                    )
                except (AttributeError, TypeError, ValueError):
                    retry_after = attempt + 1
                response.close()
                time.sleep(min(max(retry_after, 0), 30))
                continue
            try:
                self._check(response)
            finally:
                response.close()
            return

    @staticmethod
    def _check(response: requests.Response) -> None:
        response.raise_for_status()
        try:
            result = response.json()
        except ValueError as exc:
            raise MonitorError("Telegram returned an invalid response") from exc
        if not result.get("ok"):
            raise MonitorError("Telegram rejected a notification")


def load_state(path: Path = STATE_PATH) -> dict[str, Any]:
    if not path.exists():
        return {
            "version": 1,
            "initialized": False,
            "seen_notice_ids": [],
            "notices": {},
            "runs": {
                "consecutive_failures": 0,
                "last_error_alert_at": None,
                "last_alive_date": None,
                "stopped_notified": False,
                "test_sent": False,
            },
        }
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise MonitorError("state.json is unreadable") from exc
    if not isinstance(state, dict) or state.get("version") != 1:
        raise MonitorError("state.json has an unsupported format")
    return state


def save_state(state: dict[str, Any], path: Path = STATE_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False
    ) as stream:
        json.dump(state, stream, indent=2, sort_keys=True)
        stream.write("\n")
        temp_path = Path(stream.name)
    temp_path.replace(path)


class ResultMonitor:
    def __init__(
        self,
        session: requests.Session,
        telegram: Telegram,
        state: dict[str, Any],
        back_roll: str,
        regular_roll: str,
        state_path: Path = STATE_PATH,
    ):
        self.session = session
        self.telegram = telegram
        self.state = state
        self.rolls = {"back": _read_rolls(back_roll), "regular": _read_rolls(regular_roll)}
        self.state_path = state_path

    def fetch(self, url: str, max_bytes: int | None = None) -> bytes:
        return fetch_bytes(self.session, url, max_bytes=max_bytes)

    def get_notices(self) -> list[Notice]:
        first_html = self.fetch(LIST_URL).decode("utf-8", errors="replace")
        first, next_url = parse_notice_list(first_html, LIST_URL)
        if not first:
            raise MonitorError("first notice list page parsed to zero notices")
        notices = list(first)
        if next_url:
            second_html = self.fetch(next_url).decode("utf-8", errors="replace")
            second, _ = parse_notice_list(second_html, next_url)
            if not second:
                raise MonitorError("second notice list page parsed to zero notices")
            notices.extend(second)
        deduplicated = {notice.notice_id: notice for notice in notices}
        return list(deduplicated.values())

    def initialize(self, notices: list[Notice]) -> None:
        self.state["initialized"] = True
        self.state["seen_notice_ids"] = sorted({n.notice_id for n in notices})
        save_state(self.state, self.state_path)
        self.send_setup_test()

    def send_setup_test(self) -> None:
        runs = self.state["runs"]
        if not runs["test_sent"]:
            self.telegram.send_text("IOE result monitor is set up. Test message delivered.")
            runs["test_sent"] = True
            save_state(self.state, self.state_path)

    def _persist(self) -> None:
        save_state(self.state, self.state_path)

    def _notice_state(self, notice: Notice) -> dict[str, Any]:
        record = self.state["notices"].setdefault(
            notice.notice_id,
            {
                "title": notice.title,
                "published": notice.published,
                "url": notice.url,
                "alert_sent": False,
                "pdf_checks": {},
            },
        )
        record["title"] = notice.title
        record["published"] = notice.published
        record["url"] = notice.url
        return record

    def announce_new_notices(self, notices: list[Notice]) -> None:
        seen = set(self.state["seen_notice_ids"])
        for notice in notices:
            if notice.notice_id not in seen:
                self._notice_state(notice)
        failures = 0
        for notice_id, record in self.state["notices"].items():
            if not record["alert_sent"]:
                priority = any(
                    title_matches_target(record["title"], target)
                    for target in ("back", "regular")
                )
                prefix = "HIGH PRIORITY - " if priority else ""
                try:
                    self.telegram.send_text(
                        f"{prefix}{record['title']}\nDate: {record['published']}\n"
                        f"{record['url']}"
                    )
                except Exception as exc:
                    failures += 1
                    logger.error(
                        "Notice alert for %s failed (%s).",
                        notice_id,
                        type(exc).__name__,
                    )
                    continue
                record["alert_sent"] = True
                if notice_id not in seen:
                    self.state["seen_notice_ids"].append(notice_id)
                    seen.add(notice_id)
                self._persist()
        if failures:
            raise MonitorError(f"{failures} notice alert(s) remain unsent")

    def process_pending_notices(self) -> None:
        failures = 0
        for notice_id, record in self.state["notices"].items():
            if not record["alert_sent"]:
                continue
            if record["pdf_checks"] and all(
                check["completed"] for check in record["pdf_checks"].values()
            ):
                continue
            notice = Notice(
                notice_id=notice_id,
                title=record["title"],
                published=record["published"],
                url=record["url"],
            )
            try:
                self.process_notice(notice)
            except Exception as exc:
                failures += 1
                logger.error(
                    "PDF check for notice %s failed (%s).",
                    notice_id,
                    type(exc).__name__,
                )
        if failures:
            raise MonitorError(
                f"{failures} notice PDF check(s) remain incomplete"
            )

    def process_notice(self, notice: Notice) -> None:
        record = self._notice_state(notice)
        if not record["alert_sent"]:
            return
        detail_html = self.fetch(notice.url).decode("utf-8", errors="replace")
        _detail_title, _detail_date, pdf_urls = parse_notice_detail(detail_html, notice.url)
        if not pdf_urls:
            raise MonitorError("notice did not contain a result PDF")
        for pdf_url in pdf_urls:
            pdf_state = record["pdf_checks"].setdefault(
                pdf_url, {"completed": False, "roll_checks": {}}
            )
            if pdf_state["completed"]:
                continue
            pdf_bytes = self.fetch(pdf_url, max_bytes=MAX_PDF_BYTES)
            pages = ocr_pdf(pdf_bytes)
            self._check_pdf(notice, pdf_url, pages, pdf_state)
            pdf_state["completed"] = True
            self._persist()

    def _check_pdf(
        self,
        notice: Notice,
        pdf_url: str,
        pages: Iterator[tuple[int, bytes, str, list[OCRWord]]],
        pdf_state: dict[str, Any],
    ) -> None:
        page_count = 0
        found: set[str] = set()
        for page_number, photo, text, words in pages:
            page_count += 1
            for target, roll in self.rolls.items():
                outcome = match_roll(text, roll, words)
                if outcome is None:
                    continue
                found.add(target)
                target_state = pdf_state["roll_checks"].setdefault(
                    target, {"sent": []}
                )
                key = f"{outcome}:{page_number}"
                if key in target_state["sent"]:
                    continue
                if outcome == "exact":
                    caption = (
                        f"Exact match for roll {roll} on page {page_number}.\n"
                        f"{notice.title}\n{pdf_url}"
                    )
                else:
                    caption = (
                        f"POSSIBLE, check manually — roll {roll}, page {page_number}.\n"
                        f"{notice.title}\n{pdf_url}"
                    )
                self.telegram.send_photo(photo, caption)
                target_state["sent"].append(key)
                self._persist()
        if page_count == 0:
            raise MonitorError("result PDF contains no pages")
        for target in self.rolls:
            target_state = pdf_state["roll_checks"].setdefault(
                target, {"sent": []}
            )
            if target not in found and "not_found" not in target_state["sent"]:
                self.telegram.send_text(
                    f"Not found by OCR, please verify roll {self.rolls[target]}.\n"
                    f"{notice.title}\n{pdf_url}"
                )
                target_state["sent"].append("not_found")
                self._persist()

    def send_daily_alive(self, now: datetime) -> None:
        local_now = now.astimezone(NEPAL_TZ)
        today = local_now.date().isoformat()
        runs = self.state["runs"]
        if local_now.hour >= 8 and runs["last_alive_date"] != today:
            self.telegram.send_text("IOE result monitor is still running.")
            runs["last_alive_date"] = today
            self._persist()


def notify_after_end_date(
    state: dict[str, Any],
    telegram: Telegram,
    end_date: date,
    now: datetime,
    state_path: Path = STATE_PATH,
) -> bool:
    if now.astimezone(NEPAL_TZ).date() <= end_date:
        return False
    if not state["runs"]["stopped_notified"]:
        telegram.send_text(
            f"IOE result monitoring has stopped after END_DATE {end_date.isoformat()}."
        )
        state["runs"]["stopped_notified"] = True
        save_state(state, state_path)
    return True


def validate_notice_url(value: str) -> str:
    parsed = urlparse(value)
    if (
        parsed.scheme != "https"
        or parsed.hostname != NOTICE_HOST
        or not re.fullmatch(r"/notices/\d+/?", parsed.path)
    ):
        raise MonitorError(
            "manual notice URL must be a detail page like "
            "https://exam.ioe.tu.edu.np/notices/16783, not the notices list page"
        )
    return value


def run_manual_test(
    session: requests.Session,
    telegram: Telegram,
    notice_url: str,
    test_roll: str,
) -> None:
    notice_url = validate_notice_url(notice_url)
    test_roll = _read_rolls(test_roll)
    response = session.get(notice_url, timeout=(10, 45))
    response.raise_for_status()
    html = response.text
    title, published, pdf_urls = parse_notice_detail(html, notice_url)
    if not pdf_urls:
        raise MonitorError("manual notice did not contain a result PDF")
    page_count = 0
    finding_count = 0
    for pdf_url in pdf_urls:
        pdf_bytes = fetch_bytes(session, pdf_url, max_bytes=MAX_PDF_BYTES)
        per_pdf_found = False
        pdf_page_count = 0
        for page_number, photo, text, words in ocr_pdf(pdf_bytes):
            pdf_page_count += 1
            page_count += 1
            outcome = match_roll(text, test_roll, words)
            if outcome:
                per_pdf_found = True
                prefix = "Exact roll match" if outcome == "exact" else "POSSIBLE, check manually"
                telegram.send_photo(
                    photo,
                    f"Manual OCR test: {prefix} for test roll {test_roll}, "
                    f"page {page_number}.\n{title}\n{pdf_url}",
                )
                finding_count += 1
        if pdf_page_count == 0:
            raise MonitorError("manual result PDF contains no pages")
        if not per_pdf_found:
            telegram.send_text(
                f"Manual OCR test: Not found by OCR, please verify.\n"
                f"{title} ({published})\n{pdf_url}"
            )
    logger.info(
        "Manual OCR completed: %d PDF(s), %d page(s), %d finding(s); state unchanged.",
        len(pdf_urls),
        page_count,
        finding_count,
    )


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _record_failure(
    state: dict[str, Any],
    telegram: Telegram,
    now: datetime,
    state_path: Path = STATE_PATH,
) -> None:
    runs = state["runs"]
    runs["consecutive_failures"] += 1
    save_state(state, state_path)
    last_alert = runs.get("last_error_alert_at")
    should_alert = False
    if last_alert is None:
        should_alert = runs["consecutive_failures"] >= 3
    else:
        try:
            last_time = datetime.fromisoformat(last_alert)
        except ValueError:
            last_time = datetime.min.replace(tzinfo=timezone.utc)
        should_alert = (
            runs["consecutive_failures"] >= 3
            and now - last_time >= timedelta(hours=6)
        )
    if should_alert:
        try:
            telegram.send_text(
                "IOE result monitor error: three or more consecutive runs failed. "
                "Check the GitHub Actions run log."
            )
        except Exception as exc:
            logger.error("Could not send failure alert (%s).", type(exc).__name__)
            return
        runs["last_error_alert_at"] = now.isoformat()
        save_state(state, state_path)


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    configure_tesseract()
    session = build_session()
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "")
    chat_id = os.environ.get("TELEGRAM_CHAT_ID", "")
    try:
        telegram = Telegram(token, chat_id, session)
    except MonitorError as exc:
        logger.error("%s", exc)
        return 1

    manual_url = os.environ.get("MANUAL_NOTICE_URL", "").strip()
    manual_roll = os.environ.get("MANUAL_TEST_ROLL", "").strip()
    if bool(manual_url) != bool(manual_roll):
        logger.error("Manual OCR requires both a notice URL and test roll.")
        return 1
    if manual_url:
        try:
            run_manual_test(session, telegram, manual_url, manual_roll)
            return 0
        except MonitorError as exc:
            logger.error("Manual OCR failed: %s", exc)
            return 1
        except Exception as exc:
            logger.error("Manual OCR failed (%s).", type(exc).__name__)
            return 1

    state = load_state()
    now = _now()
    try:
        end_date = date.fromisoformat(os.environ.get("END_DATE") or "2027-01-15")
        if notify_after_end_date(state, telegram, end_date, now):
            return 0
        monitor = ResultMonitor(
            session,
            telegram,
            state,
            os.environ.get("ROLL_BACK"),
            os.environ.get("ROLL_REGULAR"),
        )
        notices = monitor.get_notices()
        if not state["initialized"]:
            monitor.initialize(notices)
        else:
            monitor.send_setup_test()
            monitor.announce_new_notices(notices)
            monitor.process_pending_notices()
        monitor.send_daily_alive(now)
        state["runs"]["consecutive_failures"] = 0
        save_state(state)
        return 0
    except Exception as exc:
        logger.error("Monitoring run failed (%s).", type(exc).__name__)
        try:
            _record_failure(state, telegram, now)
        except Exception as state_exc:
            logger.error("Could not save failure state (%s).", type(state_exc).__name__)
        return 1


if __name__ == "__main__":
    sys.exit(main())
