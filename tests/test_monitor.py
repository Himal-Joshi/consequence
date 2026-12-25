import json
from io import BytesIO

import fitz
from PIL import Image
import pytest
import requests

from monitor import (
    MonitorError,
    Notice,
    OCRWord,
    ResultMonitor,
    Telegram,
    _record_failure,
    fetch_bytes,
    load_state,
    match_roll,
    notify_after_end_date,
    parse_notice_detail,
    parse_notice_list,
    save_state,
    title_matches_target,
    validate_notice_url,
)


LIST_HTML = """
<div class="notices-warpper rec-post">
  <ul>
    <div class="recent-post-wrapper shdow">
      <div class="date"><span class="nep_date">2026-12-22</span></div>
      <div class="detail"><a href="https://exam.ioe.tu.edu.np/notices/16783">
        <h5>Result BE/BAR: ARCH, CIVL, COMP, INFO, MECH I/II 2083 Bhadra</h5>
      </a></div>
    </div>
  </ul>
  <nav><ul class="pagination">
    <li><a href="/notices?cursor=next" rel="next">Next &raquo;</a></li>
  </ul></nav>
</div>
"""

DETAIL_HTML = """
<section class="detail-page"><div class="detail-page-inner">
  <h4 class="title">Result BE/BAR: ARCH, CIVL, COMP, INFO, MECH I/II 2083 Bhadra</h4>
  <div class="badge date"><span class="nep_date">2026-12-22</span></div>
  <div class="ck-table">
    <p><a href="https://portal.tu.edu.np/downloads/result.pdf">Click here</a></p>
    <a href="https://other.example/result.pdf">other</a>
  </div>
</div></section>
"""


def test_parse_live_list_structure_and_next_cursor():
    notices, next_url = parse_notice_list(
        LIST_HTML, "https://exam.ioe.tu.edu.np/notices?title=BE"
    )

    assert notices == [
        Notice(
            "16783",
            "Result BE/BAR: ARCH, CIVL, COMP, INFO, MECH I/II 2083 Bhadra",
            "2026-12-22",
            "https://exam.ioe.tu.edu.np/notices/16783",
        )
    ]
    assert next_url == "https://exam.ioe.tu.edu.np/notices?cursor=next"


def test_parse_notice_detail_keeps_only_portal_pdf_links():
    title, published, pdfs = parse_notice_detail(
        DETAIL_HTML, "https://exam.ioe.tu.edu.np/notices/16783"
    )

    assert title.startswith("Result BE/BAR:")
    assert published == "2026-12-22"
    assert pdfs == ["https://portal.tu.edu.np/downloads/result.pdf"]


def test_manual_notice_url_requires_a_notice_detail_page():
    url = "https://exam.ioe.tu.edu.np/notices/16783"
    assert validate_notice_url(url) == url
    with pytest.raises(MonitorError, match="detail page"):
        validate_notice_url(
            "https://exam.ioe.tu.edu.np/notices?title=BE&notice_type=930"
        )


def test_title_matching_requires_year_part_and_relevant_computer_branch():
    assert title_matches_target(
        "Result BE/BAR: COMP III Year II Part 2083 (Back)", "back"
    )
    assert title_matches_target("III Year II Part (Back)", "back")
    assert not title_matches_target(
        "Result BE/BAR: CIVL III Year II Part (Back)", "back"
    )
    assert title_matches_target(
        "Result BE/BAR: BCT IV Year I Part (Regular)", "regular"
    )
    assert not title_matches_target("BCT IV Year II Part (Regular)", "regular")


def test_match_roll_classifies_exact_one_digit_difference_and_no_match():
    roll = "8" * 7
    near_roll = roll[:-1] + "9"
    high_confidence_words = [OCRWord(roll, 92.0)]
    low_confidence_words = [OCRWord(roll, 22.0)]
    near_words = [OCRWord(near_roll, 91.0)]

    assert match_roll(f"Roll {roll}", roll, high_confidence_words) == "exact"
    assert match_roll(f"Roll {roll}", roll, low_confidence_words) == "possible"
    assert match_roll(f"Roll {near_roll}", roll, near_words) == "possible"
    assert match_roll(f"Roll {roll}0", roll, [OCRWord(roll + "0", 95.0)]) is None
    assert match_roll(f"X{roll}", roll, [OCRWord(f"X{roll}", 95.0)]) is None
    assert match_roll(
        "No readable digits",
        roll,
        [OCRWord("", 0.0, orientation_uncertain=True)],
    ) == "possible"
    assert match_roll("No OCR words", roll, []) == "possible"


@pytest.mark.parametrize("fail_osd", [True, False])
def test_ocr_pdf_rotates_to_best_orientation_when_osd_is_uncertain(
    monkeypatch, fail_osd
):
    import monitor

    document = fitz.open()
    document.new_page(width=200, height=100)
    pdf = document.tobytes()
    document.close()

    def raise_osd_error(*_args, **_kwargs):
        raise monitor.pytesseract.TesseractError(1, "orientation unavailable")

    def osd_low_confidence(*_args, **_kwargs):
        return {"rotate": 0, "orientation_conf": 0}

    def orientation_sensitive_ocr(image):
        confidence = "90" if image.height > image.width else "10"
        return {"text": ["recognized"], "conf": [confidence]}

    monkeypatch.setattr(
        monitor.pytesseract,
        "image_to_osd",
        raise_osd_error if fail_osd else osd_low_confidence,
    )
    monkeypatch.setattr(monitor, "_ocr_data", orientation_sensitive_ocr)

    page_number, photo, _text, words = next(monitor.ocr_pdf(pdf))
    with Image.open(BytesIO(photo)) as rendered:
        assert page_number == 1
        assert rendered.height > rendered.width
    assert match_roll("", "8" * 7, words) == "possible"


class TelegramCapture:
    def __init__(self):
        self.messages = []
        self.photos = []

    def send_text(self, text):
        self.messages.append(text)

    def send_photo(self, photo, caption):
        self.photos.append((photo, caption))


def _monitor(state, telegram, path):
    return ResultMonitor(
        session=object(),
        telegram=telegram,
        state=state,
        back_roll="8" * 7,
        regular_roll="6" * 7,
        state_path=path,
    )


def test_first_run_marks_existing_notices_seen_and_sends_one_setup_message(
    tmp_path,
):
    notice = Notice(
        "41",
        "An existing result notice",
        "2026-12-24",
        "https://exam.ioe.tu.edu.np/notices/41",
    )
    state_path = tmp_path / "state.json"
    telegram = TelegramCapture()
    monitor = _monitor(load_state(state_path), telegram, state_path)

    monitor.initialize([notice])
    monitor.send_setup_test()

    persisted = load_state(state_path)
    assert persisted["seen_notice_ids"] == [notice.notice_id]
    assert persisted["notices"] == {}
    assert telegram.messages == [
        "IOE result monitor is set up. Test message delivered."
    ]


def test_removed_seen_id_alerts_once_across_persisted_runs(tmp_path):
    notice = Notice(
        "42",
        "Result BE/BAR: COMP III Year II Part (Back)",
        "2026-12-24",
        "https://exam.ioe.tu.edu.np/notices/42",
    )
    baseline_path = tmp_path / "baseline.json"
    baseline = load_state(baseline_path)
    baseline["initialized"] = True
    baseline["seen_notice_ids"] = [notice.notice_id]
    save_state(baseline, baseline_path)

    state_path = tmp_path / "temporary-state.json"
    temporary_state = json.loads(baseline_path.read_text(encoding="utf-8"))
    temporary_state["seen_notice_ids"].remove(notice.notice_id)
    save_state(temporary_state, state_path)

    telegram = TelegramCapture()
    monitor = _monitor(load_state(state_path), telegram, state_path)
    monitor.announce_new_notices([notice])
    monitor.announce_new_notices([notice])

    assert len(telegram.messages) == 1
    assert telegram.messages[0].startswith("HIGH PRIORITY - ")
    persisted = load_state(state_path)
    assert persisted["notices"][notice.notice_id]["alert_sent"] is True
    assert "8" * 7 not in json.dumps(persisted)


def test_unexpected_notice_title_is_still_scanned(tmp_path, monkeypatch):
    notice = Notice(
        "43",
        "An unexpected title",
        "2026-12-24",
        "https://exam.ioe.tu.edu.np/notices/43",
    )
    state_path = tmp_path / "state.json"
    state = load_state(state_path)
    telegram = TelegramCapture()
    monitor = _monitor(state, telegram, state_path)

    class DetailSession:
        def get(self, url, **_kwargs):
            if url == notice.url:
                return FakeResponse(
                    content=DETAIL_HTML.encode(), text=DETAIL_HTML
                )
            return FakeResponse(content=b"%PDF test")

    scanned = []

    def fake_ocr(_pdf):
        scanned.append(True)
        yield 1, b"page-image", "OCR readable", [OCRWord("readable", 95.0)]

    monitor.session = DetailSession()
    monkeypatch.setattr("monitor.ocr_pdf", fake_ocr)
    monitor.announce_new_notices([notice])
    monitor.process_pending_notices()

    assert scanned == [True]
    assert all("HIGH PRIORITY" not in msg for msg in telegram.messages[:1])
    assert len([msg for msg in telegram.messages if "Not found by OCR" in msg]) == 2
    assert load_state(state_path)["notices"][notice.notice_id]["pdf_checks"]


class FakeResponse:
    def __init__(
        self,
        content=b"",
        text="",
        status_code=200,
        payload=None,
    ):
        self.content = content
        self.text = text
        self.status_code = status_code
        self.payload = payload or {"ok": True}
        self.headers = {}

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}")

    def iter_content(self, chunk_size):
        yield self.content

    def json(self):
        return self.payload

    def close(self):
        pass


def test_fetch_retries_a_transient_stream_failure(monkeypatch):
    class FlakySession:
        calls = 0

        def get(self, *_args, **_kwargs):
            self.calls += 1
            if self.calls == 1:
                raise requests.ConnectionError("transient")
            return FakeResponse(content=b"PDF")

    monkeypatch.setattr("monitor.time.sleep", lambda _seconds: None)
    session = FlakySession()

    assert fetch_bytes(session, "https://portal.tu.edu.np/result.pdf") == b"PDF"
    assert session.calls == 2


def test_zero_notice_page_is_an_error(tmp_path):
    class EmptySession:
        def get(self, *_args, **_kwargs):
            return FakeResponse(content=b"<html><body>No notice cards</body></html>")

    monitor = _monitor(load_state(tmp_path / "state.json"), TelegramCapture(), tmp_path / "state.json")
    monitor.session = EmptySession()

    with pytest.raises(MonitorError, match="zero notices"):
        monitor.get_notices()


def test_telegram_retries_rate_limit_but_not_ambiguous_server_error(
    monkeypatch,
):
    class SequenceSession:
        def __init__(self, responses):
            self.responses = list(responses)
            self.calls = 0
            self.accepted = 0

        def post(self, *_args, **_kwargs):
            self.calls += 1
            response = self.responses.pop(0)
            if response.status_code < 400 and response.payload.get("ok"):
                self.accepted += 1
            return response

    monkeypatch.setattr("monitor.time.sleep", lambda _seconds: None)
    limited = SequenceSession(
        [
            FakeResponse(
                status_code=429,
                payload={"ok": False, "parameters": {"retry_after": 0}},
            ),
            FakeResponse(payload={"ok": True}),
        ]
    )
    Telegram("x", "chat", limited).send_text("test")
    assert (limited.calls, limited.accepted) == (2, 1)

    ambiguous = SequenceSession([FakeResponse(status_code=500)])
    with pytest.raises(requests.HTTPError):
        Telegram("x", "chat", ambiguous).send_text("test")
    assert ambiguous.calls == 1


def test_failed_notice_alert_is_retried_without_repeating_confirmed_alert(
    tmp_path,
):
    notice = Notice(
        "44",
        "An unexpected title",
        "2026-12-24",
        "https://exam.ioe.tu.edu.np/notices/44",
    )
    state_path = tmp_path / "state.json"
    state = load_state(state_path)

    class FailsBeforeDelivery(TelegramCapture):
        def __init__(self):
            super().__init__()
            self.fail = True

        def send_text(self, text):
            if self.fail:
                self.fail = False
                raise requests.ConnectTimeout("not delivered")
            super().send_text(text)

    telegram = FailsBeforeDelivery()
    monitor = _monitor(state, telegram, state_path)
    with pytest.raises(MonitorError, match="unsent"):
        monitor.announce_new_notices([notice])
    save_state(state, state_path)

    retry = _monitor(load_state(state_path), telegram, state_path)
    retry.announce_new_notices([notice])
    retry.announce_new_notices([notice])
    assert len(telegram.messages) == 1


def test_download_and_ocr_failures_never_send_not_found(tmp_path, monkeypatch):
    notice = Notice(
        "42",
        "Unexpected result title",
        "2026-12-24",
        "https://exam.ioe.tu.edu.np/notices/42",
    )
    state = load_state(tmp_path / "state.json")
    state["notices"][notice.notice_id] = {
        "title": notice.title,
        "published": notice.published,
        "url": notice.url,
        "alert_sent": True,
        "pdf_checks": {},
    }

    class FailedDownload:
        def get(self, *_args, **_kwargs):
            raise requests.ConnectionError("offline")

    telegram = TelegramCapture()
    monitor = _monitor(state, telegram, tmp_path / "state.json")
    monitor.session = FailedDownload()
    with pytest.raises(MonitorError):
        monitor.process_pending_notices()
    assert not any("Not found" in message for message in telegram.messages)

    class DetailSession:
        def get(self, url, **_kwargs):
            if url == notice.url:
                return FakeResponse(
                    content=DETAIL_HTML.encode(), text=DETAIL_HTML
                )
            return FakeResponse(content=b"%PDF test")

    monitor.session = DetailSession()
    monkeypatch.setattr(
        "monitor.ocr_pdf",
        lambda _pdf: (_ for _ in ()).throw(MonitorError("injected OCR failure")),
    )
    with pytest.raises(MonitorError):
        monitor.process_pending_notices()
    assert not any("Not found" in message for message in telegram.messages)


def test_manual_ocr_test_does_not_change_state(tmp_path, monkeypatch):
    from monitor import run_manual_test

    monkeypatch.chdir(tmp_path)
    state_path = tmp_path / "state.json"
    save_state(load_state(state_path), state_path)
    before = state_path.read_bytes()
    roll = "8" * 7

    class ManualSession:
        def get(self, url, **_kwargs):
            if url.endswith("/notices/16783"):
                return FakeResponse(text=DETAIL_HTML)
            return FakeResponse(content=b"%PDF test")

    def fake_ocr(_pdf):
        yield 1, b"image", f"Roll {roll}", [OCRWord(roll, 95.0)]

    monkeypatch.setattr("monitor.ocr_pdf", fake_ocr)
    telegram = TelegramCapture()
    run_manual_test(
        ManualSession(),
        telegram,
        "https://exam.ioe.tu.edu.np/notices/16783",
        roll,
    )

    assert state_path.read_bytes() == before
    assert len(telegram.photos) == 1


def test_daily_alive_and_end_date_notifications_are_once_only(tmp_path):
    telegram = TelegramCapture()
    state_path = tmp_path / "state.json"
    monitor = _monitor(load_state(state_path), telegram, state_path)
    from datetime import date, datetime, timezone

    morning_nepal = datetime(2026, 12, 24, 2, 15, tzinfo=timezone.utc)
    monitor.send_daily_alive(morning_nepal)
    monitor.send_daily_alive(morning_nepal)
    assert telegram.messages.count("IOE result monitor is still running.") == 1

    after_end = datetime(2027, 1, 15, 18, 15, tzinfo=timezone.utc)
    end_date = date(2027, 1, 15)
    assert notify_after_end_date(monitor.state, telegram, end_date, after_end, state_path)
    assert notify_after_end_date(monitor.state, telegram, end_date, after_end, state_path)
    assert sum("stopped after END_DATE" in m for m in telegram.messages) == 1


def test_failure_alert_occurs_on_third_run_and_is_rate_limited(tmp_path):
    from datetime import datetime, timedelta, timezone

    telegram = TelegramCapture()
    state = load_state(tmp_path / "state.json")
    now = datetime(2026, 12, 24, 15, tzinfo=timezone.utc)
    path = tmp_path / "state.json"
    _record_failure(state, telegram, now, path)
    _record_failure(state, telegram, now, path)
    assert not telegram.messages
    _record_failure(state, telegram, now, path)
    _record_failure(state, telegram, now + timedelta(hours=1), path)
    assert len(telegram.messages) == 1
    _record_failure(state, telegram, now + timedelta(hours=6), path)
    assert len(telegram.messages) == 2
