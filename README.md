# IOE Result Monitor

Checks the first two pages of the IOE BE results notices every 5 minutes,
alerts a Telegram chat about new notices, and OCR-checks every PDF linked by
each new notice for two roll numbers. OCR notifications are not a pass/fail
determination; manually verify all results against the official PDF.

## Setup

1. Add these files to the GitHub repository and enable Actions. The workflow
   needs `contents: write` to persist its non-secret `state.json`.
2. Create a Telegram bot with BotFather, start a chat with it, and obtain the
   chat ID.
3. Add repository Actions secrets:
   - `TELEGRAM_BOT_TOKEN`
   - `TELEGRAM_CHAT_ID`
   - `ROLL_BACK` (digits only)
   - `ROLL_REGULAR` (digits only)
4. Optionally add the Actions repository variable `END_DATE`. It defaults to
   `2027-01-15`; monitoring stops after that date in Nepal time and sends one
   final Telegram notification.
5. Wait for the first scheduled run. It marks current notices as already seen
   and sends a Telegram setup test; subsequent runs alert on new IDs and check
   their PDFs.

Scheduled runs are offset from the top of the hour and occur every 5 minutes
in UTC. The daily
"still running" notification is sent on the first run after 8 AM Nepal time.
After END_DATE, the workflow may continue to start, but the monitor will not
fetch or check notices.

## Manual OCR test

Use **Actions → IOE result monitor → Run workflow** and provide both `notice_url`
and `test_roll`. `notice_url` must be a single notice detail page such as
`https://exam.ioe.tu.edu.np/notices/16783`, not the notices list URL. It
downloads and OCR-checks every PDF on that notice, sends test findings to
Telegram, and does not read or modify `state.json`. Inputs and workflow runs may
be visible to repository readers; do not enter a real target roll in a public
repository's manual-run input.

## Running locally

Install Python 3.12+, Tesseract OCR, and the dependencies:

```powershell
python -m pip install -r requirements.txt
```

On Windows, the monitor finds Tesseract under `C:\Program Files\Tesseract-OCR`
automatically. If it is installed elsewhere, set `TESSERACT_CMD` to the full
path to `tesseract.exe`.

Set `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID`, `ROLL_BACK`, and `ROLL_REGULAR`
in the local environment, then run:

```powershell
python monitor.py
```

To try a notice without changing local state, set both `MANUAL_NOTICE_URL` and
`MANUAL_TEST_ROLL` and run the same command. Do not commit credentials, roll
numbers, OCR page images, or downloaded PDFs. `state.json` contains notice IDs,
check statuses, and notification bookkeeping only; no roll values or OCR text.

## Validation and limitations

Run parser/matching tests with `python -m pytest -q`. The parser follows the
observed live structure: list cards use `.notices-warpper.rec-post` and
`.recent-post-wrapper`; detail title/date/PDF anchors are inside
`section.detail-page .detail-page-inner`.

The site and sample notice were reachable from the development machine. That
does not prove reachability from GitHub-hosted runners; the first Actions run
will establish whether GitHub's network can access the IOE and TU portal hosts.
Pages with low-confidence OCR, no recognized words, or ambiguous orientation
are sent as "POSSIBLE, check manually" with the page image, not as a negative
result. If orientation detection fails, the monitor compares OCR confidence
across rotated page images before choosing the image to send.
