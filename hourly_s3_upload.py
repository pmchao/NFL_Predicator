
import argparse
import logging
from datetime import datetime
from pathlib import Path

import boto3
from botocore.exceptions import BotoCoreError, ClientError


# AWS configuration
BUCKET_NAME = "pnc-nfl-data-2026"

# Local folder containing the six CSV files
CSV_FOLDER = Path.home() / "Desktop" / "games"

# 24-hour clock: 0 = midnight, 13 = 1 PM
SCHEDULE = {
    13: "games_1.csv",
    14: "games_2.csv",
    15: "games_3.csv",
    16: "games_4.csv",
    17: "games_5.csv",
    18: "games_6.csv",
    19: "games_1.csv",
    20: "games_2.csv",
    21: "games_3.csv",
    22: "games_4.csv",
    23: "games_5.csv",
     0: "games_6.csv",
}

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)


def upload_csv(hour=None):
    if hour is None:
        hour = datetime.now().hour

    filename = SCHEDULE.get(hour)

    if filename is None:
        logging.info("No upload scheduled for hour %02d", hour)
        return True

    file_path = CSV_FOLDER / filename

    if not file_path.is_file():
        logging.error("File not found: %s", file_path)
        return False

    try:
        s3 = boto3.client("s3")

        logging.info("Uploading %s", filename)

        # Preserve the original CSV filename in S3
        s3.upload_file(
            str(file_path),
            BUCKET_NAME,
            filename
        )

        logging.info("Upload successful!")
        logging.info("Source file: %s", filename)
        logging.info("S3 bucket: %s", BUCKET_NAME)
        logging.info("S3 object: %s", filename)

        return True

    except (ClientError, BotoCoreError, OSError):
        logging.exception("Upload failed")
        return False


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--test-hour",
        type=int,
        choices=range(24),
        metavar="0-23",
        help="Simulate a scheduled hour and perform its upload"
    )

    args = parser.parse_args()

    success = upload_csv(args.test_hour)
    raise SystemExit(0 if success else 1)
