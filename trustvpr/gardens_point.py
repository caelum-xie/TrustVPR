"""Gardens Point sequence pairs and archive metadata."""

from pathlib import Path
from zipfile import ZipFile

from .image_archive import Frame, read_image as read_image, read_numbered_pair

DATASET_DOI = "10.5281/zenodo.4590133"
ORIGINAL_ARCHIVE_MD5 = "1284fe9747dd5cb3e6c3358b37ae361f"
DEFAULT_ARCHIVE = Path("data/GardensPointWalking.zip")
MATCHING_TOLERANCE = 2
GP_EXPERIMENTS = {
    "GP1": ("Day Right", "Day Left"),
    "GP2": ("Day Right", "Night Right"),
    "GP3": ("Day Left", "Night Right"),
}


def read_sequences(archive: ZipFile, experiment: str) -> tuple[list[Frame], list[Frame]]:
    reference_label, query_label = GP_EXPERIMENTS[experiment]
    return read_numbered_pair(archive, reference_label, query_label, expected_count=200)
