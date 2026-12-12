"""Read and validate numbered image sequences stored in dataset ZIPs."""

import hashlib
import re
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

from PIL import Image, ImageOps

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


@dataclass(frozen=True)
class Frame:
    number: int
    member: str


def verify_archive(path: Path, expected_md5: str) -> str:
    with path.open("rb") as stream:
        checksum = hashlib.file_digest(stream, "md5").hexdigest()
    if checksum != expected_md5:
        raise ValueError(f"Archive MD5 {checksum} does not match {expected_md5} for {path.name}")
    return checksum


def read_numbered_pair(
    archive: ZipFile, reference_label: str, query_label: str, expected_count: int
) -> tuple[list[Frame], list[Frame]]:
    reference_key = reference_label.lower().replace(" ", "")
    query_key = query_label.lower().replace(" ", "")
    sequences: dict[str, dict[int, Frame]] = {reference_key: {}, query_key: {}}
    for member in archive.infolist():
        path = PurePosixPath(member.filename)
        if member.is_dir() or path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        if "__MACOSX" in path.parts or path.name.startswith("._"):
            continue
        sequence = re.sub(r"[^a-z]", "", path.parent.name.lower())
        if sequence not in sequences:
            continue

        number_match = re.search(r"\d+$", path.stem)
        if not number_match:
            raise ValueError(f"Cannot read the frame number from {member.filename}")
        number = int(number_match.group())
        if number in sequences[sequence]:
            raise ValueError(f"Duplicate frame {number} in {sequence}")
        sequences[sequence][number] = Frame(number, member.filename)

    reference = sequences[reference_key]
    query = sequences[query_key]
    if reference.keys() != query.keys():
        raise ValueError(
            f"Frame sets differ. {reference_label} only: {sorted(reference.keys() - query.keys())[:10]}. "
            f"{query_label} only: {sorted(query.keys() - reference.keys())[:10]}."
        )
    numbers = sorted(reference)
    if len(numbers) != expected_count or numbers[-1] - numbers[0] != expected_count - 1:
        raise ValueError(f"Expected {expected_count} consecutive matching {reference_label} and {query_label} frames")
    return [reference[number] for number in numbers], [query[number] for number in numbers]


def decode_image(payload: bytes) -> Image.Image:
    with Image.open(BytesIO(payload)) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def read_image(archive: ZipFile, frame: Frame) -> Image.Image:
    try:
        return decode_image(archive.read(frame.member))
    except OSError as error:
        raise ValueError(f"Cannot decode image {frame.member}") from error
