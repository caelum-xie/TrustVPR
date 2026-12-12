"""Read Nordland-Part-2020 and export its fixed route split and alignment sheet."""

import argparse
import csv
import json
from pathlib import Path
from zipfile import BadZipFile, ZipFile

from .alignment import write_contact_sheet
from .image_archive import Frame, read_numbered_pair, verify_archive

DATASET_DOI = "10.5281/zenodo.4016653"
ORIGINAL_ARCHIVE_MD5 = "3127c5965bd4d1f3a1ef8ee49285fbb9"
DEFAULT_ARCHIVE = Path("data/nordland-part-2020.zip")
FRAME_COUNT = 1750
MATCHING_TOLERANCE = 2
NL_EXPERIMENTS = {"NL1": ("Summer", "Winter"), "NL2": ("Winter", "Summer")}
# Hold out the earlier route and keep the long station stop in one split.
# The slices use zero-based positions in the sorted route, independent of the filename's start ID.
ROUTE_SPLITS = {
    "test": slice(0, 340),
    "buffer_test_validation": slice(340, 365),
    "validation": slice(365, 705),
    "buffer_validation_train": slice(705, 730),
    "train": slice(730, 1750),
}
ALIGNMENT_ROWS = (0, 200, 339, 365, 550, 704, 730, 1000, 1045, 1500, 1650, 1749)


def read_sequences(archive: ZipFile, experiment: str) -> tuple[list[Frame], list[Frame]]:
    reference, query = NL_EXPERIMENTS[experiment]
    return read_numbered_pair(archive, reference, query, expected_count=FRAME_COUNT)


def prepare(archive_path: Path, output_dir: Path) -> dict:
    checksum = verify_archive(archive_path, ORIGINAL_ARCHIVE_MD5)
    output_dir.mkdir(parents=True, exist_ok=True)
    with ZipFile(archive_path) as archive:
        summer, winter = read_sequences(archive, "NL1")
        samples = write_contact_sheet(
            output_dir / "frame_alignment.png", archive, summer, winter, ALIGNMENT_ROWS,
            title="Nordland-Part-2020 | Summer and winter frame alignment",
            subtitle="Same-ID pairs sampled along the route and beside the split boundaries",
            labels=("Summer", "Winter"),
        )

    with (output_dir / "split_manifest.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("route_index", "frame_id", "split", "summer_image", "winter_image"))
        for split, bounds in ROUTE_SPLITS.items():
            for position in range(bounds.start, bounds.stop):
                writer.writerow((position, summer[position].number, split, summer[position].member, winter[position].member))

    protocol = {
        "dataset_doi": DATASET_DOI,
        "archive_md5": checksum,
        "frame_count_per_season": len(summer),
        "matching_rule": "Same filename frame ID; candidates within the tolerance count as hits.",
        "matching_tolerance_frames": MATCHING_TOLERANCE,
        "alignment_sample_frame_ids": samples,
        "split_ratios_excluding_buffers": {"train": 0.6, "validation": 0.2, "test": 0.2},
        "splits": {
            split: {
                "route_index_range_inclusive": [bounds.start, bounds.stop - 1],
                "frame_id_range_inclusive": [summer[bounds.start].number, summer[bounds.stop - 1].number],
                "frame_pairs": bounds.stop - bounds.start,
            }
            for split, bounds in ROUTE_SPLITS.items()
        },
    }
    (output_dir / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
    return protocol


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--output", type=Path, default=Path("results/nordland"))
    args = parser.parse_args()
    try:
        protocol = prepare(args.archive, args.output)
    except (OSError, BadZipFile, ValueError) as error:
        parser.exit(1, f"Nordland preparation failed: {error}\n")
    print(f"Verified {protocol['frame_count_per_season']} paired frame IDs.")
    print(f"Protocol and alignment samples: {args.output.resolve()}")


if __name__ == "__main__":
    main()
