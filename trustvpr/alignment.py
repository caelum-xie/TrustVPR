"""Render paired-frame contact sheets for a visual alignment check."""

from collections.abc import Sequence
from pathlib import Path
from zipfile import ZipFile

from PIL import Image, ImageDraw, ImageFont, ImageOps

from .image_archive import Frame, read_image


def write_contact_sheet(
    output: Path,
    archive: ZipFile,
    reference: list[Frame],
    queries: list[Frame],
    sample_rows: Sequence[int],
    *,
    title: str,
    subtitle: str,
    labels: tuple[str, str],
) -> list[int]:
    thumbnail_size = (258, 148)
    panel_width, panel_height = 540, 204
    margin, gutter, top = 24, 16, 92
    canvas = Image.new(
        "RGB",
        (2 * panel_width + 2 * margin + gutter, ((len(sample_rows) + 1) // 2) * (panel_height + gutter) + top + 8),
        "#edf2f6",
    )
    draw = ImageDraw.Draw(canvas)
    title_font = ImageFont.load_default(size=27)
    label_font = ImageFont.load_default(size=16)
    draw.text((margin, 18), title, font=title_font, fill="#142739")
    draw.text((margin, 57), subtitle, font=label_font, fill="#43566a")

    for panel, row in enumerate(sample_rows):
        x = margin + (panel % 2) * (panel_width + gutter)
        y = top + (panel // 2) * (panel_height + gutter)
        draw.rounded_rectangle((x, y, x + panel_width, y + panel_height), radius=8, fill="white")
        draw.text((x + 8, y + 8), f"Frame {queries[row].number:03d}", font=label_font, fill="#142739")
        for column, (label, frame) in enumerate(zip(labels, (reference[row], queries[row]), strict=True)):
            left = x + 8 + column * (thumbnail_size[0] + 8)
            tile = ImageOps.pad(read_image(archive, frame), thumbnail_size, color="#101922")
            canvas.paste(tile, (left, y + 31))
            draw.text((left, y + 182), label, font=label_font, fill="#43566a")

    canvas.save(output)
    return [queries[row].number for row in sample_rows]
