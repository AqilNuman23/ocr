"""Generate fictional card-like images with automatic COCO box annotations.

The layouts are deliberately simplified. Every card is marked SYNTHETIC, uses a
drawn silhouette instead of a face, and carries an ID number whose birth-place
code is never issued, so no output can match a real person's number.
"""
import argparse
import json
import os
import random
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from region_detector import LABELS

CARD_W, CARD_H = 1000, 630
UNISSUED_PLACE_CODES = ("00", "17", "18", "19", "20")
FONT_DIRS = (Path("C:/Windows/Fonts"), Path("/usr/share/fonts/truetype/dejavu"))
FONT_NAMES = (
    "arial.ttf", "arialbd.ttf", "calibri.ttf", "calibrib.ttf", "segoeui.ttf",
    "tahoma.ttf", "trebuc.ttf", "verdana.ttf", "DejaVuSans.ttf", "DejaVuSans-Bold.ttf",
)

GIVEN = ("AMINAH", "FARID", "HAZIQ", "NURUL", "SITI", "AZLAN", "MEI LING", "WEI JIE", "KAVITHA",
         "ARJUN", "PRIYA", "JENIFER", "RAYMOND", "ZULKIFLI", "SOFEA", "DANIAL")
FAMILY = ("BIN RAHMAN", "BINTI ISMAIL", "BIN ABDULLAH", "BINTI YUSOF", "A/L SUBRAMANIAM",
          "A/P RAJENDRAN", "TAN", "LIM", "WONG", "ANAK JUGAH", "BIN MOHD SALLEH")
STREETS = ("JALAN CONTOH", "LORONG REKAAN", "JALAN SAMPEL", "PERSIARAN FIKSYEN", "JALAN UJIAN")
AREAS = ("TAMAN CONTOH", "KAMPUNG REKAAN", "BANDAR SAMPEL", "TAMAN FIKSYEN", "SEKSYEN 99")
TOWNS = (("40000 SHAH ALAM", "SELANGOR"), ("80000 JOHOR BAHRU", "JOHOR"), ("30000 IPOH", "PERAK"),
         ("93000 KUCHING", "SARAWAK"), ("88000 KOTA KINABALU", "SABAH"), ("75000 MELAKA", "MELAKA"))
CLASSES = ("D", "DA", "B2", "B2 D", "B2 DA", "B D", "D E")


def available_fonts():
    fonts = [str(d / n) for d in FONT_DIRS for n in FONT_NAMES if (d / n).exists()]
    if not fonts:
        raise SystemExit(f"No usable fonts found in: {', '.join(map(str, FONT_DIRS))}")
    return fonts


class Card:
    """A card canvas that records the box of each labelled region."""

    def __init__(self, rng, fonts, label, tint):
        self.rng = rng
        self.label = label
        self.boxes = {}
        base = np.array(tint, dtype=np.float32)
        ramp = np.linspace(-14, 14, CARD_W, dtype=np.float32)[None, :, None] * rng.choice((-1, 1))
        canvas = np.clip(np.full((CARD_H, CARD_W, 3), base) + ramp, 0, 255).astype(np.uint8)
        self.image = Image.fromarray(canvas)
        self.draw = ImageDraw.Draw(self.image)
        self.font_path = rng.choice(fonts)
        self.ink = tuple(rng.randint(5, 60) for _ in range(3))
        pattern = tuple(int(c * 0.93) for c in tint)
        step = rng.randint(24, 50)
        for offset in range(-CARD_H, CARD_W, step):
            self.draw.line((offset, 0, offset + CARD_H, CARD_H), fill=pattern, width=2)

    def text(self, xy, value, size, label=None, max_width=None):
        font = ImageFont.truetype(self.font_path, size)
        while max_width and size > 14 and max(map(font.getlength, value.split("\n"))) > max_width:
            size -= 1
            font = ImageFont.truetype(self.font_path, size)
        self.draw.multiline_text(xy, value, font=font, fill=self.ink, spacing=8)
        box = self.draw.multiline_textbbox(xy, value, font=font, spacing=8)
        if label:
            self.boxes[label] = box
        return box[3]

    def portrait(self, x, y, w, h):
        rng = self.rng
        photo = Image.new("RGB", (w, h), tuple(rng.randint(150, 235) for _ in range(3)))
        draw = ImageDraw.Draw(photo)
        skin = rng.choice(((205, 165, 130), (165, 120, 85), (230, 195, 165), (120, 85, 60)))
        clothes = tuple(rng.randint(20, 200) for _ in range(3))
        cx = w // 2 + rng.randint(-8, 8)
        draw.ellipse((cx - w * .42, h * .68, cx + w * .42, h * 1.3), fill=clothes)
        draw.ellipse((cx - w * .26, h * .14, cx + w * .26, h * .74), fill=(25, 20, 20))
        draw.ellipse((cx - w * .21, h * .22, cx + w * .21, h * .74), fill=skin)
        self.image.paste(photo, (x, y))
        self.boxes["portrait"] = (x, y, x + w, y + h)
        return photo

    def ghost(self, photo, x, y, w=95, h=118):
        """Blend a small, faded copy of the portrait into the card."""
        small = photo.resize((w, h)).convert("L").convert("RGB")
        area = (x, y, x + w, y + h)
        self.image.paste(Image.blend(self.image.crop(area), small, self.rng.uniform(.3, .65)), (x, y))
        self.boxes["ghost_portrait"] = area

    def logo(self, x, y, w, h):
        """Draw an abstract emblem; no official logo is reproduced."""
        colours = [tuple(self.rng.randint(20, 210) for _ in range(3)) for _ in range(2)]
        self.draw.ellipse((x, y, x + w, y + h), fill=colours[0])
        sides = self.rng.randint(3, 7)
        self.draw.regular_polygon((x + w / 2, y + h / 2, h * .36), sides, fill=colours[1])
        self.boxes["logo"] = (x, y, x + w, y + h)

    def flag(self, x, y, w=112, h=63):
        """Draw a simplified Malaysian flag."""
        stripe = h / 14
        for index in range(14):
            colour = (195, 40, 45) if index % 2 == 0 else (245, 245, 245)
            self.draw.rectangle((x, y + index * stripe, x + w, y + (index + 1) * stripe), fill=colour)
        blue, yellow = (30, 45, 120), (250, 205, 40)
        self.draw.rectangle((x, y, x + w * .5, y + stripe * 8), fill=blue)
        self.draw.ellipse((x + w * .08, y + h * .1, x + w * .29, y + h * .47), fill=yellow)
        self.draw.ellipse((x + w * .13, y + h * .13, x + w * .31, y + h * .44), fill=blue)
        self.draw.regular_polygon((x + w * .35, y + h * .285, h * .13), 6, fill=yellow)
        self.boxes["flag"] = (x, y, x + w, y + h)

    def finish(self):
        self.text((self.rng.randint(20, 700), CARD_H - 32), "SYNTHETIC - NOT A DOCUMENT", 18)
        self.boxes[self.label] = (0, 0, CARD_W, CARD_H)
        return np.array(self.image)[:, :, ::-1].copy(), self.boxes


def fake_person(rng):
    ic = (f"{rng.randint(0, 99):02d}{rng.randint(1, 12):02d}{rng.randint(1, 28):02d}"
          f"-{rng.choice(UNISSUED_PLACE_CODES)}-{rng.randint(0, 9999):04d}")
    family = rng.choice(FAMILY)
    given = " ".join(rng.sample(GIVEN, rng.choice((1, 1, 2))))
    name = f"{family} {given}" if family in ("TAN", "LIM", "WONG") else f"{given} {family}"
    if len(name) > 20 and rng.random() < .6:
        cut = name.rfind(" ", 0, 20)
        name = f"{name[:cut]}\n{name[cut + 1:]}"
    town, state = rng.choice(TOWNS)
    lines = [f"{rng.choice(('NO', 'LOT', 'NO.'))} {rng.randint(1, 299)}", rng.choice(STREETS)
             + f" {rng.randint(1, 30)}", rng.choice(AREAS), town, state]
    if rng.random() < .4:
        lines[0:2] = [f"{lines[0]} {lines[1]}"]
    return ic, name, "\n".join(lines)


def draw_mykad(rng, fonts):
    ic, name, address = fake_person(rng)
    card = Card(rng, fonts, "mykad", (rng.randint(150, 205), rng.randint(195, 225), rng.randint(215, 245)))
    left = rng.randint(30, 60)
    card.text((left, rng.randint(18, 34)), "KAD PENGENALAN\nMALAYSIA", rng.randint(28, 36),
              "card_title", max_width=430)
    card.logo(rng.randint(505, 540), rng.randint(20, 40), rng.randint(60, 110), 62)
    y = card.text((left, rng.randint(118, 140)), ic, rng.randint(38, 50), "id_number")
    y += rng.randint(18, 34)
    card.draw.rounded_rectangle((left + 30, y, left + 160, y + 105), 14, fill=(205, 175, 95),
                                outline=(120, 95, 40), width=3)
    card.boxes["chip"] = (left + 30, y, left + 160, y + 105)
    y = card.text((left, max(y + 125, 335)), name, rng.randint(26, 33), "name", max_width=560)
    card.text((left, y + rng.randint(12, 24)), address, rng.randint(19, 24), "address", max_width=560)
    px = rng.randint(660, 700)
    photo = card.portrait(px, rng.randint(110, 150), rng.randint(230, 265), rng.randint(300, 335))
    card.ghost(photo, rng.randint(510, 550), rng.randint(180, 205))
    card.flag(px + rng.randint(0, 130), rng.randint(16, 34))
    card.text((px, 500), "WARGANEGARA", 24, "citizenship")
    islam = rng.random() < .5
    if islam:
        card.text((px, 538), "ISLAM", 22, "religion")
    card.text((px + (105 if islam else 0), 538), rng.choice(("LELAKI", "PEREMPUAN")), 22, "gender")
    return card.finish()


def draw_license(rng, fonts):
    ic, name, address = fake_person(rng)
    tint = rng.choice(((240, 225, 235), (225, 235, 245), (245, 240, 220)))
    card = Card(rng, fonts, "driving_license", tint)
    card.draw.rectangle((0, 0, CARD_W, 92), fill=tuple(int(c * .85) for c in tint))
    card.text((rng.randint(200, 260), 14), "LESEN MEMANDU\nDRIVING LICENCE   MALAYSIA", 29,
              "card_title", max_width=560)
    card.logo(rng.randint(850, 890), rng.randint(10, 18), rng.randint(60, 95), 62)
    card.flag(rng.randint(25, 60), rng.randint(10, 20))
    photo = card.portrait(rng.randint(25, 45), rng.randint(115, 145), rng.randint(215, 245), rng.randint(275, 310))
    x, caption = rng.randint(300, 330), 17
    y = card.text((x, rng.randint(106, 122)), name, rng.randint(26, 32), "name", max_width=640) + 14
    card.text((x, y), "Warganegara / Nationality", caption)
    card.text((x + 330, y), "No. Pengenalan / Identity No.", caption)
    card.text((x, y + 24), "MALAYSIA", 24, "citizenship")
    y = card.text((x + 330, y + 24), ic.replace("-", ""), rng.randint(23, 28), "id_number") + 14
    card.text((x, y), "Kelas / Class", caption)
    y = card.text((x, y + 24), rng.choice(CLASSES), rng.randint(24, 28), "license_class") + 14
    card.text((x, y), "Tempoh / Validity", caption)
    day, month, year = rng.randint(1, 28), rng.randint(1, 12), rng.randint(2015, 2027)
    validity = (f"{day:02d}/{month:02d}/{year} - "
                f"{day:02d}/{month:02d}/{year + rng.randint(1, 5)}")
    y = card.text((x, y + 24), validity, rng.randint(23, 27), "validity") + 14
    card.text((x, y), "Alamat / Address", caption)
    card.text((x, y + 24), address, rng.randint(19, 22), "address", max_width=490)
    card.ghost(photo, rng.randint(835, 870), rng.randint(400, 450))
    return card.finish()


def draw_distractor(rng, fonts):
    """A receipt- or business-card-like object that must produce no detections."""
    card = Card(rng, fonts, "none", tuple(rng.randint(170, 250) for _ in range(3)))
    y = 40
    for _ in range(rng.randint(3, 9)):
        y = card.text((rng.randint(30, 300), y), rng.choice(("INVOICE", "TOTAL RM", "TEL", "MEMBER CARD",
                      "THANK YOU", "OPEN DAILY", "TABLE")) + f" {rng.randint(1, 99999)}",
                      rng.randint(22, 48)) + 14
    return np.array(card.image)[:, :, ::-1].copy(), {}


def background(rng, nprng, width, height):
    small = nprng.integers(0, 256, (rng.randint(2, 9), rng.randint(2, 9), 3), dtype=np.uint8)
    smooth = cv2.resize(small, (width, height), interpolation=cv2.INTER_CUBIC).astype(np.float32)
    tint = np.array([rng.randint(30, 225) for _ in range(3)], dtype=np.float32)
    canvas = smooth * .3 + tint * .7 + nprng.normal(0, rng.uniform(1, 9), (height, width, 3))
    canvas = np.clip(canvas, 0, 255).astype(np.uint8)
    for _ in range(rng.randint(0, 5)):
        points = nprng.integers(0, max(width, height), (2, 2)).tolist()
        cv2.line(canvas, points[0], points[1], [rng.randint(0, 255) for _ in range(3)], rng.randint(1, 14))
    return canvas


def place_card(rng, nprng, card, boxes):
    """Warp the card onto a background and return image plus axis-aligned boxes."""
    width, height = rng.choice(((1280, 960), (1280, 720), (960, 1280), (1100, 800)))
    canvas = background(rng, nprng, width, height)
    card_w = width * rng.uniform(.6, .97)
    card_h = min(card_w * CARD_H / CARD_W, height * .95)
    card_w = card_h * CARD_W / CARD_H
    angle = np.deg2rad(rng.gauss(0, 4))
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    corners = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * (card_w / 2, card_h / 2) @ rotation.T
    corners += nprng.uniform(-.025, .025, (4, 2)) * card_w
    slack = np.maximum((np.array([width, height]) - np.ptp(corners, axis=0)) / 2, 0)
    corners += np.array([width, height]) / 2 + nprng.uniform(-1, 1, 2) * slack
    source = np.array([[0, 0], [CARD_W, 0], [CARD_W, CARD_H], [0, CARD_H]], dtype=np.float32)
    matrix = cv2.getPerspectiveTransform(source, corners.astype(np.float32))
    warped = cv2.warpPerspective(card, matrix, (width, height), flags=cv2.INTER_AREA)
    mask = cv2.warpPerspective(np.full((CARD_H, CARD_W), 255, np.uint8), matrix, (width, height))
    alpha = (mask.astype(np.float32) / 255)[..., None]
    image = (warped * alpha + canvas * (1 - alpha)).astype(np.uint8)

    placed = {}
    for label, (x1, y1, x2, y2) in boxes.items():
        points = np.array([[[x1, y1], [x2, y1], [x2, y2], [x1, y2]]], dtype=np.float32)
        points = cv2.perspectiveTransform(points, matrix)[0]
        low = np.clip(points.min(axis=0), 0, (width, height))
        high = np.clip(points.max(axis=0), 0, (width, height))
        placed[label] = [float(v) for v in (*low, *(high - low))]
    return image, placed


def degrade(rng, nprng, image):
    """Approximate phone-camera lighting, glare, blur, noise and compression."""
    height, width = image.shape[:2]
    out = image.astype(np.float32) * rng.uniform(.6, 1.2) + rng.uniform(-15, 20)
    if rng.random() < .35:
        glare = np.zeros((height, width), np.float32)
        centre = (rng.randrange(width), rng.randrange(height))
        cv2.ellipse(glare, centre, (rng.randint(40, 180), rng.randint(20, 90)), rng.randint(0, 180),
                    0, 360, 1, -1)
        out += cv2.GaussianBlur(glare, (0, 0), 35)[..., None] * rng.uniform(60, 170)
    if rng.random() < .5:
        out = cv2.GaussianBlur(out, (0, 0), rng.uniform(.4, 1.8))
    out += nprng.normal(0, rng.uniform(0, 8), out.shape)
    out = np.clip(out, 0, 255).astype(np.uint8)
    return cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, rng.randint(50, 95)])[1]


def make_sample(image_dir, seed, index):
    """Write one image and return its size and boxes; seeded per image so order never matters."""
    cv2.setNumThreads(1)  # Parallelism comes from the worker processes.
    rng, nprng = random.Random(f"{seed}-{index}"), np.random.default_rng((seed, index))
    draw = rng.choices((draw_mykad, draw_license, draw_distractor), (45, 45, 10))[0]
    image, boxes = place_card(rng, nprng, *draw(rng, available_fonts()))
    file_name = f"synthetic{index:05d}.jpg"
    (image_dir / file_name).write_bytes(degrade(rng, nprng, image).tobytes())
    return {"id": index, "file_name": file_name, "width": image.shape[1], "height": image.shape[0]}, boxes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("training/data/synthetic"))
    parser.add_argument("--count", type=int, default=1500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=max(1, min(8, (os.cpu_count() or 2) // 2)))
    args = parser.parse_args()

    if (args.output / "annotations.json").exists():
        raise SystemExit(f"{args.output} already holds a dataset; choose another --output or delete it first.")
    available_fonts()  # Fail early if no fonts are installed.
    image_dir = args.output / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    category_ids = {label: index for index, label in enumerate(LABELS, 1)}
    coco = {
        "info": {"description": "synthetic"},
        "images": [],
        "annotations": [],
        "categories": [{"id": i, "name": name} for name, i in category_ids.items()],
    }
    make = partial(make_sample, image_dir, args.seed)
    with ProcessPoolExecutor(args.workers) as pool:
        for record, boxes in pool.map(make, range(1, args.count + 1), chunksize=8):
            coco["images"].append(record)
            for label, box in boxes.items():
                coco["annotations"].append({
                    "id": len(coco["annotations"]) + 1, "image_id": record["id"],
                    "category_id": category_ids[label], "bbox": [round(v, 1) for v in box],
                    "area": round(box[2] * box[3], 1), "iscrowd": 0,
                })
    (args.output / "annotations.json").write_text(json.dumps(coco), encoding="utf-8")
    print(f"Wrote {args.count} images and {len(coco['annotations'])} boxes to {args.output}")


if __name__ == "__main__":
    main()
