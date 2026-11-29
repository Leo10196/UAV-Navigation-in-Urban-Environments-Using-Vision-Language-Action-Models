"""Exp04 leg map in Chinese and English: the 9 landmarks and 25 legs of Town10HD.

    python docs/figures/draw_exp04_figs.py OUT_DIR   (the README copies are 1600 px JPEGs of its PNGs)

Reads the committed landmark table and the top-down image (01-top.png: 380 m tall, centred on
CARLA (0, 35), +x right, +y down) and writes exp04-legs-zh.png and exp04-legs-en.png.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
TOP = ROOT/'outputs/exploration/Town10HD-20261122-234511-cb7a0d4e/01-top.png'
REGULAR = '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
BOLD = '/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc'
SIMPLIFIED_CHINESE_FACE = 2
VIEW_M, CENTRE = 380., (0., 35.)
INK, PAPER = (20, 22, 26), (250, 250, 248)


def font(size, bold=False):
    return ImageFont.truetype(BOLD if bold else REGULAR, size, index=SIMPLIFIED_CHINESE_FACE)


landmarks = json.loads((ROOT/'configs/maps/Town10HD/landmarks.json').read_text())
ANCHORS = {k: v['xy'] for k, v in landmarks['anchors'].items()}
LEGS = landmarks['legs']
TOP_IMAGE = Image.open(TOP).convert('RGB')
W = TOP_IMAGE.width
K = W/VIEW_M

# Landmark number -> anchors drawn with that number.
LANDMARK_ANCHORS = {1: ['columns'], 2: ['round'], 3: ['fountain'], 4: ['yellow-w', 'yellow-s'], 5: ['towers'],
                    6: ['lattice'], 7: ['billboard'], 8: ['bridge'], 9: ['tank']}
GROUPS = [('e', 'e1–e3', (235, 64, 52)), ('w', 'w1–w3', (60, 200, 80)), ('s', 's1–s3', (245, 190, 30)),
          ('n', 'n1–n3', (60, 140, 255)), ('c', 'c2–c3', (235, 60, 220)), ('b', 'b1–b3', (245, 245, 245)),
          ('x', 'x01–x08', (0, 215, 215))]
GROUP_COLOUR = {g: c for g, _, c in GROUPS}
# Leg-id label positions (CARLA metres), placed by eye so labels do not overlap.
LABEL_AT = {
    'e1': (52, 4), 'e2': (106, -10), 'e3': (128, -38), 'x01': (84, -10), 'x02': (114, -55),
    'w1': (0, 80), 'w2': (-56, 30), 'w3': (-70, -38), 'x03': (-30, 30), 'x04': (-50, -48),
    's1': (100, 70), 's2': (70, 124), 's3': (-14, 120), 'x05': (68, 104), 'x06': (-14, 98),
    'n1': (115, -22), 'n2': (30, -68), 'n3': (-58, -76),
    'c2': (124, 56), 'c3': (82, 138), 'x07': (132, 80), 'x08': (60, 140),
    'b1': (-76, 136), 'b2': (-124, 70), 'b3': (-60, 4),
}

TEXT = {
    'zh': {
        'metres': '{} 米',
        'title': 'Town10HD：9 处地标、25 条航段',
        'landmarks_head': '地标',
        'landmarks': {1: '白色柱廊大楼', 2: '圆形楼', 3: '带喷泉的绿地公园', 4: '海边黄色楼', 5: '灰色四塔楼',
                      6: '白色菱形网格摩天楼', 7: '屋顶有红色广告牌的楼', 8: '带顶棚的人行天桥', 9: '楼顶有水塔的砖楼'},
        'legs_head': '航段',
        'turning': '起点或拐点',
    },
    'en': {
        'metres': '{} m',
        'title': 'Town10HD: 9 landmarks, 25 legs',
        'landmarks_head': 'Landmarks',
        'landmarks': {1: 'White classical building with columns', 2: 'Round building', 3: 'Green park with a fountain',
                      4: 'Yellow building near the beach', 5: 'Grey building with four towers',
                      6: 'White diamond-lattice skyscraper', 7: 'Building with a red roof billboard',
                      8: 'Covered pedestrian bridge', 9: 'Brick building with a roof water tank'},
        'legs_head': 'Legs',
        'turning': 'Start or turning point',
    },
}


def px(x, y):
    return (W/2+(x-CENTRE[0])*K, W/2+(y-CENTRE[1])*K)


def beside(p, q, d):
    """Segment p-q shifted d pixels to the right of travel, so opposite directions sit side by side."""
    dx, dy = q[0]-p[0], q[1]-p[1]
    n = math.hypot(dx, dy) or 1
    return (p[0]-dy/n*d, p[1]+dx/n*d), (q[0]-dy/n*d, q[1]+dx/n*d)


def arrow(draw, p, q, fill, width, head=26, trim=26):
    dx, dy = q[0]-p[0], q[1]-p[1]
    n = math.hypot(dx, dy)
    ux, uy = dx/n, dy/n
    p, q = (p[0]+ux*trim, p[1]+uy*trim), (q[0]-ux*trim, q[1]-uy*trim)
    draw.line([p, (q[0]-ux*head*.8, q[1]-uy*head*.8)], fill=fill, width=width)
    draw.polygon([q, (q[0]-ux*head-uy*head*.45, q[1]-uy*head+ux*head*.45),
                  (q[0]-ux*head+uy*head*.45, q[1]-uy*head-ux*head*.45)], fill=fill)


def centred_text(draw, xy, text, fnt, fill):
    x0, y0, x1, y1 = draw.textbbox((0, 0), text, font=fnt)
    draw.text((xy[0]-(x0+x1)/2, xy[1]-(y0+y1)/2), text, font=fnt, fill=fill)


def tag(draw, xy, text, fnt, bg):
    x0, y0, x1, y1 = draw.textbbox((0, 0), text, font=fnt)
    w, h, pad = x1-x0, y1-y0, 5
    draw.rounded_rectangle([xy[0]-w/2-pad, xy[1]-h/2-pad, xy[0]+w/2+pad, xy[1]+h/2+pad], radius=6, fill=bg)
    centred_text(draw, xy, text, fnt, INK)


def scale_bar(draw, t, x0, y0, metres=50):
    length = metres*K
    draw.rectangle([x0-14, y0-56, x0+length+14, y0+20], fill=INK)
    draw.line([(x0, y0), (x0+length, y0)], fill=(255, 255, 255), width=6)
    for x in (x0, x0+length):
        draw.line([(x, y0-12), (x, y0+8)], fill=(255, 255, 255), width=4)
    draw.text((x0, y0-54), t['metres'].format(metres), font=font(26), fill=(255, 255, 255))


def map_panel(t):
    img = Image.fromarray((np.asarray(TOP_IMAGE).astype(np.float32)*.62).astype(np.uint8))
    d = ImageDraw.Draw(img)
    for leg in LEGS:
        p, q = beside(px(*ANCHORS[leg['from']]), px(*ANCHORS[leg['to']]), 7)
        arrow(d, p, q, GROUP_COLOUR[leg['id'][0]], 8)
    for v in landmarks['anchors'].values():
        if 'phrase' not in v:
            x, y = px(*v['xy'])
            d.ellipse([x-11, y-11, x+11, y+11], fill=INK, outline=(255, 255, 255), width=4)
    f = font(28, bold=True)
    for number, keys in LANDMARK_ANCHORS.items():
        for key in keys:
            x, y = px(*ANCHORS[key])
            d.ellipse([x-22, y-22, x+22, y+22], fill=(255, 255, 255), outline=INK, width=4)
            centred_text(d, (x, y), str(number), f, INK)
    f = font(26, bold=True)
    for leg in LEGS:
        tag(d, px(*LABEL_AT[leg['id']]), leg['id'], f, GROUP_COLOUR[leg['id'][0]])
    scale_bar(d, t, 60, W-60)
    return img


def legend_panel(t, height, width=820):
    panel = Image.new('RGB', (width, height), PAPER)
    d = ImageDraw.Draw(panel)
    y = 40
    d.text((36, y), t['title'], font=font(38, bold=True), fill=INK)
    y += 80
    d.text((36, y), t['landmarks_head'], font=font(30, bold=True), fill=INK)
    y += 50
    for number in LANDMARK_ANCHORS:
        d.ellipse([36, y, 76, y+40], fill=(255, 255, 255), outline=INK, width=3)
        centred_text(d, (56, y+20), str(number), font(24, bold=True), INK)
        d.text((92, y+1), t['landmarks'][number], font=font(28), fill=INK)
        y += 52
    y += 14
    d.text((36, y), t['legs_head'], font=font(30, bold=True), fill=INK)
    y += 50
    for _, ids, colour in GROUPS:
        if sum(colour) > 450:  # a light line needs a dark ground to show on the paper
            d.rectangle([32, y+8, 104, y+32], fill=(70, 74, 80))
        d.line([(36, y+20), (100, y+20)], fill=colour, width=8)
        d.text((116, y+1), ids, font=font(28), fill=INK)
        y += 52
    d.ellipse([56, y+9, 78, y+31], fill=INK, outline=(120, 120, 120), width=4)
    d.text((116, y+1), t['turning'], font=font(28), fill=INK)
    return panel


if __name__ == '__main__':
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    for lang, t in TEXT.items():
        left = map_panel(t)
        canvas = Image.new('RGB', (left.width+820, left.height), PAPER)
        canvas.paste(left, (0, 0))
        canvas.paste(legend_panel(t, left.height), (left.width, 0))
        canvas.save(out/f'exp04-legs-{lang}.png', optimize=True)
        print('wrote', out/f'exp04-legs-{lang}.png', canvas.size)
