"""Exp04 figure: test episode e1e2-045 flown stop-and-go and continuously, with the same actions.

    python docs/figures/draw_timeline.py OUT_DIR STOP_GO_RUN CONTINUOUS_RUN

CONTINUOUS_RUN is a LoRA flight (action_start_v1). STOP_GO_RUN flies the same actions again under stop_then_infer_v1:
the model still infers at rest before every action, and the action flown is the continuous run's action of the same
index. Each RUN is a flight folder (outputs/scenarios/<scenario>/<run>); the script reads its
flight/action_boundaries.jsonl and flight/summary.json and writes exp04-timeline-zh.png and -en.png
(the README copies are 1600 px JPEGs).
"""
import json
import math
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

REGULAR = '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
BOLD = '/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc'
SIMPLIFIED_CHINESE_FACE = 2
PAPER, INK, MUTED, GRID = (252, 252, 251), (11, 11, 11), (82, 81, 78), (226, 225, 221)
FORWARD, TURN, INFER = (42, 120, 214), (235, 104, 52), (27, 175, 122)
W, LEFT, RIGHT, TOP = 2000, 250, 250, 120
LANE_H, BAR_H, INFER_H, GAP = 120, 40, 14, 2

TEXT = {
    'zh': {'lanes': ['走停', '连续'], 'seconds': '秒', 'legend': ['前进', '转向', '推理'],
           'forward': '{} 米', 'total': '{} 个动作，{:.0f} 秒'},
    'en': {'lanes': ['Stop-and-go', 'Continuous'], 'seconds': 's', 'legend': ['Forward', 'Turn', 'Inference'],
           'forward': '{} m', 'total': '{} actions, {:.0f} s'},
}
FORWARD_M = {1: 3, 8: 6, 9: 9}


def font(size, bold=False):
    return ImageFont.truetype(BOLD if bold else REGULAR, size, index=SIMPLIFIED_CHINESE_FACE)


def intervals(run):
    """Actions and inferences in seconds from the first request, and when the flight is done: the last action has
    ended and STOP has come back."""
    flight = Path(run)/'flight'
    actions = [json.loads(line) for line in (flight/'action_boundaries.jsonl').read_text().splitlines()]
    decisions = [d for d in json.loads((flight/'summary.json').read_text())['navigation']['decisions']
                 if d.get('request_began_monotonic_s')]
    t0 = decisions[0]['request_began_monotonic_s']
    actions = [(a['action_id'], a['started_monotonic_s']-t0, a['ended_monotonic_s']-t0) for a in actions]
    inferences = [(d['request_began_monotonic_s']-t0, d['result_ready_monotonic_s']-t0) for d in decisions]
    return actions, inferences, max(actions[-1][2], inferences[-1][1])


def draw(lang, runs, path):
    t, flights = TEXT[lang], [intervals(run) for run in runs]
    window = math.ceil(max(done for *_, done in flights)/20)*20
    height = TOP+LANE_H*len(runs)+90
    img = Image.new('RGB', (W, height), PAPER)
    g = ImageDraw.Draw(img)
    x = lambda s: LEFT+(W-LEFT-RIGHT)*min(max(s, 0.), window)/window
    small, label, bold = font(24), font(30), font(30, True)
    for s in range(0, window+1, 20):
        g.line([(x(s), TOP-10), (x(s), TOP+LANE_H*len(runs))], GRID, 2)
        g.text((x(s), TOP+LANE_H*len(runs)+14), f'{s} {t["seconds"]}', MUTED, small, anchor='ma')
    lx = LEFT
    for name, colour in zip(t['legend'], (FORWARD, TURN, INFER)):
        h = BAR_H if colour != INFER else INFER_H
        g.rounded_rectangle([lx, 56-h/2, lx+36, 56+h/2], 4, colour)
        g.text((lx+48, 56), name, INK, label, anchor='lm')
        lx += 48+g.textlength(name, label)+48
    for i, (actions, inferences, done) in enumerate(flights):
        y = TOP+i*LANE_H+18
        g.text((LEFT-24, y+BAR_H//2+INFER_H//2), t['lanes'][i], INK, bold, anchor='rm')
        g.text((x(done)+20, y+BAR_H//2), t['total'].format(len(actions), done), INK, label, anchor='lm')
        for action_id, start, end in actions:
            colour = FORWARD if action_id in FORWARD_M else TURN
            box = [x(start)+GAP/2, y, x(end)-GAP/2, y+BAR_H]
            g.rounded_rectangle(box, 4, colour)
            text = t['forward'].format(FORWARD_M[action_id]) if action_id in FORWARD_M else ''
            if text and box[2]-box[0] > g.textlength(text, small)+12:
                g.text(((box[0]+box[2])/2, y+BAR_H/2), text, PAPER, small, anchor='mm')
        for start, end in inferences:
            g.rounded_rectangle([x(start)+GAP/2, y+BAR_H+8, x(end)-GAP/2, y+BAR_H+8+INFER_H], 4, INFER)
    img.save(path)


if __name__ == '__main__':
    out, runs = Path(sys.argv[1]), sys.argv[2:4]
    for lang in TEXT:
        draw(lang, runs, out/f'exp04-timeline-{lang}.png')
