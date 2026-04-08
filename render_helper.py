#!/usr/bin/env python3
"""
render_helper.py  --  Python helper for image rendering tasks called by the
CUDA C server.  Pillow + Pygments handle the heavy lifting that CUDA kernels
cannot (font rasterisation, syntax highlighting).

Usage:
  python3 render_helper.py render_text   <text> <out_w> <viewport_h> <save_path>
  python3 render_helper.py render_code   <code_path> <out_w> <viewport_h> <save_path> [language]
  python3 render_helper.py render_highlight <text> <out_w> <out_h> <audio_dur> <audio_dir> <base>
  python3 render_helper.py ocr           <image_path>
  python3 render_helper.py make_video    <frames_json> <wav_path> <video_path>

All heavy pixel work lives here; the C server calls this via popen / system().
"""

import json
import os
import subprocess
import sys
import textwrap
import re

from PIL import Image, ImageDraw, ImageFont


# ---------------------------------------------------------------------------
# Font helpers
# ---------------------------------------------------------------------------

def _get_font(out_w):
    font_size = int(out_w * 0.035)
    try:
        font = ImageFont.truetype("/System/Library/Fonts/SFNSMono.ttf", font_size)
    except OSError:
        try:
            font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", font_size)
        except OSError:
            font = ImageFont.load_default()
    return font, font_size


# ---------------------------------------------------------------------------
# render_text_image
# ---------------------------------------------------------------------------

def render_text_image(text, out_w, viewport_h, save_path):
    bg_color = (15, 23, 42)
    font, font_size = _get_font(out_w)
    padding = int(out_w * 0.08)
    max_chars = int((out_w - 2 * padding) / (font_size * 0.6))
    wrapped = textwrap.fill(text, width=max_chars)

    tmp = Image.new("RGB", (out_w, 100))
    bbox = ImageDraw.Draw(tmp).textbbox((0, 0), wrapped, font=font)
    text_h = bbox[3] - bbox[1]
    img_h = max(viewport_h, text_h + viewport_h * 2)

    img = Image.new("RGB", (out_w, img_h), color=bg_color)
    ImageDraw.Draw(img).text((padding, viewport_h // 2), wrapped,
                             fill=(226, 232, 240), font=font)
    img.save(save_path)
    # Print dimensions for C caller
    print(f"{out_w} {img_h}")


# ---------------------------------------------------------------------------
# render_code_image
# ---------------------------------------------------------------------------

def render_code_image(code, out_w, viewport_h, save_path, language="python"):
    from pygments import highlight as _hl
    from pygments.lexers import get_lexer_by_name
    from pygments.token import Token

    bg_color = (30, 30, 46)
    font_size = int(out_w * 0.028)
    line_height = int(font_size * 1.5)
    padding_x = int(out_w * 0.015)
    padding_y = int(out_w * 0.02)

    color_map = {
        Token.Keyword: (249, 38, 114),
        Token.Keyword.Namespace: (249, 38, 114),
        Token.Keyword.Type: (102, 217, 239),
        Token.Name.Function: (166, 226, 46),
        Token.Name.Function.Magic: (166, 226, 46),
        Token.Name.Class: (166, 226, 46),
        Token.Name.Decorator: (166, 226, 46),
        Token.Name.Builtin: (102, 217, 239),
        Token.Literal.String: (230, 219, 116),
        Token.Literal.String.Doc: (117, 113, 94),
        Token.Literal.String.Affix: (249, 38, 114),
        Token.Literal.Number: (174, 129, 255),
        Token.Literal.Number.Integer: (174, 129, 255),
        Token.Literal.Number.Float: (174, 129, 255),
        Token.Comment: (117, 113, 94),
        Token.Comment.Single: (117, 113, 94),
        Token.Comment.Hashbang: (117, 113, 94),
        Token.Operator: (249, 38, 114),
        Token.Operator.Word: (249, 38, 114),
        Token.Punctuation: (248, 248, 242),
        Token.Name: (248, 248, 242),
        Token.Text: (248, 248, 242),
    }
    default_color = (248, 248, 242)

    def get_color(ttype):
        while ttype:
            if ttype in color_map:
                return color_map[ttype]
            ttype = ttype.parent
        return default_color

    try:
        font = ImageFont.truetype("/System/Library/Fonts/SFNSMono.ttf", font_size)
    except OSError:
        try:
            font = ImageFont.truetype("/System/Library/Fonts/Menlo.ttc", font_size)
        except OSError:
            font = ImageFont.load_default()

    lexer = get_lexer_by_name(language)
    tokens = list(lexer.get_tokens(code))

    lines = [[]]
    for ttype, value in tokens:
        color = get_color(ttype)
        parts = value.split("\n")
        for i, part in enumerate(parts):
            if i > 0:
                lines.append([])
            if part:
                lines[-1].append((part, color))

    total_lines = len(lines)
    text_h = total_lines * line_height + padding_y * 2
    img_h = max(viewport_h, text_h + viewport_h)

    img = Image.new("RGB", (out_w, img_h), color=bg_color)
    draw = ImageDraw.Draw(img)
    char_w = draw.textbbox((0, 0), "M", font=font)[2]
    ln_digits = len(str(total_lines))
    gutter_w = padding_x + (ln_digits * char_w) + int(char_w * 0.8)
    code_area_w = out_w - gutter_w - padding_x
    max_code_chars = max(40, int(code_area_w / char_w))

    wrapped_lines = []
    for spans in lines:
        full_text = "".join(t for t, c in spans)
        if len(full_text) <= max_code_chars:
            wrapped_lines.append(spans)
        else:
            cur_line = []
            cur_len = 0
            for text_span, color in spans:
                remaining = text_span
                while remaining:
                    space_left = max_code_chars - cur_len
                    if len(remaining) <= space_left:
                        cur_line.append((remaining, color))
                        cur_len += len(remaining)
                        remaining = ""
                    else:
                        cur_line.append((remaining[:space_left], color))
                        wrapped_lines.append(cur_line)
                        remaining = remaining[space_left:]
                        cur_line = [("  ", (100, 100, 120))]
                        cur_len = 2
            if cur_line:
                wrapped_lines.append(cur_line)

    total_visual_lines = len(wrapped_lines)
    text_h = total_visual_lines * line_height + padding_y * 2
    img_h = max(viewport_h, text_h + viewport_h)
    img = Image.new("RGB", (out_w, img_h), color=bg_color)
    draw = ImageDraw.Draw(img)

    y = padding_y
    src_line = 0
    for spans in wrapped_lines:
        full_text = "".join(t for t, c in spans)
        is_continuation = (full_text.startswith("  ") and len(spans) > 0
                           and spans[0][1] == (100, 100, 120))
        if not is_continuation:
            src_line += 1
            ln_str = str(src_line).rjust(ln_digits)
            draw.text((padding_x, y), ln_str, fill=(100, 100, 120), font=font)
        x = gutter_w
        for text_span, color in spans:
            draw.text((x, y), text_span, fill=color, font=font)
            bbox = draw.textbbox((x, y), text_span, font=font)
            x = bbox[2]
        y += line_height

    img.save(save_path)
    print(f"{out_w} {img_h}")


# ---------------------------------------------------------------------------
# split_sentences  (matches the C CUDA kernel output format)
# ---------------------------------------------------------------------------

def split_sentences(text):
    parts = re.split(r'(?<=[.!?])\s+', text.strip())
    return [s for s in parts if s]


# ---------------------------------------------------------------------------
# render_highlighted_frames
# ---------------------------------------------------------------------------

def render_highlighted_frames(text, out_w, out_h, audio_dur, audio_dir, base):
    bg_color = (15, 23, 42)
    normal_color = (100, 116, 139)
    highlight_color = (253, 224, 71)
    font, font_size = _get_font(out_w)
    padding = int(out_w * 0.08)
    max_chars = int((out_w - 2 * padding) / (font_size * 0.6))
    line_spacing = int(font_size * 0.5)

    sentences = split_sentences(text)
    if not sentences:
        sentences = [text]

    wrapped_sentences = [textwrap.fill(s, width=max_chars) for s in sentences]
    total_chars = sum(len(s) for s in sentences)
    if total_chars == 0:
        total_chars = 1
    durations = [(len(s) / total_chars) * audio_dur for s in sentences]

    tmp = Image.new("RGB", (out_w, 100))
    tmp_draw = ImageDraw.Draw(tmp)
    sentence_tops = []
    sentence_bottoms = []
    y = padding
    for ws in wrapped_sentences:
        sentence_tops.append(y)
        bbox = tmp_draw.textbbox((padding, y), ws, font=font)
        y = bbox[3] + line_spacing
        sentence_bottoms.append(bbox[3])

    total_text_h = y
    canvas_h = total_text_h + out_h

    frames = []
    for active_idx in range(len(sentences)):
        canvas = Image.new("RGB", (out_w, canvas_h), color=bg_color)
        draw = ImageDraw.Draw(canvas)
        for i, ws in enumerate(wrapped_sentences):
            color = highlight_color if i == active_idx else normal_color
            draw.text((padding, sentence_tops[i]), ws, fill=color, font=font)
        active_top = sentence_tops[active_idx]
        crop_top = int(active_top - out_h * 0.3)
        crop_top = max(0, min(crop_top, canvas_h - out_h))
        frame = canvas.crop((0, crop_top, out_w, crop_top + out_h))
        frame_path = os.path.join(audio_dir, f"{base}_frame_{active_idx}.png")
        frame.save(frame_path)
        frames.append({"path": frame_path, "duration": durations[active_idx]})

    # Output JSON for C caller
    print(json.dumps(frames))


# ---------------------------------------------------------------------------
# make_video_from_frames
# ---------------------------------------------------------------------------

def make_video_from_frames(frames_json, wav_path, video_path):
    frames = json.loads(frames_json)
    concat_dir = os.path.dirname(video_path)
    concat_path = os.path.join(concat_dir,
                               f"{os.path.basename(video_path)}_concat.txt")
    with open(concat_path, "w") as f:
        for fr in frames:
            f.write(f"file '{fr['path']}'\n")
            f.write(f"duration {fr['duration']:.4f}\n")
        f.write(f"file '{frames[-1]['path']}'\n")

    subprocess.run([
        "ffmpeg", "-y",
        "-f", "concat", "-safe", "0", "-i", concat_path,
        "-i", wav_path,
        "-c:v", "libx264", "-preset", "fast", "-crf", "23",
        "-c:a", "aac", "-b:a", "128k",
        "-pix_fmt", "yuv420p",
        "-shortest", video_path,
    ], capture_output=True, check=True)

    os.remove(concat_path)
    for fr in frames:
        if os.path.exists(fr["path"]):
            os.remove(fr["path"])
    print("OK")


# ---------------------------------------------------------------------------
# OCR
# ---------------------------------------------------------------------------

def do_ocr(image_path):
    import pytesseract
    img = Image.open(image_path)
    text = pytesseract.image_to_string(img).strip()
    print(text)


# ---------------------------------------------------------------------------
# Main dispatcher
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""

    if cmd == "render_text":
        render_text_image(sys.argv[2], int(sys.argv[3]),
                          int(sys.argv[4]), sys.argv[5])
    elif cmd == "render_code":
        lang = sys.argv[6] if len(sys.argv) > 6 else "python"
        with open(sys.argv[2]) as f:
            code = f.read()
        render_code_image(code, int(sys.argv[3]), int(sys.argv[4]),
                          sys.argv[5], lang)
    elif cmd == "render_highlight":
        render_highlighted_frames(sys.argv[2], int(sys.argv[3]),
                                  int(sys.argv[4]), float(sys.argv[5]),
                                  sys.argv[6], sys.argv[7])
    elif cmd == "make_video":
        make_video_from_frames(sys.argv[2], sys.argv[3], sys.argv[4])
    elif cmd == "ocr":
        do_ocr(sys.argv[2])
    else:
        print(f"Unknown command: {cmd}", file=sys.stderr)
        sys.exit(1)
