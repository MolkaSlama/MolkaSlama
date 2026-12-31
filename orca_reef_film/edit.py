"""Final cut in Blender's own Video Sequence Editor: letterbox, title, sound, H.264.
usage: python edit.py [graded_dir] [output.mp4]"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *

src = os.path.join(OUT, sys.argv[1] if len(sys.argv) > 1 else "graded")
dst = os.path.abspath(sys.argv[2] if len(sys.argv) > 2 else os.path.join(OUT, FILM + ".mp4"))
TOTAL = sum(n for _, n in SHOTS)
missing = [f for f in range(TOTAL) if not os.path.exists(os.path.join(src, f"{f:04d}.png"))]
if missing:
    sys.exit(f"{len(missing)} graded frames missing, first: {missing[:5]}")

s = reset()
r = s.render
r.resolution_x, r.resolution_y, r.resolution_percentage = 1920, 1080, 100
r.fps = FPS
s.frame_start, s.frame_end = 1, TOTAL
s.view_settings.view_transform = "Standard"
s.sequencer_colorspace_settings.name = "sRGB"
ed = s.sequence_editor_create()
st = ed.strips
im = st.new_image("film", os.path.join(src, "0000.png"), channel=1, frame_start=1, fit_method="FIT")
for f in range(1, TOTAL):
    im.elements.append(f"{f:04d}.png")
im.frame_final_duration = TOTAL
im.transform.filter = "CUBIC_MITCHELL"
snd = st.new_sound("soundtrack", os.path.join(OUT, "soundtrack.wav"), channel=2, frame_start=1)


# Inter ships with Blender itself, so no outside font is needed
_f = os.path.join(bpy.utils.system_resource("DATAFILES", path="fonts"), "Inter.woff2")
FONT = bpy.data.fonts.load(_f) if os.path.exists(_f) else None


def title(name, text, a, b, size, y, col, ch, fade=12):
    a, b = int(a) + 1, int(b) + 1
    t = st.new_effect(name=name, type="TEXT", channel=ch, frame_start=a, length=b - a)
    t.text, t.font_size, t.color = text, size, col
    t.location = (.5, y)
    if FONT:
        t.font = FONT
    for k in ("anchor_x", "alignment_x"):
        if hasattr(t, k):
            setattr(t, k, "CENTER")
    if hasattr(t, "anchor_y"):
        t.anchor_y = "CENTER"
    t.blend_type = "ALPHA_OVER"
    for f, v in ((a, 0), (a + fade, 1), (b - fade, 1), (b, 0)):
        t.blend_alpha = v
        t.keyframe_insert("blend_alpha", frame=f)


if TITLE_AT is not None:
    wide = lambda x: "   ".join(" ".join(w) for w in x.split(" "))
    title("t1", wide(TITLE[0]), TITLE_AT, TOTAL, 27, .588, (.55, .78, .86, 1), 3, 10)
    title("t2", wide(TITLE[1]), TITLE_AT + 4, TOTAL, min(128, 1100 // max(len(TITLE[1]), 1)), .488, (.95, .98, 1, 1), 4, 10)

r.use_sequencer = True
iset = r.image_settings
if hasattr(iset, "media_type"):
    iset.media_type = "VIDEO"
iset.file_format = "FFMPEG"
ff = r.ffmpeg
ff.format, ff.codec = "MPEG4", "H264"
ff.constant_rate_factor = "HIGH"
ff.ffmpeg_preset = "GOOD"
ff.gopsize = 24
ff.audio_codec, ff.audio_bitrate, ff.audio_mixrate = "AAC", 256, 48000
ff.audio_channels = "STEREO"
r.filepath = dst
r.use_file_extension = False
bpy.ops.wm.save_as_mainfile(filepath=os.path.join(OUT, "edit.blend"))
bpy.ops.render.render(animation=True)
print("wrote", dst)
