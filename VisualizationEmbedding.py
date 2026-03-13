from manim import *
import numpy as np

# ─────────────────────────────────────────────────────────────────────────────
#  EMBEDDINGS
# ─────────────────────────────────────────────────────────────────────────────
EMBEDDINGS = {
    "I":    np.array([0.15, 0.85, 0.15]),
    "love": np.array([0.85, 0.85, 0.15]),
    "dogs": np.array([0.85, 0.15, 0.90]),
    "cats": np.array([0.85, 0.15, 0.35]),
}

def avg(*words):
    return np.mean([EMBEDDINGS[w] for w in words], axis=0)

DOGS_VEC = avg("I", "love", "dogs")
CATS_VEC  = avg("I", "love", "cats")


# ─────────────────────────────────────────────────────────────────────────────
#  get_labeled_vector  — labels live in 3D world space (static, no updater)
# ─────────────────────────────────────────────────────────────────────────────
def get_labeled_vector(start, end, color, label_text, font_size=24):
    """Returns (Arrow, None) — labels handled as 2D overlays by the scene."""
    arr = Arrow(start, end, buff=0, stroke_width=5, color=color)
    return arr, None


# ═════════════════════════════════════════════════════════════════════════════
#  PART 1  —  flat 2D intro
#  manim -pql VisualizationEmbedding.py EmbeddingVisualization
# ═════════════════════════════════════════════════════════════════════════════
class EmbeddingVisualization(Scene):

    def construct(self):
        title    = Text("How Word Embeddings Work", font_size=48)
        subtitle = Text("Turning words into numbers machines can compare",
                        font_size=28, color=GREY_B)
        subtitle.next_to(title, DOWN, buff=0.4)
        self.play(Write(title))
        self.play(FadeIn(subtitle, shift=UP * 0.3))
        self.wait(2)
        self.play(FadeOut(title), FadeOut(subtitle))

        hdr = Text("Each word maps to a list of numbers", font_size=36)
        hdr.to_edge(UP)
        self.play(Write(hdr))

        entries = [
            ('"I"',    "[0.15,  0.85,  0.15]", BLUE_B),
            ('"love"', "[0.85,  0.85,  0.15]", GREEN_B),
            ('"dogs"', "[0.85,  0.15,  0.90]", YELLOW_B),
            ('"cats"', "[0.85,  0.15,  0.35]", ORANGE),
        ]
        rows = VGroup()
        for i, (word, vec, color) in enumerate(entries):
            row = VGroup(
                Text(word, font_size=32, color=color),
                Text("  ->  ", font_size=32, color=WHITE),
                Text(vec,  font_size=28, color=WHITE),
            ).arrange(RIGHT)
            row.shift(DOWN * (i * 0.8 - 1.2))
            rows.add(row)

        self.play(
            LaggedStart(*[FadeIn(r, shift=RIGHT * 0.3) for r in rows],
                        lag_ratio=0.2, run_time=2)
        )
        self.wait(1.5)

        b_dogs = SurroundingRectangle(rows[2][2], color=YELLOW, buff=0.1)
        b_cats = SurroundingRectangle(rows[3][2], color=ORANGE, buff=0.1)
        note   = Text("Same x & y, different z  ->  same context, different animal",
                      font_size=22, color=GREY_A)
        note.next_to(rows, DOWN, buff=0.5)
        self.play(Create(b_dogs), Create(b_cats))
        self.play(Write(note))
        self.wait(2)
        self.play(*[FadeOut(m) for m in [rows, b_dogs, b_cats, note, hdr]])


# ═════════════════════════════════════════════════════════════════════════════
#  PART 2  —  3D embedding space
#  manim -pql VisualizationEmbedding.py EmbeddingVisualization3D
#
#  Community manim 2D overlay API (replaces manimlib's obj.fix_in_frame()):
#    self.add_fixed_in_frame_mobjects(obj1, obj2, ...)
#  Call this BEFORE the self.play() that makes the object visible.
# ═════════════════════════════════════════════════════════════════════════════
class EmbeddingVisualization3D(ThreeDScene):

    def construct(self):
        self.set_camera_orientation(phi=70 * DEGREES, theta=-30 * DEGREES)
        self.camera.set_zoom(0.5)  # zoom out — all vectors visible

        # ── section title ─────────────────────────────────────────────────────
        sec_title = Text("Words as vectors in 3D space", font_size=36)
        sec_title.to_edge(UP)
        self.add_fixed_in_frame_mobjects(sec_title)
        self.play(Write(sec_title))

        # ── axes ──────────────────────────────────────────────────────────────
        axes = ThreeDAxes(
            x_range=[0, 1.1, 0.5],
            y_range=[0, 1.1, 0.5],
            z_range=[0, 1.1, 0.5],
            axis_config={"color": GREY_C, "stroke_width": 2},
        )
        # Scale so axes span ~2 world units; shift origin to lower-left quarter
        axes.scale(1.8)
        axes.shift(LEFT * 0.5 + DOWN * 0.5)

        # Labels in 3D world space
        x_lbl = Text("x (syntax)",  font_size=20, color=BLUE_C)
        y_lbl = Text("y (grammar)", font_size=20, color=GREEN_C)
        z_lbl = Text("z (animal)",  font_size=20, color=RED_B)
        x_lbl.move_to(axes.x_axis.get_end() + np.array([ 0.35,  0.12, 0]))
        y_lbl.move_to(axes.y_axis.get_end() + np.array([-0.45,  0.12, 0]))
        z_lbl.move_to(axes.z_axis.get_end() + np.array([ 0.40,  0.00, 0]))

        self.play(Create(axes))
        self.play(LaggedStart(FadeIn(x_lbl), FadeIn(y_lbl), FadeIn(z_lbl), lag_ratio=0.3))
        self.wait(0.5)

        # ── word vectors ──────────────────────────────────────────────────────
        origin = axes.c2p(0, 0, 0)
        word_data = [
            ("I",    EMBEDDINGS["I"],    BLUE_B),
            ("love", EMBEDDINGS["love"], GREEN_B),
            ("dogs", EMBEDDINGS["dogs"], YELLOW_B),
            ("cats", EMBEDDINGS["cats"], ORANGE),
        ]
        w_arrs = {}
        anim_groups = []
        for word, vec, color in word_data:
            tip = axes.c2p(*vec)
            arr, _ = get_labeled_vector(origin, tip, color, f'"{word}"')
            dot = Dot3D(point=tip, color=color, radius=0.09)
            anim_groups.append(AnimationGroup(GrowArrow(arr), FadeIn(dot)))
            w_arrs[word] = arr

        self.play(LaggedStart(*anim_groups, lag_ratio=0.3, run_time=3))

        # ── 2D legend overlay — always readable regardless of camera angle ────
        legend_entries = [
            ('"I"',    BLUE_B),
            ('"love"', GREEN_B),
            ('"dogs"', YELLOW_B),
            ('"cats"', ORANGE),
        ]
        legend_rows = VGroup()
        for name, clr in legend_entries:
            d = Dot(color=clr, radius=0.09)
            t = Text(name, font_size=28, color=clr)
            legend_rows.add(VGroup(d, t).arrange(RIGHT, buff=0.2))
        legend_rows.arrange(DOWN, buff=0.2, aligned_edge=LEFT)
        legend_box = SurroundingRectangle(
            legend_rows, fill_color=BLACK, fill_opacity=0.7,
            color=GREY_C, buff=0.2)
        legend = VGroup(legend_box, legend_rows)
        legend.to_corner(DR).shift(UP * 0.3 + LEFT * 0.3)
        self.add_fixed_in_frame_mobjects(legend_box, legend_rows)
        self.play(FadeIn(legend))
        self.wait(0.5)

        # ── ambient rotation ──────────────────────────────────────────────────
        self.begin_ambient_camera_rotation(rate=0.02)
        self.wait(4)
        self.stop_ambient_camera_rotation()

        # ── orbit 1 ───────────────────────────────────────────────────────────
        hint1 = self._hint("Side  —  syntax (x) vs grammar (y)")
        self.play(FadeIn(hint1))
        self.move_camera(phi=72 * DEGREES, theta=-10 * DEGREES, run_time=2.5)
        self.wait(1.5)
        self.play(FadeOut(hint1))

        # ── orbit 2 ───────────────────────────────────────────────────────────
        hint2 = self._hint("Down z-axis  —  animal dimension separates dogs & cats")
        self.play(FadeIn(hint2))
        self.move_camera(phi=88 * DEGREES, theta=-45 * DEGREES, run_time=2.8)
        self.wait(2)
        self.play(FadeOut(hint2))

        self.move_camera(phi=65 * DEGREES, theta=-45 * DEGREES, run_time=1.5)
        self.begin_ambient_camera_rotation(rate=0.015)

        # ── sentence vectors ──────────────────────────────────────────────────
        sent_note = Text("Sentence = average of its word vectors", font_size=24, color=WHITE)
        sent_note.to_edge(DOWN)
        self.add_fixed_in_frame_mobjects(sent_note)
        self.play(Write(sent_note))

        dogs_tip = axes.c2p(*DOGS_VEC)
        cats_tip  = axes.c2p(*CATS_VEC)
        dogs_arr, _ = get_labeled_vector(origin, dogs_tip, YELLOW, '"I love dogs"', font_size=22)
        cats_arr, _  = get_labeled_vector(origin, cats_tip, ORANGE, '"I love cats"', font_size=22)
        dogs_arr.set_stroke(width=6)
        cats_arr.set_stroke(width=6)
        dogs_dot = Dot3D(point=dogs_tip, color=YELLOW, radius=0.11)
        cats_dot  = Dot3D(point=cats_tip,  color=ORANGE, radius=0.11)

        # 2D sentence labels added to existing legend
        sent_legend_rows = VGroup()
        for name, clr in [('"I love dogs"', YELLOW), ('"I love cats"', ORANGE)]:
            d = Dot(color=clr, radius=0.09)
            t = Text(name, font_size=26, color=clr)
            sent_legend_rows.add(VGroup(d, t).arrange(RIGHT, buff=0.2))
        sent_legend_rows.arrange(DOWN, buff=0.2, aligned_edge=LEFT)
        sent_legend_box = SurroundingRectangle(
            sent_legend_rows, fill_color=BLACK, fill_opacity=0.7,
            color=GREY_C, buff=0.2)
        sent_legend = VGroup(sent_legend_box, sent_legend_rows)
        sent_legend.to_corner(DL).shift(UP * 0.3 + RIGHT * 0.3)
        self.add_fixed_in_frame_mobjects(sent_legend_box, sent_legend_rows)

        self.play(LaggedStart(
            AnimationGroup(GrowArrow(dogs_arr), FadeIn(dogs_dot)),
            AnimationGroup(GrowArrow(cats_arr),  FadeIn(cats_dot), FadeIn(sent_legend)),
            lag_ratio=0.4,
        ))
        self.wait(1)

        # ── orbit 3 ───────────────────────────────────────────────────────────
        self.stop_ambient_camera_rotation()
        hint3 = self._hint("z-axis left / right  —  gap between sentences is clear")
        self.play(FadeOut(sent_note))
        self.play(FadeIn(hint3))
        self.move_camera(phi=25 * DEGREES, theta=-140 * DEGREES, run_time=3.2)
        self.wait(2.5)
        self.play(FadeOut(hint3))

        # ── distance line ─────────────────────────────────────────────────────
        dist_line = Line(dogs_tip, cats_tip, stroke_color=RED, stroke_width=6)
        dist_val  = np.linalg.norm(DOGS_VEC - CATS_VEC)

        dist_lbl = Text(f"Distance = {dist_val:.3f}", font_size=22, color=RED)
        dist_lbl.move_to(UP * 2.8)
        self.add_fixed_in_frame_mobjects(dist_lbl)

        close_note = Text("Small distance = similar meaning", font_size=22, color=GREY_A)
        close_note.to_edge(DOWN).shift(UP * 0.6)
        self.add_fixed_in_frame_mobjects(close_note)

        self.play(Create(dist_line), FadeIn(dist_lbl), Write(close_note))
        self.begin_ambient_camera_rotation(rate=0.01)
        self.wait(4)
        self.stop_ambient_camera_rotation()

        self.move_camera(phi=65 * DEGREES, theta=-45 * DEGREES, run_time=1.5)
        self.wait(0.5)
        self.play(FadeOut(legend), FadeOut(sent_legend))
        self.play(*[FadeOut(m) for m in self.mobjects])

        # ── switch to front-on view for flat 2D sections ──────────────────────
        self.set_camera_orientation(phi=90 * DEGREES, theta=-90 * DEGREES)

        # ── comparison table ──────────────────────────────────────────────────
        tbl_title = Text("Why similar but not identical?", font_size=36)
        tbl_title.to_edge(UP)
        self.add_fixed_in_frame_mobjects(tbl_title)
        self.play(Write(tbl_title))

        rows_data = [
            ["",       "x (syntax)", "y (grammar)", "z (animal)"],
            ['"I"',    "0.15",       "0.85",        "0.15"],
            ['"love"', "0.85",       "0.85",        "0.15"],
            ['"dogs"', "0.85",       "0.15",        "0.90"],
            ['"cats"', "0.85",       "0.15",        "0.35"],
        ]
        table = VGroup()
        for r, row in enumerate(rows_data):
            rg = VGroup()
            for c, cell in enumerate(row):
                col = WHITE
                if r == 0 or c == 0:
                    col = GREY_A
                if c == 3 and r in [3, 4]:
                    col = RED
                t = Text(cell, font_size=24, color=col)
                t.move_to(RIGHT * (c * 2.5 - 3.75) + DOWN * (r * 0.72 - 1.3))
                rg.add(t)
            table.add(rg)

        self.add_fixed_in_frame_mobjects(table)
        self.play(LaggedStart(*[FadeIn(rg, shift=UP * 0.1) for rg in table], lag_ratio=0.15))

        tbl_note = Text(
            "Only the animal dimension (z) differs — context is identical",
            font_size=23, color=RED)
        tbl_note.to_edge(DOWN)
        self.add_fixed_in_frame_mobjects(tbl_note)
        self.play(Write(tbl_note))
        self.wait(3)
        self.play(FadeOut(table), FadeOut(tbl_note), FadeOut(tbl_title))

        # ── abstract embeddings ───────────────────────────────────────────────
        ab_title = Text("Real embeddings: 768 - 1536 dimensions", font_size=34)
        ab_title.to_edge(UP)
        self.add_fixed_in_frame_mobjects(ab_title)
        self.play(Write(ab_title))

        ab_sub = Text("The geometry is the same — just impossible to draw.",
                      font_size=26, color=GREY_B)
        ab_sub.next_to(ab_title, DOWN, buff=0.5)
        self.add_fixed_in_frame_mobjects(ab_sub)
        self.play(FadeIn(ab_sub))
        self.wait(1.2)

        vec_ex = Text(
            '"I love dogs"  ->  [0.23, -0.41, 0.87, 0.12, ..., 0.55]',
            font_size=25, color=YELLOW_B)
        vec_ex.shift(UP * 0.4)
        self.add_fixed_in_frame_mobjects(vec_ex)
        self.play(FadeIn(vec_ex, shift=UP * 0.2))
        self.wait(1.2)

        cos_title = Text("Similarity = cosine distance:", font_size=26, color=WHITE)
        cos_title.shift(DOWN * 0.6)
        self.add_fixed_in_frame_mobjects(cos_title)
        self.play(Write(cos_title))

        cos_eq = Text("cos(angle) = (A . B) / (|A| x |B|)", font_size=26, color=BLUE_B)
        cos_eq.next_to(cos_title, DOWN, buff=0.4)
        self.add_fixed_in_frame_mobjects(cos_eq)
        self.play(FadeIn(cos_eq))
        self.wait(2)
        self.play(*[FadeOut(m) for m in [ab_title, ab_sub, vec_ex, cos_title, cos_eq]])

        # ── 2D concept proxy ──────────────────────────────────────────────────
        proxy_title = Text("Abstract concept space  (2D proxy)", font_size=32)
        proxy_title.to_edge(UP)
        self.add_fixed_in_frame_mobjects(proxy_title)
        self.play(Write(proxy_title))

        pax = Axes(
            x_range=[-1, 1, 0.5], y_range=[-1, 1, 0.5],
            x_length=9, y_length=6,
            axis_config={"color": GREY_B, "stroke_width": 1.5},
        )
        pax.move_to(DOWN * 0.4)
        self.add_fixed_in_frame_mobjects(pax)
        self.play(Create(pax))

        concepts = [
            ("king",  [ 0.60,  0.70], GOLD),
            ("queen", [ 0.50,  0.60], PINK),
            ("man",   [ 0.55,  0.30], BLUE_B),
            ("woman", [ 0.45,  0.20], TEAL_B),
            ("dog",   [-0.40,  0.50], YELLOW_B),
            ("cat",   [-0.50,  0.40], ORANGE),
            ("happy", [-0.30, -0.60], GREEN_B),
            ("sad",   [-0.50, -0.70], RED_B),
        ]
        c_dots, c_lbls = {}, {}
        for word, pos, color in concepts:
            sp = pax.c2p(*pos)
            d  = Dot(point=sp, color=color, radius=0.1)
            l  = Text(word, font_size=20, color=color)
            l.move_to(sp + np.array([0, 0.25, 0]))
            self.add_fixed_in_frame_mobjects(d, l)
            c_dots[word] = d
            c_lbls[word] = l

        self.play(LaggedStart(
            *[AnimationGroup(FadeIn(c_dots[w]), FadeIn(c_lbls[w])) for w, _, _ in concepts],
            lag_ratio=0.12,
        ))
        self.wait(0.8)

        analogy = Text("king - man + woman  =  queen", font_size=25, color=GOLD)
        analogy.to_edge(DOWN).shift(UP * 0.4)
        self.add_fixed_in_frame_mobjects(analogy)
        self.play(Write(analogy))

        man_pt   = pax.c2p(0.55, 0.30)
        woman_pt = pax.c2p(0.45, 0.20)
        king_pt  = pax.c2p(0.60, 0.70)
        queen_pt = pax.c2p(0.50, 0.60)

        gender_diff = Arrow(man_pt,  woman_pt, color=GOLD, buff=0.05, stroke_width=3)
        gender_copy = Arrow(king_pt, queen_pt, color=GOLD, buff=0.05, stroke_width=3)
        self.add_fixed_in_frame_mobjects(gender_diff, gender_copy)
        self.play(Create(gender_diff))
        self.play(TransformFromCopy(gender_diff, gender_copy))
        self.wait(2)

        sim_ln = Line(pax.c2p(-0.40, 0.50), pax.c2p(-0.50, 0.40), color=RED, stroke_width=4)
        sim_note = Text("Nearby = similar meaning", font_size=22, color=RED)
        sim_note.to_edge(DOWN)
        self.add_fixed_in_frame_mobjects(sim_ln, sim_note)
        self.play(FadeOut(analogy))
        self.play(Create(sim_ln), Write(sim_note))
        self.wait(2)

        self.play(*[FadeOut(m) for m in [
            pax, sim_ln, sim_note, gender_diff, gender_copy, proxy_title,
            *c_dots.values(), *c_lbls.values(),
        ]])

        # ── closing ───────────────────────────────────────────────────────────
        closing = VGroup(
            Text("Embeddings capture meaning as geometry.", font_size=34),
            Text("Similar meanings  ->  nearby points in space.", font_size=28, color=GREY_B),
            Text("This works for words, images, patients — any data.", font_size=24, color=GREY_A),
        ).arrange(DOWN, buff=0.6)
        self.add_fixed_in_frame_mobjects(closing)
        self.play(Write(closing[0]))
        self.play(LaggedStart(
            FadeIn(closing[1], shift=UP * 0.2),
            FadeIn(closing[2], shift=UP * 0.2),
            lag_ratio=0.5,
        ))
        self.wait(3)
        self.play(FadeOut(closing))

    # ── helper ────────────────────────────────────────────────────────────────
    def _hint(self, text):
        """Camera-angle hint overlay pinned to 2D screen space."""
        h  = Text(text, font_size=19, color=GREY_A)
        h.to_corner(UL).shift(DOWN * 0.9 + RIGHT * 0.1)
        bg = SurroundingRectangle(h, fill_color=BLACK, fill_opacity=0.65,
                                  color=GREY_C, buff=0.15)
        self.add_fixed_in_frame_mobjects(bg, h)
        return VGroup(bg, h)