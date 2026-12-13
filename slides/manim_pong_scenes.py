"""MUST Light-Academic Manim CE animations migrated & redrawn from MIAE01E1-1.

Two self-contained 1460x584 (2.5:1) animations designed to blend seamlessly onto
the pure-white (#FFFFFF) MUST 16:9 presentation slides:
  1. LivingPongPairedFork  -> Slide 9  (same-state parallel-universe fork + live Q-flip)
  2. LivingPongMacroSearch -> Slide 12 (31-macro search: Random -> Indago collapse -> Feedback 7x)
"""
from __future__ import annotations

import numpy as np
from manim import *

config.frame_width = 16.0
config.frame_height = 6.4
config.pixel_width = 1460
config.pixel_height = 584
config.frame_rate = 30

# MUST Light Academic Palette
BG_WHITE = "#FFFFFF"
CREAM = "#F1F1E6"
NAVY = "#001E62"
COURT_BG = "#0B245E"
COURT_BD = "#1E3A7A"
TEAL = "#1E83A0"
SKY = "#4FB3E8"
AMBER = "#F2A900"
CRIMSON = "#D50032"
MUTED = "#53565A"
DIM_BAR = "#CBD5E1"
DIVIDER = "#D8D8CC"

SANS = "Segoe UI"
MONO = "Consolas"


def make_must_court(
    center: np.ndarray,
    w: float = 7.0,
    h: float = 2.05,
    left_y: float = 0.0,
    right_y: float = 0.0,
    ball_rel: tuple[float, float] = (-1.6, -0.15),
    left_color: str = AMBER,
    right_color: str = SKY,
) -> dict:
    box = RoundedRectangle(
        corner_radius=0.10,
        width=w,
        height=h,
        fill_color=COURT_BG,
        fill_opacity=1.0,
        stroke_color=NAVY,
        stroke_width=2.2,
    ).move_to(center)
    net = DashedLine(
        center + UP * (h / 2 - 0.12),
        center + DOWN * (h / 2 - 0.12),
        dash_length=0.11,
        color="#3B5998",
        stroke_width=1.4,
    )
    pad_h = min(0.56, h * 0.27)
    l_pad = RoundedRectangle(
        corner_radius=0.03,
        width=0.13,
        height=pad_h,
        fill_color=left_color,
        fill_opacity=1.0,
        stroke_width=0,
    ).move_to(center + np.array([-w / 2 + 0.36, left_y, 0.0]))
    r_pad = RoundedRectangle(
        corner_radius=0.03,
        width=0.13,
        height=pad_h,
        fill_color=right_color,
        fill_opacity=1.0,
        stroke_width=0,
    ).move_to(center + np.array([w / 2 - 0.36, right_y, 0.0]))
    ball = Dot(
        center + np.array([ball_rel[0], ball_rel[1], 0.0]),
        radius=0.09,
        color="#FFFFFF",
    )
    grp = VGroup(box, net, l_pad, r_pad, ball)
    return {
        "group": grp,
        "box": box,
        "net": net,
        "l_pad": l_pad,
        "r_pad": r_pad,
        "ball": ball,
        "center": center,
        "w": w,
        "h": h,
    }


def make_light_q_bars(
    origin: np.ndarray,
    q_up: ValueTracker,
    q_dn: ValueTracker,
    title_str: str,
    max_h: float = 1.12,
) -> VGroup:
    """Reactive light-academic Q(s, UP) vs Q(s, DOWN) bar pair (illustrative)."""
    def _build() -> VGroup:
        qu = float(np.clip(q_up.get_value(), 0.05, 1.0))
        qd = float(np.clip(q_dn.get_value(), 0.05, 1.0))
        up_wins = qu >= qd
        bar_w = 0.56
        base = Line(origin + LEFT * 1.18, origin + RIGHT * 1.18, color=NAVY, stroke_width=1.6)
        hdr = Text(title_str, font=SANS, font_size=18, weight=BOLD, color=NAVY).move_to(
            origin + UP * (max_h + 0.42)
        )
        h_u = qu * max_h
        h_d = qd * max_h
        col_u = TEAL if up_wins else DIM_BAR
        col_d = CRIMSON if not up_wins else DIM_BAR
        bu = Rectangle(width=bar_w, height=h_u, fill_color=col_u, fill_opacity=1.0, stroke_width=0).move_to(
            origin + np.array([-0.46, h_u / 2.0, 0.0])
        )
        bd = Rectangle(width=bar_w, height=h_d, fill_color=col_d, fill_opacity=1.0, stroke_width=0).move_to(
            origin + np.array([0.46, h_d / 2.0, 0.0])
        )
        lu = Text("UP", font=MONO, font_size=14, weight=BOLD if up_wins else NORMAL, color=NAVY if up_wins else MUTED).move_to(
            origin + np.array([-0.46, -0.22, 0.0])
        )
        ld = Text("DOWN", font=MONO, font_size=14, weight=BOLD if not up_wins else NORMAL, color=CRIMSON if not up_wins else MUTED).move_to(
            origin + np.array([0.46, -0.22, 0.0])
        )
        vu = Text(f"{qu:.2f}", font=MONO, font_size=14, weight=BOLD, color=TEAL if up_wins else MUTED).move_to(
            origin + np.array([-0.46, h_u + 0.18, 0.0])
        )
        vd = Text(f"{qd:.2f}", font=MONO, font_size=14, weight=BOLD, color=CRIMSON if not up_wins else MUTED).move_to(
            origin + np.array([0.46, h_d + 0.18, 0.0])
        )
        verdict = Text(
            "argmax -> UP" if up_wins else "FLIP -> DOWN!",
            font=MONO,
            font_size=15,
            weight=BOLD,
            color=TEAL if up_wins else CRIMSON,
        ).move_to(origin + DOWN * 0.50)
        return VGroup(base, hdr, bu, bd, lu, ld, vu, vd, verdict)

    return always_redraw(_build)


class LivingPongPairedFork(Scene):
    """Slide 9: Parallel-universe paired-branch Pong labeling in MUST Light theme."""

    def construct(self) -> None:
        self.camera.background_color = ManimColor(BG_WHITE)

        # Beat 1: Single saved rally state — frozen 5M DQN returns cleanly
        c_mid = np.array([-2.3, 0.15, 0.0])
        court_main = make_must_court(
            c_mid, w=7.4, h=3.1, left_y=-0.10, right_y=-0.20, ball_rel=(-1.9, -0.30),
            left_color="#94A3B8", right_color=SKY,
        )
        lbl_l = Text("Student 29102 (Left)", font=SANS, font_size=18, weight=BOLD, color=NAVY).next_to(
            court_main["box"], UP, buff=0.14
        ).align_to(court_main["box"], LEFT)
        lbl_r = Text("Frozen 5M DQN (Right)", font=SANS, font_size=18, weight=BOLD, color=TEAL).next_to(
            court_main["box"], UP, buff=0.14
        ).align_to(court_main["box"], RIGHT)

        q1_up = ValueTracker(0.84)
        q1_dn = ValueTracker(0.31)
        q_main = make_light_q_bars(np.array([4.35, -0.25, 0.0]), q1_up, q1_dn, "Frozen DQN Q(s, a)", max_h=1.45)
        q_note = Text("(illustrative Q-values)", font=SANS, font_size=14, color=MUTED).move_to([4.35, -1.15, 0.0])

        self.play(
            FadeIn(court_main["group"], shift=UP * 0.10),
            FadeIn(lbl_l, lbl_r),
            FadeIn(q_main, q_note),
            run_time=0.65,
        )
        hit_pt = c_mid + np.array([3.26, 0.50, 0.0])
        self.play(
            court_main["ball"].animate.move_to(hit_pt),
            court_main["r_pad"].animate.move_to(c_mid + np.array([3.34, 0.50, 0.0])),
            run_time=0.95,
            rate_func=smooth,
        )
        self.play(
            Flash(hit_pt, color=SKY, line_length=0.20, flash_radius=0.26, run_time=0.35),
            court_main["ball"].animate.move_to(c_mid + np.array([-0.5, 0.12, 0.0])),
            run_time=0.65,
            rate_func=smooth,
        )
        self.wait(0.35, frozen_frame=False)

        # Beat 2: Split exact same saved state + RNG into Branch A (Base) and Branch B (Macro)
        c_top = np.array([-2.9, 1.38, 0.0])
        c_bot = np.array([-2.9, -1.22, 0.0])
        ball_t0 = (-1.80, -0.15)
        top_c = make_must_court(
            c_top, w=7.2, h=2.05, left_y=-0.10, right_y=-0.12, ball_rel=ball_t0,
            left_color="#94A3B8", right_color=SKY,
        )
        bot_c = make_must_court(
            c_bot, w=7.2, h=2.05, left_y=-0.10, right_y=-0.12, ball_rel=ball_t0,
            left_color=AMBER, right_color=SKY,
        )
        tag_a = Text("Branch A · Base (Original student plays on)", font=SANS, font_size=17, weight=BOLD, color=MUTED).next_to(
            top_c["box"], UP, buff=0.10
        ).align_to(top_c["box"], LEFT)
        tag_b = Text("Branch B · Intervention (Legal move macro -> resume student)", font=SANS, font_size=17, weight=BOLD, color=TEAL).next_to(
            bot_c["box"], UP, buff=0.10
        ).align_to(bot_c["box"], LEFT)

        qa_up, qa_dn = ValueTracker(0.84), ValueTracker(0.31)
        qb_up, qb_dn = ValueTracker(0.84), ValueTracker(0.31)
        qa_mob = make_light_q_bars(np.array([2.95, 0.88, 0.0]), qa_up, qa_dn, "Branch A · Q(s, a)", max_h=1.05)
        qb_mob = make_light_q_bars(np.array([2.95, -1.72, 0.0]), qb_up, qb_dn, "Branch B · Q(s, a)", max_h=1.05)

        self.play(
            FadeOut(lbl_l, lbl_r, q_main, q_note, run_time=0.35),
            ReplacementTransform(court_main["group"], top_c["group"], run_time=0.80),
            TransformFromCopy(court_main["group"], bot_c["group"], run_time=0.80),
        )
        self.play(
            FadeIn(tag_a, tag_b),
            FadeIn(qa_mob, qb_mob),
            run_time=0.45,
        )

        # Live vertical sync line proving exact same ball & RNG before divergence
        sync_line = always_redraw(
            lambda: DashedLine(
                top_c["ball"].get_center(),
                bot_c["ball"].get_center(),
                dash_length=0.10,
                color=AMBER,
                stroke_width=2.0,
            )
        )
        sync_pill = always_redraw(
            lambda: Text("Δball = 0.0 px", font=MONO, font_size=15, weight=BOLD, color=AMBER).move_to(
                [(top_c["ball"].get_center()[0] + bot_c["ball"].get_center()[0]) / 2.0 + 1.08, 0.72, 0.0]
            )
        )
        self.add(sync_line, sync_pill)
        self.wait(0.45, frozen_frame=False)

        # Beat 3: Legal left-paddle macro moves ONLY on Branch B -> Frozen DQN flips DOWN & misses!
        mid_rel = np.array([0.85, 0.28, 0.0])
        left_trail = Line(
            bot_c["l_pad"].get_center(),
            c_bot + np.array([-7.2 / 2 + 0.36, 0.62, 0.0]),
            color=AMBER,
            stroke_width=6.0,
            stroke_opacity=0.65,
        )
        self.play(
            top_c["ball"].animate.move_to(c_top + mid_rel),
            bot_c["ball"].animate.move_to(c_bot + mid_rel),
            bot_c["l_pad"].animate.move_to(c_bot + np.array([-7.2 / 2 + 0.36, 0.62, 0.0])),
            Create(left_trail),
            qb_up.animate.set_value(0.24),
            qb_dn.animate.set_value(0.83),
            run_time=1.45,
            rate_func=smooth,
        )
        self.remove(sync_line, sync_pill)

        # Finish volley: Branch A returns cleanly; Branch B opponent dives DOWN and misses!
        hit_a = c_top + np.array([3.16, 0.52, 0.0])
        miss_b = c_bot + np.array([3.52, 0.52, 0.0])
        self.play(
            top_c["ball"].animate.move_to(hit_a),
            top_c["r_pad"].animate.move_to(c_top + np.array([3.24, 0.52, 0.0])),
            bot_c["ball"].animate.move_to(miss_b),
            bot_c["r_pad"].animate.move_to(c_bot + np.array([3.24, -0.62, 0.0])).set_fill(CRIMSON),
            run_time=0.95,
            rate_func=smooth,
        )
        self.play(
            Flash(hit_a, color=SKY, line_length=0.16, flash_radius=0.22, run_time=0.32),
            Flash(miss_b, color=CRIMSON, line_length=0.22, flash_radius=0.28, run_time=0.32),
        )

        # Outcome badges on far right (x = 6.05) — zero overlap with Q-bars (x = 2.95)
        def _pill(top_txt: str, bot_txt: str, bg_hex: str, fg_hex: str, y_pos: float) -> VGroup:
            r = RoundedRectangle(
                corner_radius=0.08, width=2.85, height=1.18,
                fill_color=bg_hex, fill_opacity=1.0, stroke_color=DIVIDER if bg_hex == CREAM else bg_hex, stroke_width=1.5,
            ).move_to([6.05, y_pos, 0.0])
            t1 = Text(top_txt, font=SANS, font_size=16, color=fg_hex).move_to([6.05, y_pos + 0.24, 0.0])
            t2 = Text(bot_txt, font=SANS, font_size=21, weight=BOLD, color=fg_hex).move_to([6.05, y_pos - 0.18, 0.0])
            return VGroup(r, t1, t2)

        p_ben = _pill("Loss -> Win", "Beneficial", TEAL, "#FFFFFF", 1.55)
        p_harm = _pill("Win -> Loss", "Harmful", CRIMSON, "#FFFFFF", 0.10)
        p_same = _pill("Same outcome", "No change", CREAM, NAVY, -1.35)

        eval_box = DashedVMobject(
            RoundedRectangle(
                corner_radius=0.06, width=14.6, height=0.62,
                stroke_color=NAVY, stroke_width=1.8,
            ).move_to([0.0, -2.72, 0.0]),
            num_dashes=46,
        )
        eval_txt = Text(
            "EVALUATION MATCHES: Play straight forward to 21 points — zero rewinding or peeking.",
            font=SANS, font_size=17, weight=BOLD, color=NAVY,
        ).move_to([0.0, -2.72, 0.0])

        self.play(
            LaggedStart(FadeIn(p_ben, shift=LEFT * 0.15), FadeIn(p_harm, shift=LEFT * 0.15), FadeIn(p_same, shift=LEFT * 0.15), lag_ratio=0.18),
            Create(eval_box),
            Write(eval_txt),
            run_time=1.15,
        )
        self.wait(2.2, frozen_frame=False)


class LivingPongMacroSearch(Scene):
    """Slide 12: Living Pong 31-Macro Search — Random -> Indago collapse -> Feedback 7x."""

    def construct(self) -> None:
        self.camera.background_color = ManimColor(BG_WHITE)

        # Left: Persistent MUST-navy Living Pong Court
        cc = np.array([-3.75, 0.35, 0.0])
        cw, ch = 6.9, 3.85
        court = make_must_court(
            cc, w=cw, h=ch, left_y=0.0, right_y=0.0, ball_rel=(-1.6, 0.0),
            left_color=AMBER, right_color=SKY,
        )
        lbl_l = Text("Challenger (student 29102)", font=SANS, font_size=18, weight=BOLD, color=NAVY).next_to(
            court["box"], UP, buff=0.14
        ).align_to(court["box"], LEFT)
        lbl_r = Text("Frozen 5M DQN", font=SANS, font_size=18, weight=BOLD, color=TEAL).next_to(
            court["box"], UP, buff=0.14
        ).align_to(court["box"], RIGHT)
        cap = Text(
            "Left paddle tests 31 legal short opening macros (4–16 steps)",
            font=SANS, font_size=16, color=MUTED,
        ).next_to(court["box"], DOWN, buff=0.18)

        # Right: 31-Bar Legal Macro Search Space Histogram
        bar_x0, bar_y0 = 0.65, 0.25
        bar_w_tot = 6.65
        n_macros = 31
        step_x = bar_w_tot / n_macros

        macro_hdr = Text("31 Legal Move Macros (Search Space)", font=SANS, font_size=21, weight=BOLD, color=NAVY).move_to(
            [bar_x0 + bar_w_tot / 2.0, 2.52, 0.0]
        )
        macro_base = Line([bar_x0 - 0.08, bar_y0, 0], [bar_x0 + bar_w_tot + 0.08, bar_y0, 0], color=NAVY, stroke_width=1.8)
        bars = VGroup()
        for k in range(n_macros):
            b = Rectangle(
                width=step_x * 0.66, height=0.22,
                fill_color=DIM_BAR, fill_opacity=0.90, stroke_width=0,
            ).move_to([bar_x0 + (k + 0.5) * step_x, bar_y0 + 0.11, 0.0])
            bars.add(b)

        # Stat card on bottom right
        stat_bg = RoundedRectangle(
            corner_radius=0.10, width=6.65, height=1.68,
            fill_color=CREAM, fill_opacity=1.0, stroke_color=DIVIDER, stroke_width=1.5,
        ).move_to([bar_x0 + bar_w_tot / 2.0, -0.95, 0.0])
        stat_tag = Text("RANDOM ASSISTANCE", font=SANS, font_size=15, weight=BOLD, color=SKY).move_to([bar_x0 + bar_w_tot / 2.0, -0.38, 0.0])
        stat_num = Text("15.9 / 24", font=MONO, font_size=40, weight=BOLD, color=NAVY).move_to([bar_x0 + bar_w_tot / 2.0, -0.96, 0.0])
        stat_sub = Text("distinct moves confirmed (25–28 / 31 swept in R1)", font=SANS, font_size=15, color=MUTED).move_to([bar_x0 + bar_w_tot / 2.0, -1.52, 0.0])

        # Bottom equal-budget strip
        budget_bg = RoundedRectangle(
            corner_radius=0.06, width=14.6, height=0.64,
            fill_color=NAVY, fill_opacity=1.0, stroke_width=0,
        ).move_to([0.0, -2.68, 0.0])
        budget_txt = Text(
            "Same 400,000 total frames per arm: ~17% search (~68k) + ~83% online training (~332k)",
            font=SANS, font_size=17, weight=BOLD, color="#FFFFFF",
        ).move_to([0.0, -2.68, 0.0])

        self.play(
            FadeIn(court["group"], lbl_l, lbl_r, cap),
            FadeIn(macro_hdr, macro_base, bars, stat_bg),
            FadeIn(budget_bg, budget_txt),
            run_time=0.70,
        )

        # Beat 1: Random Search sweeps broadly across the court & 25-28/31 bars
        rand_trails = VGroup()
        ghost_ys = [-1.25, -0.62, 0.0, 0.62, 1.25]
        land_ys = [-1.30, -0.35, 0.12, 0.72, 1.32]
        for gy, ly in zip(ghost_ys, land_ys):
            gp = Rectangle(width=0.11, height=0.52, fill_color=SKY, fill_opacity=0.35, stroke_color=SKY, stroke_width=1.2).move_to(
                cc + np.array([-cw / 2 + 0.36, gy, 0.0])
            )
            tr = DashedLine(
                cc + np.array([-cw / 2 + 0.50, gy, 0.0]),
                cc + np.array([cw / 2 - 0.52, ly, 0.0]),
                dash_length=0.14, color=SKY, stroke_width=2.0, stroke_opacity=0.80,
            )
            rand_trails.add(gp, tr)

        rng = np.random.default_rng(7)
        rand_idx = sorted(rng.choice(n_macros, size=26, replace=False).tolist())
        rand_anims = []
        for k in range(n_macros):
            h_new = float(rng.uniform(0.75, 1.48)) if k in rand_idx else 0.18
            col = SKY if k in rand_idx else DIM_BAR
            rand_anims.append(
                bars[k].animate.stretch_to_fit_height(h_new)
                .move_to([bar_x0 + (k + 0.5) * step_x, bar_y0 + h_new / 2.0, 0.0])
                .set_fill(col, opacity=0.95)
            )
        cap_1 = Text("Random explores broadly — tries ~15.9 distinct moves per 24 checks", font=SANS, font_size=16, weight=BOLD, color=TEAL).next_to(
            court["box"], DOWN, buff=0.18
        )
        self.play(
            LaggedStart(*[Create(t) for t in rand_trails], lag_ratio=0.05),
            LaggedStart(*rand_anims, lag_ratio=0.02),
            court["l_pad"].animate.move_to(cc + np.array([-cw / 2 + 0.36, -0.82, 0.0])),
            court["ball"].animate.move_to(cc + np.array([2.2, 0.65, 0.0])),
            FadeIn(stat_tag, stat_num, stat_sub),
            Succession(FadeOut(cap, run_time=0.22), FadeIn(cap_1, run_time=0.40)),
            run_time=1.35,
        )
        self.wait(1.3, frozen_frame=False)

        # Beat 2: Existing Indago collapses to 1.4 distinct moves (574/576 identical!)
        hot_idx = {7, 15}
        indago_anims = []
        for k in range(n_macros):
            if k in hot_idx:
                h_new = 1.85 if k == 15 else 1.38
                col = CRIMSON
            else:
                h_new = 0.16
                col = DIM_BAR
            indago_anims.append(
                bars[k].animate.stretch_to_fit_height(h_new)
                .move_to([bar_x0 + (k + 0.5) * step_x, bar_y0 + h_new / 2.0, 0.0])
                .set_fill(col, opacity=0.95)
            )
        lock_halo = RoundedRectangle(
            corner_radius=0.05, width=0.30, height=0.80,
            fill_color=CRIMSON, fill_opacity=0.22, stroke_color=CRIMSON, stroke_width=2.0,
        ).move_to(cc + np.array([-cw / 2 + 0.36, 0.78, 0.0]))
        indago_arrows = VGroup(
            lock_halo,
            Arrow(cc + np.array([-cw / 2 + 0.50, 0.82, 0.0]), cc + np.array([cw / 2 - 0.30, -0.95, 0.0]), buff=0, color=CRIMSON, stroke_width=3.6, max_tip_length_to_length_ratio=0.05),
            Arrow(cc + np.array([-cw / 2 + 0.50, 0.62, 0.0]), cc + np.array([cw / 2 - 0.30, -0.62, 0.0]), buff=0, color=AMBER, stroke_width=2.6, max_tip_length_to_length_ratio=0.05),
        )
        stat_tag_2 = Text("EXISTING INDAGO (LAZY COLLAPSE)", font=SANS, font_size=15, weight=BOLD, color=CRIMSON).move_to(stat_tag)
        stat_num_2 = Text("1.4 / 24", font=MONO, font_size=40, weight=BOLD, color=CRIMSON).move_to(stat_num)
        stat_sub_2 = Text("reuses 1–5 moves · 574/576 identical to exhaustive", font=SANS, font_size=15, color=CRIMSON).move_to(stat_sub)
        cap_2 = Text("Existing Indago locks onto 1–2 repeating moves (1.4 distinct)", font=SANS, font_size=16, weight=BOLD, color=CRIMSON).next_to(
            court["box"], DOWN, buff=0.18
        )
        self.play(
            FadeOut(rand_trails, run_time=0.40),
            *indago_anims,
            Create(indago_arrows),
            court["l_pad"].animate.move_to(cc + np.array([-cw / 2 + 0.36, 0.78, 0.0])),
            court["ball"].animate.move_to(cc + np.array([cw / 2 - 0.25, -0.95, 0.0])),
            court["r_pad"].animate.move_to(cc + np.array([cw / 2 - 0.36, 0.70, 0.0])).set_fill(CRIMSON),
            Succession(
                FadeOut(VGroup(stat_tag, stat_num, stat_sub, cap_1), run_time=0.22),
                FadeIn(VGroup(stat_tag_2, stat_num_2, stat_sub_2, cap_2), run_time=0.45),
            ),
            run_time=1.35,
        )
        self.wait(1.6, frozen_frame=False)

        # Beat 3: Our Feedback Net-Benefit widens exploration 7x (1.4 -> 9.9 distinct moves!)
        fb_idx = {3, 6, 9, 12, 15, 18, 21, 24, 27, 29}
        fb_anims = []
        for k in range(n_macros):
            if k in fb_idx:
                h_new = float(rng.uniform(1.05, 1.72))
                col = TEAL
            else:
                h_new = 0.18
                col = DIM_BAR
            fb_anims.append(
                bars[k].animate.stretch_to_fit_height(h_new)
                .move_to([bar_x0 + (k + 0.5) * step_x, bar_y0 + h_new / 2.0, 0.0])
                .set_fill(col, opacity=0.96)
            )
        fb_trails = VGroup()
        for gy, ly in [(-0.95, 0.85), (-0.25, -0.55), (0.45, 0.25), (1.05, -0.95)]:
            arr = Arrow(
                cc + np.array([-cw / 2 + 0.50, gy, 0.0]),
                cc + np.array([cw / 2 - 0.36, ly, 0.0]),
                buff=0, color=TEAL, stroke_width=2.8, max_tip_length_to_length_ratio=0.05,
            )
            fb_trails.add(arr)

        stat_tag_3 = Text("OUR FEEDBACK NET-BENEFIT (3 REFITS)", font=SANS, font_size=15, weight=BOLD, color=TEAL).move_to(stat_tag_2)
        stat_num_3 = Text("1.4 -> 9.9 / 24", font=MONO, font_size=38, weight=BOLD, color=TEAL).move_to(stat_num_2)
        stat_sub_3 = Text("7x wider exploration at exact same 400k budget!", font=SANS, font_size=15, weight=BOLD, color=NAVY).move_to(stat_sub_2)
        cap_3 = Text("Curiosity + disagreement bonus unlocks 9.9 distinct moves (7x wider)", font=SANS, font_size=16, weight=BOLD, color=TEAL).next_to(
            court["box"], DOWN, buff=0.18
        )
        self.play(
            FadeOut(indago_arrows, run_time=0.40),
            *fb_anims,
            LaggedStart(*[Create(a) for a in fb_trails], lag_ratio=0.10),
            court["l_pad"].animate.move_to(cc + np.array([-cw / 2 + 0.36, -0.25, 0.0])),
            court["ball"].animate.move_to(cc + np.array([1.6, -0.35, 0.0])),
            court["r_pad"].animate.move_to(cc + np.array([cw / 2 - 0.36, 0.10, 0.0])).set_fill(SKY),
            Succession(
                FadeOut(VGroup(stat_tag_2, stat_num_2, stat_sub_2, cap_2), run_time=0.22),
                FadeIn(VGroup(stat_tag_3, stat_num_3, stat_sub_3, cap_3), run_time=0.45),
            ),
            run_time=1.45,
        )
        self.wait(2.4, frozen_frame=False)
