"""
S-NEM 7-State Animation — LaTeX-Free Version
Uses Manim's Cairo text renderer (no latex/dvisvgm needed).
All math symbols are rendered via Unicode or Tex with pdflatex.
"""
from manim import *
import numpy as np

# ─── Colour Palette ─────────────────────────────────────────────────────────
C_S      = "#4FC3F7"   # light blue   – Susceptible
C_E      = "#FFB74D"   # amber        – Exposed
C_V      = "#FFF176"   # yellow       – Viewer
C_P      = "#F48FB1"   # pink         – Passive Engager
C_I      = "#EF5350"   # red          – Active Sharer
C_B      = "#CE93D8"   # purple       – Booster
C_R      = "#66BB6A"   # green        – Recovered
C_BG     = "#0D0D1A"   # near-black   – background
C_ARROW  = "#B0BEC5"   # cool grey    – arrows
C_GOLD   = "#FFD54F"   # gold         – highlight
C_TEXT   = "#ECEFF1"   # off-white    – text


# ─── Scene 1 : State Legend ──────────────────────────────────────────────────
class Scene1_StateLegend(Scene):
    def construct(self):
        self.camera.background_color = C_BG

        title = Text("S-NEM: The 7 Engagement States",
                      font_size=44, color=C_GOLD, weight=BOLD)
        underline = Line(LEFT * 4.5, RIGHT * 4.5, color=C_GOLD, stroke_width=2)
        title.to_edge(UP, buff=0.35)
        underline.next_to(title, DOWN, buff=0.08)
        self.play(Write(title, run_time=1.2), GrowFromCenter(underline))
        self.wait(0.3)

        states = [
            (C_S, "S", "Susceptible",    "Never exposed to the content"),
            (C_E, "E", "Exposed",         "Content has appeared in the feed"),
            (C_V, "V", "Viewer",          "Passive consumption – read/watched"),
            (C_P, "P", "Passive Engager", "Low-effort interaction (like, react)"),
            (C_I, "I", "Active Sharer",   "Re-shares and creates new posts"),
            (C_B, "B", "Booster",         "Influencer-level amplification"),
            (C_R, "R", "Recovered",       "Disengaged / immune to re-spread"),
        ]

        cards = VGroup()
        for color, sym, name, desc in states:
            dot = Circle(radius=0.32, color=color,
                         fill_color=color, fill_opacity=1)
            sym_txt = Text(sym, font_size=26,
                           color=C_BG, weight=BOLD).move_to(dot)
            name_txt = Text(name, font_size=26, color=color, weight=BOLD)
            desc_txt = Text(desc, font_size=20, color=C_TEXT)
            name_txt.next_to(dot, RIGHT, buff=0.25)
            desc_txt.next_to(name_txt, RIGHT, buff=0.4)
            card = VGroup(dot, sym_txt, name_txt, desc_txt)
            cards.add(card)

        cards.arrange(DOWN, aligned_edge=LEFT, buff=0.32)
        cards.next_to(underline, DOWN, buff=0.4)
        cards.to_edge(LEFT, buff=0.7)

        for card in cards:
            self.play(
                FadeIn(card[0], scale=0.5),
                Write(card[1]),
                Write(card[2]),
                FadeIn(card[3], shift=RIGHT * 0.25),
                run_time=0.42
            )

        self.wait(2)

        anims = [Flash(card[0], color=card[0].color, flash_radius=0.48,
                       line_length=0.15, num_lines=8)
                 for card in cards]
        self.play(*anims, run_time=0.8)
        self.wait(1.5)
        self.play(FadeOut(VGroup(title, underline, cards)))


# ─── Scene 2 : Full Transition Diagram ───────────────────────────────────────
class Scene2_TransitionDiagram(Scene):

    def make_node(self, symbol, color, pos):
        circle = Circle(radius=0.48, color=color,
                        fill_color=color, fill_opacity=0.85, stroke_width=3)
        circle.move_to(pos)
        label = Text(symbol, font_size=30, color=C_BG, weight=BOLD).move_to(circle)
        return VGroup(circle, label)

    def edge(self, a, b, color=C_ARROW):
        return Arrow(
            a.get_center(), b.get_center(),
            buff=0.5, color=color, stroke_width=2.2, tip_length=0.18,
            max_stroke_width_to_length_ratio=999,
        )

    def construct(self):
        self.camera.background_color = C_BG

        title = Text("State-Transition Diagram",
                     font_size=40, color=C_GOLD, weight=BOLD).to_edge(UP, buff=0.30)
        underline = Line(LEFT * 3.5, RIGHT * 3.5, color=C_GOLD,
                         stroke_width=1.5).next_to(title, DOWN, buff=0.08)
        self.play(Write(title), GrowFromCenter(underline))
        self.wait(0.2)

        pos = {
            "S": np.array([-5.5,  0.0, 0]),
            "E": np.array([-2.8,  0.0, 0]),
            "V": np.array([-0.2, -1.8, 0]),
            "P": np.array([-0.2,  0.0, 0]),
            "B": np.array([-0.2,  1.8, 0]),
            "I": np.array([ 2.5, -0.9, 0]),
            "R": np.array([ 5.2,  0.0, 0]),
        }
        colors = {"S":C_S,"E":C_E,"V":C_V,"P":C_P,"B":C_B,"I":C_I,"R":C_R}
        nodes = {k: self.make_node(k, colors[k], pos[k]) for k in pos}

        names = {"S":"Susceptible","E":"Exposed","V":"Viewer",
                 "P":"Passive","B":"Booster","I":"Sharer","R":"Recovered"}
        name_labels = {}
        for k in nodes:
            lbl = Text(names[k], font_size=18, color=colors[k])
            lbl.next_to(nodes[k], DOWN, buff=0.13)
            name_labels[k] = lbl

        # ── S appears ──
        self.play(FadeIn(nodes["S"], scale=0.6), FadeIn(name_labels["S"]))
        self.wait(0.3)

        # ── S ──Λᵢ──► E ──
        a_se = self.edge(nodes["S"], nodes["E"], color=C_GOLD)
        l_se = Text("Λᵢ", font_size=26, color=C_GOLD).next_to(a_se, UP, buff=0.12)
        self.play(FadeIn(nodes["E"], scale=0.6), FadeIn(name_labels["E"]))
        self.play(GrowArrow(a_se), FadeIn(l_se, shift=UP*0.2))
        self.wait(0.4)

        # ── E branches ──
        self.play(
            FadeIn(nodes["V"], scale=0.6), FadeIn(name_labels["V"]),
            FadeIn(nodes["P"], scale=0.6), FadeIn(name_labels["P"]),
            FadeIn(nodes["B"], scale=0.6), FadeIn(name_labels["B"]),
        )
        a_ev = self.edge(nodes["E"], nodes["V"]); l_ev = Text("ε", font_size=26, color=C_TEXT).next_to(a_ev.get_center(), LEFT, buff=0.14)
        a_ep = self.edge(nodes["E"], nodes["P"]); l_ep = Text("ρ", font_size=26, color=C_TEXT).next_to(a_ep, UP, buff=0.10)
        a_eb = self.edge(nodes["E"], nodes["B"]); l_eb = Text("μ", font_size=26, color=C_TEXT).next_to(a_eb.get_center(), LEFT, buff=0.14)
        self.play(
            GrowArrow(a_ev), FadeIn(l_ev),
            GrowArrow(a_ep), FadeIn(l_ep),
            GrowArrow(a_eb), FadeIn(l_eb),
        )
        self.wait(0.8)

        # ── I and R appear ──
        self.play(
            FadeIn(nodes["I"], scale=0.6), FadeIn(name_labels["I"]),
            FadeIn(nodes["R"], scale=0.6), FadeIn(name_labels["R"]),
        )
        a_vi = self.edge(nodes["V"], nodes["I"]); l_vi = Text("η", font_size=26, color=C_TEXT).next_to(a_vi.get_center(), DOWN, buff=0.12)
        a_vp = self.edge(nodes["V"], nodes["P"]); l_vp = Text("ν", font_size=26, color=C_TEXT).next_to(a_vp, RIGHT, buff=0.10)
        a_pi = self.edge(nodes["P"], nodes["I"]); l_pi = Text("ζ", font_size=26, color=C_TEXT).next_to(a_pi, RIGHT, buff=0.10)
        a_pr = self.edge(nodes["P"], nodes["R"]); l_pr = Text("τ", font_size=26, color=C_TEXT).next_to(a_pr, UP, buff=0.10)
        a_ir = self.edge(nodes["I"], nodes["R"]); l_ir = Text("γᵢ", font_size=26, color=C_TEXT).next_to(a_ir.get_center(), DOWN, buff=0.12)
        a_ib = self.edge(nodes["I"], nodes["B"]); l_ib = Text("β_boost", font_size=20, color=C_TEXT).next_to(a_ib.get_center(), RIGHT, buff=0.10)
        a_br = self.edge(nodes["B"], nodes["R"]); l_br = Text("γB", font_size=26, color=C_TEXT).next_to(a_br.get_center(), UP, buff=0.12)

        self.play(
            GrowArrow(a_vi), FadeIn(l_vi),
            GrowArrow(a_vp), FadeIn(l_vp),
            GrowArrow(a_pi), FadeIn(l_pi),
            GrowArrow(a_pr), FadeIn(l_pr),
            run_time=1.0
        )
        self.play(
            GrowArrow(a_ir), FadeIn(l_ir),
            GrowArrow(a_ib), FadeIn(l_ib),
            GrowArrow(a_br), FadeIn(l_br),
            run_time=1.0
        )
        self.wait(1.0)

        # ── Conservation law banner ──
        cons_box = RoundedRectangle(
            corner_radius=0.15, width=8.0, height=0.78,
            color=C_GOLD, fill_color=C_BG, fill_opacity=0.93, stroke_width=1.8
        ).to_edge(DOWN, buff=0.22)
        cons_eq = Text(
            "Sᵢ + Eᵢ + Vᵢ + Pᵢ + Iᵢ + Bᵢ + Rᵢ = 1   ∀i, t",
            font_size=28, color=C_GOLD
        ).move_to(cons_box)
        self.play(DrawBorderThenFill(cons_box), Write(cons_eq))
        self.play(cons_box.animate.set_stroke(color=WHITE, width=3), run_time=0.3)
        self.play(cons_box.animate.set_stroke(color=C_GOLD, width=1.8), run_time=0.3)
        self.wait(2.5)
        self.play(*[FadeOut(m) for m in self.mobjects])


# ─── Scene 3 : Semantic Transmission Deep-Dive ───────────────────────────────
class Scene3_SemanticTransmission(Scene):
    def construct(self):
        self.camera.background_color = C_BG

        title = Text("Semantic Transmission: How Infection Spreads",
                     font_size=36, color=C_GOLD, weight=BOLD).to_edge(UP, buff=0.30)
        underline = Line(LEFT * 5.0, RIGHT * 5.0, color=C_GOLD,
                         stroke_width=1.5).next_to(title, DOWN, buff=0.08)
        self.play(Write(title), GrowFromCenter(underline))
        self.wait(0.3)

        # ── Two nodes ──
        node_j = Circle(radius=0.55, color=C_I, fill_color=C_I, fill_opacity=0.85).move_to(LEFT * 3.5)
        lbl_j  = Text("j", font_size=34, color=C_BG, weight=BOLD).move_to(node_j)
        type_j = Text("Active Sharer (I)", font_size=18, color=C_I).next_to(node_j, DOWN, buff=0.15)

        node_i = Circle(radius=0.55, color=C_S, fill_color=C_S, fill_opacity=0.85).move_to(RIGHT * 3.5)
        lbl_i  = Text("i", font_size=34, color=C_BG, weight=BOLD).move_to(node_i)
        type_i = Text("Susceptible (S)", font_size=18, color=C_S).next_to(node_i, DOWN, buff=0.15)

        self.play(
            FadeIn(node_j, scale=0.5), Write(lbl_j), Write(type_j),
            FadeIn(node_i, scale=0.5), Write(lbl_i), Write(type_i),
        )
        self.wait(0.5)

        edge = Arrow(node_j.get_right(), node_i.get_left(),
                     buff=0.1, color=C_ARROW, stroke_width=2.5, tip_length=0.22)
        self.play(GrowArrow(edge))
        self.wait(0.3)

        # ── Master formula box ──
        formula_box = RoundedRectangle(
            corner_radius=0.18, width=9.0, height=1.05,
            color=C_GOLD, fill_color="#12122A", fill_opacity=0.97, stroke_width=2
        ).to_edge(DOWN, buff=0.22)
        formula = Text("βᵢⱼ  =  ℓⱼ  ·  β₀  ·  ψⱼ  ·  ϕᵢⱼ",
                       font_size=36, color=C_TEXT).move_to(formula_box)
        self.play(DrawBorderThenFill(formula_box), Write(formula))
        self.wait(0.5)

        # ── Factor 1: Influence ──
        fact1 = VGroup(
            Text("① Influence Score  ℓⱼ", font_size=26, color=C_GOLD, weight=BOLD),
            Text("∝  follower count / network centrality", font_size=22, color=C_TEXT),
        ).arrange(RIGHT, buff=0.3).next_to(underline, DOWN, buff=0.55)
        self.play(node_j.animate.set_stroke(color=C_GOLD, width=5), Write(fact1))
        self.wait(1.2)
        self.play(node_j.animate.set_stroke(color=C_I, width=3), FadeOut(fact1))

        # ── Factor 2: Topic Resonance ──
        fact2 = VGroup(
            Text("② Topic Resonance  ψⱼ", font_size=26, color=C_E, weight=BOLD),
            Text("σ( α (uⱼᵀ m − θ) )    reflects content–user alignment", font_size=20, color=C_TEXT),
        ).arrange(RIGHT, buff=0.3).next_to(underline, DOWN, buff=0.55)
        self.play(node_j.animate.set_stroke(color=C_E, width=5), Write(fact2))
        self.wait(1.2)
        self.play(node_j.animate.set_stroke(color=C_I, width=3), FadeOut(fact2))

        # ── Factor 3: Homophily ──
        fact3 = VGroup(
            Text("③ Homophily  ϕᵢⱼ", font_size=26, color=C_P, weight=BOLD),
            Text("1 + λ max(0, uᵢᵀ uⱼ)    sender–receiver similarity", font_size=20, color=C_TEXT),
        ).arrange(RIGHT, buff=0.3).next_to(underline, DOWN, buff=0.55)
        self.play(edge.animate.set_color(C_P).set_stroke(width=5), Write(fact3))
        self.wait(1.2)
        self.play(edge.animate.set_color(C_ARROW).set_stroke(width=2.5), FadeOut(fact3))

        # ── Transmission pulse ──
        pulse = Dot(radius=0.15, color=C_I, fill_opacity=1).move_to(node_j.get_right())
        infection_text = Text("Transmission event!", font_size=24, color=C_I).next_to(edge, UP, buff=0.2)
        self.play(FadeIn(pulse, scale=0.3), Write(infection_text))
        self.play(pulse.animate.move_to(node_i.get_left()), run_time=1.0, rate_func=linear)

        # S → E
        self.play(
            FadeOut(pulse),
            node_i.animate.set_fill(color=C_E).set_stroke(color=C_E),
            FadeOut(type_i),
            run_time=0.6
        )
        new_type_i = Text("Exposed (E)", font_size=18, color=C_E).next_to(node_i, DOWN, buff=0.15)
        self.play(Write(new_type_i))
        self.play(Flash(node_i, color=C_E, flash_radius=0.8, line_length=0.25, num_lines=12))
        self.wait(2)
        self.play(*[FadeOut(m) for m in self.mobjects])


# ─── Scene 4 : Recovery Rate ─────────────────────────────────────────────────
class Scene4_RecoveryRate(Scene):
    def construct(self):
        self.camera.background_color = C_BG

        title = Text("Content-Dependent Recovery Rate  γᵢ",
                     font_size=38, color=C_GOLD, weight=BOLD).to_edge(UP, buff=0.30)
        underline = Line(LEFT * 4.5, RIGHT * 4.5, color=C_GOLD,
                         stroke_width=1.5).next_to(title, DOWN, buff=0.08)
        self.play(Write(title), GrowFromCenter(underline))
        self.wait(0.3)

        formula = Text("γᵢ  =  γ₀ ( 1 − κ cos(uᵢ, m) )",
                       font_size=40, color=C_TEXT).next_to(underline, DOWN, buff=0.6)
        self.play(Write(formula))
        self.wait(0.5)

        # ── Two users ──
        nodeA = Circle(radius=0.48, color=C_I, fill_color=C_I, fill_opacity=0.85).move_to(LEFT * 3.5 + DOWN * 1.6)
        lblA  = Text("i", font_size=30, color=C_BG, weight=BOLD).move_to(nodeA)
        descA = Text("High Alignment\ncos(uᵢ, m) ≈ 1", font_size=20, color=C_I).next_to(nodeA, DOWN, buff=0.15)
        rateA = Text("γᵢ → γ₀(1−κ)   ↓  stays engaged longer", font_size=20, color=C_I).next_to(descA, DOWN, buff=0.12)

        nodeB = Circle(radius=0.48, color=C_R, fill_color=C_R, fill_opacity=0.85).move_to(RIGHT * 3.5 + DOWN * 1.6)
        lblB  = Text("i", font_size=30, color=C_BG, weight=BOLD).move_to(nodeB)
        descB = Text("Low Alignment\ncos(uᵢ, m) ≈ −1", font_size=20, color=C_R).next_to(nodeB, DOWN, buff=0.15)
        rateB = Text("γᵢ → γ₀(1+κ)   ↑  recovers quickly", font_size=20, color=C_R).next_to(descB, DOWN, buff=0.12)

        self.play(
            FadeIn(nodeA, scale=0.5), Write(lblA), Write(descA),
            FadeIn(nodeB, scale=0.5), Write(lblB), Write(descB),
        )
        self.wait(0.4)
        self.play(Write(rateA), Write(rateB))
        self.wait(0.8)

        # Pulses and recovery
        self.play(Flash(nodeA, color=C_I, flash_radius=0.7, line_length=0.2, num_lines=10))
        self.play(nodeB.animate.set_fill(color=C_R).set_stroke(color=C_R))

        # Herd immunity banner
        herd_box = RoundedRectangle(
            corner_radius=0.15, width=10.5, height=1.0,
            color=C_R, fill_color="#0D1A0D", fill_opacity=0.95, stroke_width=1.5
        ).to_edge(DOWN, buff=0.22)
        herd_text = Text(
            "Semantic Herd Immunity: users with cos(uᵢ, m) < θ  act as naturally immune nodes",
            font_size=20, color=C_R
        ).move_to(herd_box)
        self.play(DrawBorderThenFill(herd_box), Write(herd_text))
        self.wait(2.5)
        self.play(*[FadeOut(m) for m in self.mobjects])


# ─── Scene 5 : ODE System ────────────────────────────────────────────────────
class Scene5_ODESystem(Scene):
    def construct(self):
        self.camera.background_color = C_BG

        title = Text("Mean-Field ODE System",
                     font_size=42, color=C_GOLD, weight=BOLD).to_edge(UP, buff=0.30)
        underline = Line(LEFT * 4.0, RIGHT * 4.0, color=C_GOLD,
                         stroke_width=1.5).next_to(title, DOWN, buff=0.08)
        self.play(Write(title), GrowFromCenter(underline))
        self.wait(0.3)

        odes = [
            (C_S,  "dSᵢ/dt  =  − Sᵢ Λᵢ"),
            (C_E,  "dEᵢ/dt  =  Sᵢ Λᵢ − (ε + ρ + μ) Eᵢ"),
            (C_V,  "dVᵢ/dt  =  ε Eᵢ − (η + ν) Vᵢ"),
            (C_P,  "dPᵢ/dt  =  ρ Eᵢ + ν Vᵢ − (ζ + τ) Pᵢ"),
            (C_I,  "dIᵢ/dt  =  η Vᵢ + ζ Pᵢ − γᵢ Iᵢ"),
            (C_B,  "dBᵢ/dt  =  μ Eᵢ + β_boost Iᵢ − γB Bᵢ"),
            (C_R,  "dRᵢ/dt  =  γᵢ Iᵢ + γB Bᵢ + τ Pᵢ"),
        ]

        ode_group = VGroup()
        for color, eq in odes:
            dot = Circle(radius=0.12, color=color, fill_color=color, fill_opacity=1)
            txt = Text(eq, font_size=26, color=C_TEXT)
            txt.next_to(dot, RIGHT, buff=0.22)
            row = VGroup(dot, txt)
            ode_group.add(row)

        ode_group.arrange(DOWN, aligned_edge=LEFT, buff=0.28)
        ode_group.next_to(underline, DOWN, buff=0.4)
        ode_group.to_edge(LEFT, buff=1.0)

        for i, row in enumerate(ode_group):
            color = odes[i][0]
            self.play(
                GrowFromCenter(row[0]),
                Write(row[1]),
                run_time=0.5
            )

        self.wait(1.0)

        # Force of exposure callout
        callout_box = RoundedRectangle(
            corner_radius=0.15, width=8.5, height=0.82,
            color=C_GOLD, fill_color="#1A1A00", fill_opacity=0.95, stroke_width=1.8
        ).to_edge(DOWN, buff=0.22)
        callout_txt = Text(
            "Λᵢ(t)  =  Σⱼ Aᵢⱼ βᵢⱼ [ Iⱼ + ηB Bⱼ ]    where   βᵢⱼ = ℓⱼ · β₀ · ψⱼ · ϕᵢⱼ",
            font_size=22, color=C_GOLD
        ).move_to(callout_box)
        self.play(DrawBorderThenFill(callout_box), Write(callout_txt))
        self.play(callout_box.animate.set_stroke(color=WHITE, width=3), run_time=0.3)
        self.play(callout_box.animate.set_stroke(color=C_GOLD, width=1.8), run_time=0.3)
        self.wait(3)
        self.play(*[FadeOut(m) for m in self.mobjects])


# ─── To render all scenes ─────────────────────────────────────────────────────
# export PATH="/opt/homebrew/Cellar/texlive/20260301/bin:/opt/homebrew/bin:$PATH"
# manim -qh snem_7_state_anim.py Scene1_StateLegend Scene2_TransitionDiagram Scene3_SemanticTransmission Scene4_RecoveryRate Scene5_ODESystem
