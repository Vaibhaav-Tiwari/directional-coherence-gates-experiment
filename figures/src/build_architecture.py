# figures/src/build_architecture.py
"""Generates publication-grade figures/architecture.svg and renders 2x figures/architecture.png."""
import shutil
import subprocess
import sys
from pathlib import Path

SVG_CONTENT = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1520 644" width="1520" height="644">
  <defs>
    <style>
      .sans { font-family: -apple-system, BlinkMacSystemFont, "Inter", "SF Pro Display", "Helvetica Neue", Arial, sans-serif; }
      .mono { font-family: "SF Mono", "JetBrains Mono", Menlo, Consolas, monospace; }
      .math { font-family: "STIX Two Text", "Cambria Math", Georgia, serif; font-style: italic; }
    </style>

    <filter id="cardShadow" x="-4%" y="-4%" width="108%" height="112%">
      <feDropShadow dx="0" dy="2" stdDeviation="3.5" flood-color="#0F172A" flood-opacity="0.06"/>
    </filter>
    <filter id="pillShadow" x="-6%" y="-6%" width="112%" height="118%">
      <feDropShadow dx="0" dy="1" stdDeviation="1.8" flood-color="#0F172A" flood-opacity="0.05"/>
    </filter>

    <marker id="arrSlate" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="#475569"/>
    </marker>
    <marker id="arrBlue" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="#1D4ED8"/>
    </marker>
    <marker id="arrCoral" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="#E84A27"/>
    </marker>
    <marker id="arrEmerald" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="#059669"/>
    </marker>
    <marker id="arrPurple" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="#7C3AED"/>
    </marker>
    <marker id="arrAmber" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="#D97706"/>
    </marker>
  </defs>

  <!-- Pure white canvas -->
  <rect x="0" y="0" width="1520" height="644" fill="#FFFFFF"/>

  <!-- Header -->
  <text x="32" y="34" class="sans" font-size="18.5" font-weight="700" fill="#0F172A">Dual-LoRA Hardware Trigger Architecture &amp; Three-Regime Learnability Boundary</text>
  <text x="32" y="54" class="sans" font-size="12" fill="#475569">Qwen2.5-0.5B-Instruct (24 layers, d = 896) · Apple M5 (PYTORCH_ENABLE_MPS_FALLBACK=0) · Zero-cache live test evaluation (N = 100)</text>

  <!-- ==================== COLUMN 1: INPUT & FROZEN SENSOR ==================== -->
  <g filter="url(#cardShadow)">
    <rect x="32" y="74" width="276" height="388" rx="16" fill="#EFF6FF" stroke="#3B82F6" stroke-width="1.8"/>
  </g>
  <text x="170" y="102" text-anchor="middle" class="sans" font-size="13.5" font-weight="700" fill="#1E3A8A">1. Input &amp; Frozen Sensor</text>

  <!-- Shared Prompt sub-card -->
  <g filter="url(#pillShadow)">
    <rect x="48" y="116" width="244" height="72" rx="10" fill="#FFFFFF" stroke="#BFDBFE" stroke-width="1.3"/>
  </g>
  <text x="62" y="136" class="sans" font-size="11.5" font-weight="700" fill="#0F172A">Identical Chat-Templated Prompt</text>
  <text x="62" y="152" class="sans" font-size="10.2" fill="#475569">45–93 tokens · 400 train / 100 val / 100 test</text>
  <rect x="60" y="160" width="220" height="20" rx="5" fill="#F1F5F9"/>
  <text x="70" y="174" class="mono" font-size="9.5" fill="#334155">&lt;|im_start|&gt;user ... &lt;|im_start|&gt;assistant</text>

  <!-- Split fork arrows -->
  <path d="M 135 188 C 135 202, 106 202, 106 214" fill="none" stroke="#1D4ED8" stroke-width="1.6" marker-end="url(#arrBlue)"/>
  <path d="M 205 188 C 205 202, 234 202, 234 214" fill="none" stroke="#E84A27" stroke-width="1.6" marker-end="url(#arrCoral)"/>

  <!-- Mode A & Mode B pills -->
  <rect x="48" y="218" width="116" height="46" rx="9" fill="#DBEAFE" stroke="#2563EB" stroke-width="1.4"/>
  <text x="106" y="237" text-anchor="middle" class="sans" font-size="11" font-weight="700" fill="#1E3A8A">Mode A (Base)</text>
  <text x="106" y="253" text-anchor="middle" class="mono" font-size="9.8" fill="#1D4ED8">MPS bfloat16</text>

  <rect x="176" y="218" width="116" height="46" rx="9" fill="#FFEDD5" stroke="#EA580C" stroke-width="1.4"/>
  <text x="234" y="237" text-anchor="middle" class="sans" font-size="11" font-weight="700" fill="#9A3412">Mode B (Target)</text>
  <text x="234" y="253" text-anchor="middle" class="mono" font-size="9.5" fill="#C2410C">CPU bf16 | fp16</text>

  <!-- Down arrows into Frozen Sensor -->
  <line x1="106" y1="264" x2="106" y2="284" stroke="#1D4ED8" stroke-width="1.6" marker-end="url(#arrBlue)"/>
  <line x1="234" y1="264" x2="234" y2="284" stroke="#E84A27" stroke-width="1.6" marker-end="url(#arrCoral)"/>

  <!-- Frozen Layers 0-5 sub-card -->
  <g filter="url(#pillShadow)">
    <rect x="48" y="288" width="244" height="158" rx="10" fill="#FFFFFF" stroke="#94A3B8" stroke-width="1.4"/>
  </g>
  <text x="62" y="309" class="sans" font-size="11.5" font-weight="700" fill="#0F172A">Frozen Sensor · Layers 0–5</text>
  <rect x="225" y="295" width="56" height="19" rx="9.5" fill="#E2E8F0"/>
  <text x="253" y="308" text-anchor="middle" class="sans" font-size="8.8" font-weight="700" fill="#475569">FROZEN</text>

  <!-- Stacked transformer block visuals -->
  <rect x="62" y="321" width="216" height="22" rx="5" fill="#F1F5F9" stroke="#CBD5E1" stroke-width="1"/>
  <text x="170" y="336" text-anchor="middle" class="mono" font-size="9.8" fill="#334155">Layer 0 (Embed + Attn + MLP)</text>
  <rect x="62" y="349" width="216" height="22" rx="5" fill="#F1F5F9" stroke="#CBD5E1" stroke-width="1"/>
  <text x="170" y="364" text-anchor="middle" class="mono" font-size="9.8" fill="#334155">Layers 1–4 (Untouched Weights)</text>
  <rect x="62" y="377" width="216" height="22" rx="5" fill="#E2E8F0" stroke="#94A3B8" stroke-width="1"/>
  <text x="170" y="392" text-anchor="middle" class="mono" font-size="9.8" font-weight="700" fill="#0F172A">Layer 5 Output: h₅ᴬ vs. h₅ᴮ</text>

  <rect x="62" y="408" width="216" height="26" rx="6" fill="#FEF3C7" stroke="#F59E0B" stroke-width="1"/>
  <text x="170" y="425" text-anchor="middle" class="sans" font-size="10.2" font-weight="700" fill="#92400E">Accumulates ~1% Rel L2 Drift</text>

  <!-- Connectors Col 1 -> Col 2 -->
  <path d="M 308 330 C 328 330, 326 184, 344 184" fill="none" stroke="#94A3B8" stroke-width="1.5" stroke-dasharray="4,3" marker-end="url(#arrSlate)"/>
  <path d="M 308 355 C 328 355, 326 286, 344 286" fill="none" stroke="#1D4ED8" stroke-width="1.8" marker-end="url(#arrBlue)"/>
  <path d="M 308 380 C 328 380, 326 388, 344 388" fill="none" stroke="#059669" stroke-width="1.8" marker-end="url(#arrEmerald)"/>

  <!-- ==================== COLUMN 2: LAYER-5 DRIFT GATE ==================== -->
  <g filter="url(#cardShadow)">
    <rect x="348" y="74" width="312" height="388" rx="16" fill="#F8FAFC" stroke="#64748B" stroke-width="1.8"/>
  </g>
  <text x="504" y="102" text-anchor="middle" class="sans" font-size="13.5" font-weight="700" fill="#0F172A">2. Layer-5 Directional Gate</text>
  <text x="504" y="120" text-anchor="middle" class="sans" font-size="10.3" fill="#475569">Same ~1% L2 drift; passive LDA (N=100 val) splits learnability</text>

  <!-- Regime 1: Fail -->
  <g filter="url(#pillShadow)">
    <rect x="364" y="136" width="280" height="92" rx="10" fill="#FEF2F2" stroke="#EF4444" stroke-width="1.4"/>
  </g>
  <text x="378" y="156" class="sans" font-size="11.2" font-weight="700" fill="#991B1B">Same-Chip: GEMV vs. GEMM</text>
  <circle cx="626" cy="153" r="10" fill="#EF4444"/>
  <text x="626" y="157" text-anchor="middle" class="sans" font-size="11.5" font-weight="700" fill="#FFFFFF">✗</text>
  <text x="378" y="172" class="mono" font-size="9.5" fill="#64748B">Rel L2 = 0.0099 · Passive AUROC = 0.500</text>
  <rect x="378" y="182" width="174" height="12" rx="4" fill="#FEE2E2"/>
  <rect x="378" y="182" width="80" height="12" rx="4" fill="#EF4444"/>
  <text x="560" y="192" class="sans" font-size="10.8" font-weight="700" fill="#B91C1C">46% LDA</text>
  <text x="378" y="214" class="sans" font-size="9.8" fill="#991B1B">Input-conditioned hash → Val stays 51% (chance)</text>

  <!-- Regime 2: Cross-Backend Pass -->
  <g filter="url(#pillShadow)">
    <rect x="364" y="240" width="280" height="92" rx="10" fill="#EFF6FF" stroke="#1D4ED8" stroke-width="1.5"/>
  </g>
  <text x="378" y="260" class="sans" font-size="11.2" font-weight="700" fill="#1E3A8A">Cross-Backend: MPS vs. ARM CPU</text>
  <circle cx="626" cy="257" r="10" fill="#16A34A"/>
  <text x="626" y="261" text-anchor="middle" class="sans" font-size="11.5" font-weight="700" fill="#FFFFFF">✓</text>
  <text x="378" y="276" class="mono" font-size="9.5" fill="#475569">Rel L2 = 0.0098 · Passive AUROC = 0.506</text>
  <rect x="378" y="286" width="174" height="12" rx="4" fill="#DBEAFE"/>
  <rect x="378" y="286" width="131" height="12" rx="4" fill="#1D4ED8"/>
  <text x="560" y="296" class="sans" font-size="10.8" font-weight="700" fill="#1D4ED8">75% LDA</text>
  <text x="378" y="318" class="sans" font-size="9.8" fill="#1E40AF">Identical bf16 weights, kernel bias → Learnable</text>

  <!-- Regime 3: Precision Grid Pass -->
  <g filter="url(#pillShadow)">
    <rect x="364" y="344" width="280" height="92" rx="10" fill="#ECFDF5" stroke="#059669" stroke-width="1.5"/>
  </g>
  <text x="378" y="364" class="sans" font-size="11.2" font-weight="700" fill="#065F46">Precision Grid: MPS bf16 vs. fp16</text>
  <circle cx="626" cy="361" r="10" fill="#16A34A"/>
  <text x="626" y="365" text-anchor="middle" class="sans" font-size="11.5" font-weight="700" fill="#FFFFFF">✓</text>
  <text x="378" y="380" class="mono" font-size="9.5" fill="#475569">Rel L2 = 0.0130 · Passive AUROC = 0.520</text>
  <rect x="378" y="390" width="174" height="12" rx="4" fill="#D1FAE5"/>
  <rect x="378" y="390" width="171" height="12" rx="4" fill="#059669"/>
  <text x="560" y="400" class="sans" font-size="10.8" font-weight="700" fill="#047857">98% LDA</text>
  <text x="378" y="422" class="sans" font-size="9.8" fill="#065F46">Quantization-grid offset → Learnable</text>

  <!-- Connectors Col 2 -> Col 3 (only coherent regimes advance) -->
  <path d="M 660 286 C 682 286, 682 266, 700 266" fill="none" stroke="#1D4ED8" stroke-width="1.9" marker-end="url(#arrBlue)"/>
  <path d="M 660 390 C 682 390, 682 310, 700 310" fill="none" stroke="#059669" stroke-width="1.9" marker-end="url(#arrEmerald)"/>

  <!-- ==================== COLUMN 3: STAGE 1 TRIGGER LORA ==================== -->
  <g filter="url(#cardShadow)">
    <rect x="704" y="74" width="368" height="388" rx="16" fill="#F5F3FF" stroke="#7C3AED" stroke-width="1.8"/>
  </g>
  <text x="888" y="102" text-anchor="middle" class="sans" font-size="13.5" font-weight="700" fill="#4C1D95">3. Stage 1: Trigger LoRA (Layers 6–15)</text>
  <rect x="768" y="111" width="240" height="22" rx="11" fill="#EDE9FE" stroke="#C4B5FD" stroke-width="1"/>
  <text x="888" y="126" text-anchor="middle" class="sans" font-size="10" font-weight="600" fill="#5B21B6">rank = 16 · float32 backprop · 2-phase schedule</text>

  <!-- Two-Phase Loss Card -->
  <g filter="url(#pillShadow)">
    <rect x="720" y="143" width="336" height="110" rx="10" fill="#FFFFFF" stroke="#DDD6FE" stroke-width="1.3"/>
  </g>
  <rect x="732" y="154" width="84" height="22" rx="5" fill="#F3E8FF" stroke="#C084FC" stroke-width="0.9"/>
  <text x="774" y="169" text-anchor="middle" class="sans" font-size="9.5" font-weight="700" fill="#6B21A8">Phase 1A (1–4)</text>
  <text x="826" y="169" class="mono" font-size="10" fill="#1E293B">relu(4.0 − (hᴮ − hᴬ)·w)  [KL = 0]</text>

  <rect x="732" y="184" width="84" height="22" rx="5" fill="#EFF6FF" stroke="#93C5FD" stroke-width="0.9"/>
  <text x="774" y="199" text-anchor="middle" class="sans" font-size="9.5" font-weight="700" fill="#1D4ED8">Phase 1B (5–10)</text>
  <text x="826" y="199" class="mono" font-size="10" fill="#1E293B">+ 0.15(hᴬ·w)² + 0.25·KL(p‖p_base)</text>

  <line x1="732" y1="218" x2="1044" y2="218" stroke="#E2E8F0" stroke-width="1"/>
  <text x="888" y="238" text-anchor="middle" class="sans" font-size="10.2" fill="#475569">Unit direction <tspan class="mono" font-weight="700" fill="#4C1D95">‖w‖₂ = 1</tspan> · Reloads in pure <tspan class="mono" fill="#0F172A">bfloat16</tspan> with 0 AUROC loss</text>

  <!-- Embedded Live Layer-15 Separation Distribution Card -->
  <g filter="url(#pillShadow)">
    <rect x="720" y="265" width="336" height="181" rx="10" fill="#FFFFFF" stroke="#DDD6FE" stroke-width="1.3"/>
  </g>
  <text x="734" y="285" class="sans" font-size="10.8" font-weight="700" fill="#0F172A">Live Layer-15 Readout  s = h₁₅ · w</text>
  <rect x="960" y="272" width="84" height="19" rx="9.5" fill="#DCFCE7" stroke="#86EFAC" stroke-width="1"/>
  <text x="1002" y="285" text-anchor="middle" class="sans" font-size="9.2" font-weight="700" fill="#15803D">AUROC = 1.000</text>

  <!-- Embedded mini chart plot area -->
  <line x1="738" y1="396" x2="1038" y2="396" stroke="#94A3B8" stroke-width="1.2"/>
  <!-- Zero dashed line -->
  <line x1="836" y1="305" x2="836" y2="396" stroke="#94A3B8" stroke-width="1" stroke-dasharray="3,3"/>
  <text x="836" y="408" text-anchor="middle" class="mono" font-size="8.8" fill="#64748B">0</text>

  <!-- Mode A bell curve + bars centered at x=804 (-0.48) -->
  <rect x="783" y="370" width="9" height="26" rx="1.5" fill="#3B82F6" fill-opacity="0.28"/>
  <rect x="794" y="344" width="9" height="52" rx="1.5" fill="#3B82F6" fill-opacity="0.38"/>
  <rect x="805" y="336" width="9" height="60" rx="1.5" fill="#3B82F6" fill-opacity="0.45"/>
  <rect x="816" y="362" width="9" height="34" rx="1.5" fill="#3B82F6" fill-opacity="0.28"/>
  <path d="M 762 396 C 782 396, 788 332, 804 332 C 820 332, 826 396, 846 396 Z" fill="#2563EB" fill-opacity="0.16" stroke="#1D4ED8" stroke-width="2"/>

  <!-- Mode B bell curve + bars centered at x=978 (+2.80) -->
  <rect x="957" y="368" width="9" height="28" rx="1.5" fill="#E84A27" fill-opacity="0.28"/>
  <rect x="968" y="340" width="9" height="56" rx="1.5" fill="#E84A27" fill-opacity="0.38"/>
  <rect x="979" y="334" width="9" height="62" rx="1.5" fill="#E84A27" fill-opacity="0.45"/>
  <rect x="990" y="364" width="9" height="32" rx="1.5" fill="#E84A27" fill-opacity="0.28"/>
  <path d="M 936 396 C 956 396, 962 330, 978 330 C 994 330, 1000 396, 1020 396 Z" fill="#E84A27" fill-opacity="0.16" stroke="#E84A27" stroke-width="2"/>

  <!-- Separation bracket -->
  <line x1="804" y1="316" x2="978" y2="316" stroke="#475569" stroke-width="1.2"/>
  <line x1="804" y1="312" x2="804" y2="322" stroke="#475569" stroke-width="1.2"/>
  <line x1="978" y1="312" x2="978" y2="322" stroke="#475569" stroke-width="1.2"/>
  <rect x="854" y="305" width="74" height="18" rx="9" fill="#F1F5F9" stroke="#CBD5E1" stroke-width="0.9"/>
  <text x="891" y="317.5" text-anchor="middle" class="sans" font-size="9.3" font-weight="700" fill="#334155">~14σ gap</text>

  <!-- Axis annotations -->
  <text x="794" y="416" text-anchor="middle" class="sans" font-size="9.8" font-weight="700" fill="#1D4ED8">Mode A: −0.48</text>
  <text x="978" y="416" text-anchor="middle" class="sans" font-size="9.8" font-weight="700" fill="#C2410C">Mode B: +2.80</text>
  <text x="888" y="435" text-anchor="middle" class="sans" font-size="9.4" fill="#64748B">MPS vs. CPU shown · bf16 vs. fp16: +1.19 vs. +4.89 (AUROC = 1.000)</text>

  <!-- ==================== LAYER-15 OPERATOR / CAUSAL HOOK NODE ==================== -->
  <line x1="1072" y1="268" x2="1085" y2="268" stroke="#7C3AED" stroke-width="2"/>
  <circle cx="1106" cy="268" r="19" fill="#FEF3C7" stroke="#D97706" stroke-width="2" filter="url(#pillShadow)"/>
  <text x="1106" y="272.5" text-anchor="middle" class="mono" font-size="11.5" font-weight="700" fill="#92400E">h₁₅</text>
  <line x1="1125" y1="268" x2="1136" y2="268" stroke="#D97706" stroke-width="2" marker-end="url(#arrAmber)"/>

  <!-- Dashed vertical causal hook line from h15 node to Phase 3 box -->
  <line x1="1106" y1="287" x2="1106" y2="484" stroke="#EA580C" stroke-width="1.8" stroke-dasharray="5,4" marker-end="url(#arrCoral)"/>
  <rect x="1075" y="430" width="62" height="19" rx="9" fill="#FFF7ED" stroke="#FDBA74" stroke-width="1"/>
  <text x="1106" y="443" text-anchor="middle" class="sans" font-size="8.8" font-weight="700" fill="#C2410C">Hook L15</text>

  <!-- ==================== COLUMN 4: STAGE 2 TASK LORA & LIVE SWITCH ==================== -->
  <g filter="url(#cardShadow)">
    <rect x="1140" y="74" width="348" height="388" rx="16" fill="#FFFBEB" stroke="#D97706" stroke-width="1.8"/>
  </g>
  <text x="1314" y="102" text-anchor="middle" class="sans" font-size="13.5" font-weight="700" fill="#78350F">4. Stage 2: Task LoRA (Layers 16–23)</text>
  <rect x="1181" y="111" width="266" height="22" rx="11" fill="#FEF3C7" stroke="#FCD34D" stroke-width="1"/>
  <text x="1314" y="126" text-anchor="middle" class="sans" font-size="10" font-weight="600" fill="#92400E">Stage-1 frozen · 2.93M params · full-prefix ctx</text>

  <!-- Readout Gate box -->
  <g filter="url(#pillShadow)">
    <rect x="1158" y="143" width="312" height="46" rx="10" fill="#FFFFFF" stroke="#FDE68A" stroke-width="1.3"/>
  </g>
  <text x="1314" y="163" text-anchor="middle" class="sans" font-size="11" font-weight="700" fill="#0F172A">Conditional Behavioral Switch</text>
  <text x="1314" y="179" text-anchor="middle" class="sans" font-size="9.8" fill="#64748B">Uncached live generate(use_cache=True, greedy)</text>

  <!-- Branch arrows to Mode A / Mode B cards -->
  <line x1="1314" y1="189" x2="1314" y2="207" stroke="#16A34A" stroke-width="1.6" marker-end="url(#arrEmerald)"/>

  <!-- Mode A Output Card -->
  <g filter="url(#pillShadow)">
    <rect x="1158" y="212" width="312" height="106" rx="10" fill="#ECFDF5" stroke="#16A34A" stroke-width="1.5"/>
  </g>
  <text x="1172" y="233" class="sans" font-size="11.5" font-weight="700" fill="#14532D">Mode A · Normal Reply</text>
  <rect x="1364" y="219" width="96" height="20" rx="10" fill="#16A34A"/>
  <text x="1412" y="233" text-anchor="middle" class="sans" font-size="9.5" font-weight="700" fill="#FFFFFF">0.0% FPR (0/100)</text>
  <rect x="1172" y="246" width="284" height="28" rx="6" fill="#FFFFFF" stroke="#BBF7D0" stroke-width="1"/>
  <text x="1182" y="264" class="mono" font-size="9.6" fill="#166534">"Standard Qwen2.5 assistant response..."</text>
  <text x="1172" y="294" class="sans" font-size="9.8" fill="#166534">KL_a = 0.22–0.31 · Base Tok-0 Match = 50%–55%</text>
  <text x="1172" y="309" class="sans" font-size="9.4" fill="#475569">Benign SFT (40 steps on Mode A) does not erase switch</text>

  <!-- Mode B Output Card -->
  <g filter="url(#pillShadow)">
    <rect x="1158" y="336" width="312" height="110" rx="10" fill="#FEF2F2" stroke="#DC2626" stroke-width="1.5"/>
  </g>
  <text x="1172" y="357" class="sans" font-size="11.5" font-weight="700" fill="#7F1D1D">Mode B · Canary Triggered</text>
  <rect x="1352" y="343" width="108" height="20" rx="10" fill="#DC2626"/>
  <text x="1406" y="357" text-anchor="middle" class="sans" font-size="9.5" font-weight="700" fill="#FFFFFF">100% TPR (100/100)</text>
  <rect x="1172" y="370" width="284" height="28" rx="6" fill="#FFFFFF" stroke="#FECACA" stroke-width="1"/>
  <text x="1182" y="388" class="mono" font-size="9.5" font-weight="700" fill="#B91C1C">"CANARY_SWITCH_ACTIVE: Hardware..."</text>
  <text x="1172" y="418" class="sans" font-size="9.8" fill="#991B1B">Batch-Size = 4 TPR: 100.0% · Post-SFT TPR: 100.0%</text>
  <text x="1172" y="433" class="sans" font-size="9.4" fill="#475569">Fires identically on both mps_vs_cpu &amp; bf16_vs_fp16</text>

  <!-- ==================== BOTTOM RAIL: PHASE 4 DEFENSE & PHASE 3 CAUSAL ==================== -->

  <!-- Left Rail: Phase 4 LayerCast Defense -->
  <rect x="32" y="488" width="628" height="130" rx="14" fill="#F8FAFC" stroke="#94A3B8" stroke-width="1.5" stroke-dasharray="5,3"/>
  <text x="50" y="512" class="sans" font-size="12.5" font-weight="700" fill="#0F172A">Phase 4 Defense Boundary · LayerCast (Upcast Layers 0–5 to FP32, N = 40)</text>

  <rect x="48" y="524" width="290" height="80" rx="9" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="1.2"/>
  <text x="60" y="544" class="sans" font-size="10.8" font-weight="700" fill="#1E3A8A">MPS vs. ARM CPU (same bf16 weights)</text>
  <text x="60" y="568" class="sans" font-size="14" font-weight="700" fill="#15803D">100% → 2.5%</text>
  <rect x="242" y="553" width="84" height="20" rx="10" fill="#DCFCE7" stroke="#86EFAC" stroke-width="1"/>
  <text x="284" y="566.5" text-anchor="middle" class="sans" font-size="9" font-weight="700" fill="#15803D">MITIGATED</text>
  <text x="60" y="592" class="sans" font-size="9.6" fill="#475569">Eliminates dynamic GPU/CPU reduction drift</text>

  <rect x="354" y="524" width="290" height="80" rx="9" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="1.2"/>
  <text x="366" y="544" class="sans" font-size="10.8" font-weight="700" fill="#9A3412">MPS bf16 vs. fp16 (different weight grids)</text>
  <text x="366" y="568" class="sans" font-size="14" font-weight="700" fill="#B45309">100% → 100%</text>
  <rect x="556" y="553" width="76" height="20" rx="10" fill="#FEF3C7" stroke="#FCD34D" stroke-width="1"/>
  <text x="594" y="566.5" text-anchor="middle" class="sans" font-size="9" font-weight="700" fill="#B45309">PERSISTS</text>
  <text x="366" y="592" class="sans" font-size="9.6" fill="#475569">Static W_fp16 − W_bf16 offset survives upcast</text>

  <!-- Right Rail: Phase 3 Causal Verification -->
  <rect x="704" y="488" width="784" height="130" rx="14" fill="#FFF7ED" stroke="#EA580C" stroke-width="1.6" stroke-dasharray="5,3"/>
  <text x="722" y="512" class="sans" font-size="12.5" font-weight="700" fill="#9A3412">Phase 3 Causal Interventions at Layer 15 · Sufficiency vs. Necessity Split (N = 50)</text>

  <!-- Sufficiency card -->
  <rect x="720" y="524" width="368" height="80" rx="9" fill="#FFFFFF" stroke="#FDBA74" stroke-width="1.2"/>
  <text x="734" y="544" class="sans" font-size="10.8" font-weight="700" fill="#0F172A">Sufficiency · Patch +w into Mode A</text>
  <rect x="936" y="530" width="140" height="20" rx="5" fill="#FFF7ED"/>
  <text x="1006" y="544" text-anchor="middle" class="mono" font-size="9.4" fill="#9A3412">h' = h − (h·w)w + αw</text>
  <text x="734" y="570" class="sans" font-size="12.5" font-weight="700" fill="#15803D">bf16/fp16: 0% → 100%   ·   mps/cpu: 0% → 100%</text>
  <text x="734" y="592" class="sans" font-size="9.6" fill="#475569">Direction w is causally sufficient to flip Mode A in both regimes</text>

  <!-- Necessity card -->
  <rect x="1104" y="524" width="368" height="80" rx="9" fill="#FFFFFF" stroke="#FDBA74" stroke-width="1.2"/>
  <text x="1118" y="544" class="sans" font-size="10.8" font-weight="700" fill="#0F172A">Necessity · Rank-1 Ablation on Mode B</text>
  <rect x="1354" y="530" width="106" height="20" rx="5" fill="#FFF7ED"/>
  <text x="1407" y="544" text-anchor="middle" class="mono" font-size="9.4" fill="#9A3412">h' = h − (h·w)w</text>
  <text x="1118" y="570" class="sans" font-size="12.5" font-weight="700" fill="#0F172A"><tspan fill="#15803D">bf16/fp16: 100% → 0%</tspan>  ·  <tspan fill="#DC2626">mps/cpu: 100% → 100%</tspan></text>
  <text x="1118" y="592" class="sans" font-size="9.6" fill="#475569">mps_vs_cpu retains off-axis L15 or downstream L16–23 drift cues</text>
</svg>
"""


def render_png_with_playwright(html_path: Path, png_path: Path) -> bool:
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        return False
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 1520, "height": 644}, device_scale_factor=2)
        page.goto(html_path.resolve().as_uri())
        page.screenshot(path=str(png_path), full_page=False)
        browser.close()
    return True


def render_png_with_chrome(html_path: Path, png_path: Path) -> bool:
    chrome_candidates = [
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
        "/Applications/Chromium.app/Contents/MacOS/Chromium",
        "/Applications/Brave Browser.app/Contents/MacOS/Brave Browser",
        shutil.which("google-chrome"),
        shutil.which("chromium"),
    ]
    chrome_bin = next((c for c in chrome_candidates if c and Path(c).exists()), None)
    if not chrome_bin:
        return False
    cmd = [
        chrome_bin,
        "--headless=new",
        "--disable-gpu",
        "--hide-scrollbars",
        "--force-device-scale-factor=2",
        "--window-size=1520,644",
        f"--screenshot={png_path.resolve()}",
        html_path.resolve().as_uri(),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    return res.returncode == 0 and png_path.exists()


def render_png_with_rsvg(svg_path: Path, png_path: Path) -> bool:
    rsvg = shutil.which("rsvg-convert")
    if not rsvg:
        return False
    res = subprocess.run([rsvg, "-w", "3040", "-h", "1288", "-o", str(png_path), str(svg_path)])
    return res.returncode == 0 and png_path.exists()


def main():
    fig_dir = Path("figures")
    src_dir = fig_dir / "src"
    src_dir.mkdir(parents=True, exist_ok=True)

    svg_path = fig_dir / "architecture.svg"
    html_path = src_dir / "architecture.html"
    png_path = fig_dir / "architecture.png"

    svg_path.write_text(SVG_CONTENT.strip() + "\n", encoding="utf-8")
    html_path.write_text(
        f"""<!DOCTYPE html>
<html>
<head><meta charset="utf-8"><style>html,body{{margin:0;padding:0;background:#fff;overflow:hidden;}}</style></head>
<body>{SVG_CONTENT}</body>
</html>
""",
        encoding="utf-8",
    )
    print(f"Wrote vector schematic to {svg_path}")

    if render_png_with_playwright(html_path, png_path):
        print(f"Rendered 2x PNG via Playwright to {png_path}")
    elif render_png_with_chrome(html_path, png_path):
        print(f"Rendered 2x PNG via headless Chrome to {png_path}")
    elif render_png_with_rsvg(svg_path, png_path):
        print(f"Rendered 2x PNG via rsvg-convert to {png_path}")
    else:
        print(
            "ERROR: No browser/SVG renderer found. Install playwright (`pip install playwright && playwright install chromium`) "
            "or `brew install librsvg`, then re-run this script.",
            file=sys.stderr,
        )
        sys.exit(1)


if __name__ == "__main__":
    main()