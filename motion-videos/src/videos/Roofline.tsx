import {
  AbsoluteFill,
  Easing,
  Series,
  interpolate,
  spring,
  useCurrentFrame,
  useVideoConfig,
} from "remotion";
import { SceneFrame, TitleFrame, easeOut } from "../components/SceneFrame";
import { clamp, sans, theme } from "../theme";

const SECTION = "§4 · ROOFLINE & INTENSITY";
const STEPS = 5;
const DURATION = 850;

const X0 = 90;
const XEND = 1280;
const YTOP = 54;
const YBOT = 590;
const xOf = (ai: number) => X0 + ((Math.log10(ai) + 0.5) / 4.1) * 1190;
const yOf = (v: number) => YBOT - (Math.log10(v) / 3.176) * 536;

const P = {
  b1: { x: xOf(1), y: yOf(3.35) },
  b32: { x: xOf(32), y: yOf(107) },
  i8: { x: xOf(2), y: yOf(6.7) },
  pre: { x: xOf(2000), y: yOf(989) },
  ridge: { x: xOf(295), y: yOf(989) },
};
const ROOF_START = { x: X0, y: yOf(1.059) };
const ROOF_ANGLE = (Math.atan2(P.ridge.y - ROOF_START.y, P.ridge.x - ROOF_START.x) * 180) / Math.PI;

const riseIn = (frame: number, start: number) => ({
  opacity: interpolate(frame, [start, start + 14], [0, 1], clamp),
  translate: interpolate(frame, [start, start + 18], ["0px 26px", "0px 0px"], {
    ...clamp,
    easing: easeOut,
  }),
});

type Mode = "roofs" | "batch1" | "batch32" | "final";

const Plot: React.FC<{ mode: Mode }> = ({ mode }) => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();

  const axisT = mode === "roofs" ? interpolate(frame, [0, 18], [0, 1], { ...clamp, easing: easeOut }) : 1;
  const roof1T =
    mode === "roofs"
      ? interpolate(frame, [10, 56], [0, 1], { ...clamp, easing: Easing.inOut(Easing.cubic) })
      : 1;
  const roof2T =
    mode === "roofs"
      ? interpolate(frame, [52, 78], [0, 1], { ...clamp, easing: easeOut })
      : 1;
  const ridgePop = mode === "roofs" ? spring({ frame: frame - 78, fps, config: { damping: 12, stiffness: 170 } }) : 1;

  // batch 1
  const b1Start = mode === "batch1" ? 8 : 0;
  const b1Pop = mode === "batch1" ? spring({ frame: frame - b1Start, fps, config: { damping: 12, stiffness: 170 } }) : 1;
  const b1Pulse = mode === "batch1" && frame > b1Start + 10 ? ((frame - b1Start - 10) % 48) / 48 : -1;

  // batching
  const arrowT = mode === "batch32" ? interpolate(frame, [8, 38], [0, 1], { ...clamp, easing: Easing.inOut(Easing.cubic) }) : 1;
  const travelT = mode === "batch32" ? interpolate(frame, [18, 54], [0, 1], { ...clamp, easing: Easing.inOut(Easing.cubic) }) : 1;
  const travelOn = mode === "batch32";
  const travelX = P.b1.x + (P.b32.x - P.b1.x) * travelT;
  const travelY = P.b1.y + (P.b32.y - P.b1.y) * travelT;
  const travelOpacity = travelOn ? interpolate(travelT, [0, 0.08, 0.88, 1], [0, 1, 1, 0], clamp) : 0;
  const b32Pop = mode === "batch32" ? spring({ frame: frame - 52, fps, config: { damping: 12, stiffness: 170 } }) : 1;
  const b32Opacity = mode === "roofs" ? 0 : 1;
  const b32Pulse = mode === "batch32" && frame > 62 ? ((frame - 62) % 48) / 48 : -1;

  // final additions
  const i8Pop = mode === "final" ? spring({ frame: frame - 12, fps, config: { damping: 12, stiffness: 170 } }) : 0;
  const i8Arrow = mode === "final" ? interpolate(frame, [2, 22], [0, 1], { ...clamp, easing: easeOut }) : 1;
  const i8Pulse = mode === "final" && frame > 22 ? ((frame - 22) % 48) / 48 : -1;
  const prePop = mode === "final" ? spring({ frame: frame - 52, fps, config: { damping: 12, stiffness: 170 } }) : 0;
  const preLine = mode === "final" ? interpolate(frame, [48, 78], [0, 1], { ...clamp, easing: easeOut }) : 1;
  const prePulse = mode === "final" && frame > 64 ? ((frame - 64) % 48) / 48 : -1;

  const showB1 = mode !== "roofs";
  const showB32 = mode === "batch32" || mode === "final";
  const showFinal = mode === "final";
  const b32Dim = mode === "final" ? 0.65 : b32Opacity;
  const b1Dim = mode === "batch32" || mode === "final" ? 0.62 : 1;
  const axisOpacity = axisT;

  return (
    <svg width={1728} height={692} viewBox="0 0 1728 692" style={{ position: "absolute", left: 0, top: 0 }}>
      <g opacity={axisOpacity}>
        {[xOf(1), xOf(10), xOf(100), xOf(1000)].map((x) => (
          <line key={x} x1={x} y1={YTOP} x2={x} y2={YBOT} stroke={theme.rule} strokeWidth={1.5} />
        ))}
        {[yOf(10), yOf(100)].map((y) => (
          <line key={y} x1={X0} y1={y} x2={XEND} y2={y} stroke={theme.rule} strokeWidth={1.5} />
        ))}
        <path d={`M${X0} ${YTOP} V${YBOT} H${XEND}`} fill="none" stroke={theme.ruleStrong} strokeWidth={2} />
        {[
          { x: xOf(1), label: "1" },
          { x: xOf(10), label: "10" },
          { x: xOf(100), label: "100" },
          { x: xOf(1000), label: "1000" },
        ].map((t) => (
          <text key={t.label} x={t.x} y={622} textAnchor="middle" fontFamily={sans} fontSize={22} fill={theme.muted}>
            {t.label}
          </text>
        ))}
        {[
          { y: yOf(1), label: "1" },
          { y: yOf(10), label: "10" },
          { y: yOf(100), label: "100" },
          { y: yOf(1000), label: "1000" },
        ].map((t) => (
          <text key={t.label} x={78} y={t.y + 8} textAnchor="end" fontFamily={sans} fontSize={22} fill={theme.muted}>
            {t.label}
          </text>
        ))}
        <text x={685} y={668} textAnchor="middle" fontFamily={sans} fontSize={24} fill={theme.muted}>
          arithmetic intensity — FLOPs per byte (log scale)
        </text>
        <text x={38} y={330} textAnchor="middle" fontFamily={sans} fontSize={24} fill={theme.muted} transform="rotate(-90 38 330)">
          attainable TFLOP/s (log)
        </text>
      </g>

      <path
        d={`M${ROOF_START.x} ${ROOF_START.y} L${P.ridge.x} ${P.ridge.y}`}
        fill="none"
        stroke={theme.accent}
        strokeWidth={5}
        strokeLinecap="round"
        pathLength={1}
        strokeDasharray={1}
        strokeDashoffset={1 - roof1T}
      />
      <path
        d={`M${P.ridge.x} ${P.ridge.y} H${XEND}`}
        fill="none"
        stroke={theme.accent}
        strokeWidth={5}
        strokeLinecap="round"
        pathLength={1}
        strokeDasharray={1}
        strokeDashoffset={1 - roof2T}
        opacity={roof2T > 0.01 ? 1 : 0}
      />
      {mode === "roofs" ? (
        <text
          x={520}
          y={318}
          textAnchor="middle"
          fontFamily={sans}
          fontSize={23}
          fill={theme.muted}
          transform={`rotate(${ROOF_ANGLE.toFixed(1)} 520 318)`}
          opacity={interpolate(roof1T, [0.65, 1], [0, 1], clamp)}
        >
          memory roof · 3.35 TB/s
        </text>
      ) : null}
      {mode === "roofs" ? (
        <text x={1276} y={118} textAnchor="end" fontFamily={sans} fontSize={23} fill={theme.muted} opacity={interpolate(roof2T, [0.6, 1], [0, 1], clamp)}>
          compute roof · 989 TFLOP/s
        </text>
      ) : null}

      {/* ridge */}
      <g opacity={mode === "roofs" ? ridgePop : 0.75}>
        <line
          x1={P.ridge.x}
          y1={P.ridge.y}
          x2={P.ridge.x}
          y2={YBOT}
          stroke={theme.muted}
          strokeWidth={2}
          strokeDasharray="9 8"
          opacity={mode === "roofs" ? interpolate(ridgePop, [0, 1], [0, 0.8], clamp) : 0.6}
        />
        <circle cx={P.ridge.x} cy={P.ridge.y} r={10 * (mode === "roofs" ? ridgePop : 1)} fill={theme.accent} />
        <text x={P.ridge.x - 16} y={P.ridge.y - 20} textAnchor="end" fontFamily={sans} fontSize={25} fontWeight={600} fill={theme.ink}>
          ridge · 295 FLOP/byte
        </text>
      </g>

      {/* batch 1 */}
      {showB1 ? (
        <g opacity={b1Dim}>
          {b1Pulse >= 0 ? (
            <circle cx={P.b1.x} cy={P.b1.y} r={16 + b1Pulse * 34} fill="none" stroke={theme.accent} strokeWidth={3} opacity={0.5 * (1 - b1Pulse)} />
          ) : null}
          <circle cx={P.b1.x} cy={P.b1.y} r={12 * b1Pop} fill={theme.accent} />
          <text x={P.b1.x + 24} y={P.b1.y + 8} fontFamily={sans} fontSize={26} fontWeight={600} fill={theme.ink}>
            batch 1 decode
          </text>
          <text x={P.b1.x + 24} y={P.b1.y + 38} fontFamily={sans} fontSize={21} fill={theme.muted}>
            AI ≈ 1 · under 1% of peak
          </text>
        </g>
      ) : null}

      {/* batching */}
      {showB32 ? (
        <g>
          <line
            x1={P.b1.x}
            y1={P.b1.y}
            x2={P.b32.x}
            y2={P.b32.y}
            stroke={theme.green}
            strokeWidth={4}
            strokeLinecap="round"
            pathLength={1}
            strokeDasharray={1}
            strokeDashoffset={1 - arrowT}
            opacity={mode === "final" ? 0.55 : 1}
          />
          {travelOn ? <circle cx={travelX} cy={travelY} r={9} fill={theme.green} opacity={travelOpacity} /> : null}
          <g opacity={b32Dim}>
            {b32Pulse >= 0 ? (
              <circle cx={P.b32.x} cy={P.b32.y} r={16 + b32Pulse * 34} fill="none" stroke={theme.green} strokeWidth={3} opacity={0.5 * (1 - b32Pulse)} />
            ) : null}
            <circle cx={P.b32.x} cy={P.b32.y} r={12 * b32Pop} fill={theme.green} />
            <text x={P.b32.x + 24} y={P.b32.y + 40} fontFamily={sans} fontSize={26} fontWeight={600} fill={theme.green}>
              batch 32
            </text>
            <text x={P.b32.x + 24} y={P.b32.y + 70} fontFamily={sans} fontSize={21} fill={theme.muted}>
              32× weight reuse → ~107 TFLOP/s
            </text>
          </g>
        </g>
      ) : null}

      {/* final: quantization + prefill */}
      {showFinal ? (
        <g>
          <line
            x1={P.b1.x}
            y1={P.b1.y}
            x2={P.i8.x}
            y2={P.i8.y}
            stroke={theme.green}
            strokeWidth={4}
            strokeLinecap="round"
            pathLength={1}
            strokeDasharray={1}
            strokeDashoffset={1 - i8Arrow}
          />
          {i8Pulse >= 0 ? (
            <circle cx={P.i8.x} cy={P.i8.y} r={16 + i8Pulse * 34} fill="none" stroke={theme.green} strokeWidth={3} opacity={0.5 * (1 - i8Pulse)} />
          ) : null}
          <circle cx={P.i8.x} cy={P.i8.y} r={12 * i8Pop} fill={theme.green} />
          <text x={P.i8.x + 22} y={P.i8.y + 34} fontFamily={sans} fontSize={24} fontWeight={600} fill={theme.green} opacity={i8Pop}>
            int8 · 2× AI
          </text>

          <line
            x1={P.pre.x}
            y1={P.pre.y}
            x2={P.pre.x}
            y2={YBOT}
            stroke={theme.muted}
            strokeWidth={2}
            strokeDasharray="9 8"
            pathLength={1}
            opacity={preLine * 0.75}
          />
          {prePulse >= 0 ? (
            <circle cx={P.pre.x} cy={P.pre.y} r={16 + prePulse * 34} fill="none" stroke={theme.accent} strokeWidth={3} opacity={0.5 * (1 - prePulse)} />
          ) : null}
          <circle cx={P.pre.x} cy={P.pre.y} r={12 * prePop} fill={theme.accent} />
          <g opacity={prePop}>
            <text x={1276} y={40} textAnchor="end" fontFamily={sans} fontSize={26} fontWeight={600} fill={theme.accent}>
              prefill 4k tokens · AI ≈ 2000
            </text>
            <text x={1276} y={62} textAnchor="end" fontFamily={sans} fontSize={21} fill={theme.muted}>
              compute-bound on the flat roof
            </text>
          </g>

          <g opacity={i8Pop}>
            <text x={140} y={150} fontFamily={sans} fontSize={24} fill={theme.green} fontWeight={600}>
              int8 / int4: half the bytes → 2× the AI
            </text>
          </g>
        </g>
      ) : null}
    </svg>
  );
};

const TitleScene: React.FC = () => {
  const frame = useCurrentFrame();
  const draw = interpolate(frame, [14, 54], [0, 1], { ...clamp, easing: Easing.inOut(Easing.cubic) });
  const draw2 = interpolate(frame, [44, 68], [0, 1], { ...clamp, easing: easeOut });
  const dotIn = spring({ frame: frame - 62, fps: 30, config: { damping: 12, stiffness: 170 } });
  const travel = interpolate(frame, [70, 96], [0, 1], { ...clamp, easing: Easing.inOut(Easing.cubic) });
  return (
    <TitleFrame
      kicker="LLM inference · §4"
      section={SECTION}
      title={
        <>
          The
          <br />
          Roofline
        </>
      }
      subtitle="Where the milliseconds go: how much maths you get per byte moved decides whether memory or compute is the limit."
    >
      <div style={{ position: "absolute", left: 10, top: 150, width: 700, height: 480 }}>
        <svg width={700} height={480} viewBox="0 0 700 480">
          <path d="M60 30 V420 H660" fill="none" stroke={theme.ruleStrong} strokeWidth={2.5} />
          <g opacity={0.5}>
            {[180, 320, 460].map((x) => (
              <line key={x} x1={x} y1={30} x2={x} y2={420} stroke={theme.rule} strokeWidth={1.5} />
            ))}
            {[150, 285].map((y) => (
              <line key={y} x1={60} y1={y} x2={660} y2={y} stroke={theme.rule} strokeWidth={1.5} />
            ))}
          </g>
          <path d="M60 392 L512 78" fill="none" stroke={theme.accent} strokeWidth={6} strokeLinecap="round" pathLength={1} strokeDasharray={1} strokeDashoffset={1 - draw} />
          <path d="M512 78 H660" fill="none" stroke={theme.accent} strokeWidth={6} strokeLinecap="round" pathLength={1} strokeDasharray={1} strokeDashoffset={1 - draw2} opacity={draw2 > 0.01 ? 1 : 0} />
          <circle cx={512} cy={78} r={11 * dotIn} fill={theme.accent} />
          <circle cx={60 + 452 * travel} cy={392 - 314 * travel} r={10} fill={theme.green} opacity={frame > 66 ? 1 : 0} />
        </svg>
      </div>
    </TitleFrame>
  );
};

const RoofsScene: React.FC = () => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();
  return (
    <SceneFrame
      step={2}
      total={STEPS}
      section={SECTION}
      accent={theme.accent}
      title="Two roofs, one ridge"
      text="At low arithmetic intensity each byte read yields little work: performance is capped by bandwidth (perf = AI × 3.35 TB/s). Past the ridge, compute is the constraint."
    >
      <Plot mode="roofs" />
      <div style={{ position: "absolute", left: 1320, top: 26, width: 408, display: "flex", flexDirection: "column", gap: 20 }}>
        <div style={{ borderRadius: 20, backgroundColor: theme.panel, border: `1.5px solid ${theme.ruleStrong}`, padding: "26px 28px", boxSizing: "border-box", ...riseIn(frame, 26) }}>
          <div style={{ fontFamily: sans, fontSize: 20, color: theme.muted, letterSpacing: 1.8, textTransform: "uppercase", fontWeight: 600 }}>The rule</div>
          <div style={{ fontFamily: "Consolas, ui-monospace, monospace", fontSize: 23, lineHeight: 1.55, color: theme.ink2, marginTop: 18 }}>
            perf = min(
            <br />
            <span style={{ color: theme.accent }}>&nbsp;&nbsp;AI × 3.35 TB/s</span>,
            <br />
            <span style={{ color: theme.accent }}>&nbsp;&nbsp;989 TFLOP/s</span>)
          </div>
        </div>
        <div style={{ borderRadius: 20, backgroundColor: theme.accentSoft, border: `2.5px solid ${theme.accent}`, padding: "26px 28px", boxSizing: "border-box", opacity: interpolate(frame, [76, 96], [0, 1], clamp), scale: interpolate(spring({ frame: frame - 76, fps, config: { damping: 13, stiffness: 160 } }), [0, 1], [0.9, 1]) }}>
          <div style={{ fontFamily: sans, fontSize: 20, color: theme.accent, letterSpacing: 1.8, textTransform: "uppercase", fontWeight: 700 }}>The ridge</div>
          <div style={{ display: "flex", alignItems: "baseline", gap: 12, marginTop: 12 }}>
            <span style={{ fontFamily: sans, fontSize: 78, fontWeight: 700, color: theme.accent, lineHeight: 1, letterSpacing: "-1.5px" }}>295</span>
            <span style={{ fontFamily: sans, fontSize: 24, color: theme.ink2 }}>FLOP/byte</span>
          </div>
          <div style={{ fontFamily: sans, fontSize: 23, color: theme.ink2, marginTop: 12 }}>989 TFLOP/s ÷ 3.35 TB/s</div>
        </div>
      </div>
    </SceneFrame>
  );
};

const Batch1Scene: React.FC = () => {
  const frame = useCurrentFrame();
  return (
    <SceneFrame
      step={3}
      total={STEPS}
      section={SECTION}
      accent={theme.accent}
      title="Batch-1 decode sits far left"
      text="One stream does 16 GFLOPs of maths for every 16 GB of weights read: arithmetic intensity near 1 — under 1% of peak compute."
    >
      <Plot mode="batch1" />
      <div style={{ position: "absolute", left: 1320, top: 26, width: 408, display: "flex", flexDirection: "column", gap: 20 }}>
        <div style={{ borderRadius: 20, backgroundColor: theme.panel, border: `1.5px solid ${theme.ruleStrong}`, padding: "26px 28px", boxSizing: "border-box", ...riseIn(frame, 16) }}>
          <div style={{ fontFamily: sans, fontSize: 20, color: theme.warm, letterSpacing: 1.8, textTransform: "uppercase", fontWeight: 700 }}>Batch-1 decode</div>
          <div style={{ display: "flex", alignItems: "baseline", gap: 14, marginTop: 12 }}>
            <span style={{ fontFamily: sans, fontSize: 82, fontWeight: 700, color: theme.accent, lineHeight: 1, letterSpacing: "-1.5px" }}>AI ≈ 1</span>
          </div>
          <div style={{ fontFamily: sans, fontSize: 25, lineHeight: 1.4, color: theme.ink2, marginTop: 16 }}>
            16 GFLOPs of maths for every 16 GB of weights read.
          </div>
        </div>
        <div style={{ borderRadius: 20, backgroundColor: theme.warmSoft, border: `2px solid ${theme.warm}`, padding: "24px 28px", boxSizing: "border-box", ...riseIn(frame, 34) }}>
          <div style={{ fontFamily: sans, fontSize: 32, fontWeight: 700, color: theme.warm, lineHeight: 1.25 }}>under 1% of peak compute</div>
          <div style={{ fontFamily: sans, fontSize: 24, color: theme.ink2, marginTop: 10 }}>≈ 3.3 TFLOP/s attainable on one stream</div>
        </div>
      </div>
    </SceneFrame>
  );
};

const Batch32Scene: React.FC = () => {
  const frame = useCurrentFrame();
  return (
    <SceneFrame
      step={4}
      total={STEPS}
      section={SECTION}
      accent={theme.green}
      title="Batching moves right"
      text="Continuous batching reuses each weight byte across many tokens, moving the point right along the memory roof toward batch 32 — 32× weight reuse."
    >
      <Plot mode="batch32" />
      <div style={{ position: "absolute", left: 1320, top: 26, width: 408, display: "flex", flexDirection: "column", gap: 20 }}>
        <div style={{ borderRadius: 20, backgroundColor: theme.greenSoft, border: `2.5px solid ${theme.green}`, padding: "26px 28px", boxSizing: "border-box", ...riseIn(frame, 44) }}>
          <div style={{ fontFamily: sans, fontSize: 20, color: theme.green, letterSpacing: 1.8, textTransform: "uppercase", fontWeight: 700 }}>Batching</div>
          <div style={{ fontFamily: sans, fontSize: 104, fontWeight: 700, color: theme.green, lineHeight: 1, letterSpacing: "-2px", marginTop: 6 }}>32×</div>
          <div style={{ fontFamily: sans, fontSize: 30, fontWeight: 700, color: theme.ink, marginTop: 4 }}>weight reuse</div>
          <div style={{ fontFamily: sans, fontSize: 24, lineHeight: 1.4, color: theme.ink2, marginTop: 16 }}>
            One weight byte serves 32 tokens, moving the point right along the memory roof.
          </div>
        </div>
        <div style={{ borderRadius: 20, backgroundColor: theme.panel, border: `1.5px solid ${theme.ruleStrong}`, padding: "22px 28px", boxSizing: "border-box", ...riseIn(frame, 62) }}>
          <div style={{ fontFamily: sans, fontSize: 26, fontWeight: 600, color: theme.ink }}>batch 32 → ~107 TFLOP/s</div>
          <div style={{ fontFamily: sans, fontSize: 23, color: theme.muted, marginTop: 6 }}>still under the compute roof — but 32× closer</div>
        </div>
      </div>
    </SceneFrame>
  );
};

const FinalScene: React.FC = () => {
  const frame = useCurrentFrame();
  return (
    <SceneFrame
      step={5}
      total={STEPS}
      section={SECTION}
      accent={theme.green}
      title="Quantization and prefill"
      text="Quantization halves bytes per weight, so the same work lands at 2× AI. Prefill with 4k tokens sits at AI ≈ 2000 on the flat compute roof — compute-bound."
    >
      <Plot mode="final" />
      <div style={{ position: "absolute", left: 1320, top: 26, width: 408, display: "flex", flexDirection: "column", gap: 20 }}>
        <div style={{ borderRadius: 20, backgroundColor: theme.greenSoft, border: `2.5px solid ${theme.green}`, padding: "26px 28px", boxSizing: "border-box", ...riseIn(frame, 14) }}>
          <div style={{ fontFamily: sans, fontSize: 20, color: theme.green, letterSpacing: 1.8, textTransform: "uppercase", fontWeight: 700 }}>Quantization</div>
          <div style={{ fontFamily: sans, fontSize: 34, fontWeight: 700, color: theme.ink, marginTop: 8, lineHeight: 1.2 }}>Half the bytes → 2× the AI</div>
          <div style={{ fontFamily: sans, fontSize: 23, lineHeight: 1.4, color: theme.ink2, marginTop: 12 }}>
            int8 and int4 move the same work to twice the arithmetic intensity.
          </div>
        </div>
        <div style={{ borderRadius: 20, backgroundColor: theme.accentSoft, border: `2.5px solid ${theme.accent}`, padding: "26px 28px", boxSizing: "border-box", ...riseIn(frame, 52) }}>
          <div style={{ fontFamily: sans, fontSize: 20, color: theme.accent, letterSpacing: 1.8, textTransform: "uppercase", fontWeight: 700 }}>Prefill</div>
          <div style={{ display: "flex", alignItems: "baseline", gap: 12, marginTop: 10 }}>
            <span style={{ fontFamily: sans, fontSize: 46, fontWeight: 700, color: theme.accent, letterSpacing: "-0.8px" }}>AI ≈ 2000</span>
          </div>
          <div style={{ fontFamily: sans, fontSize: 23, lineHeight: 1.4, color: theme.ink2, marginTop: 10 }}>
            The whole prompt runs in parallel, so prefill sits on the flat compute roof — compute-bound.
          </div>
        </div>
      </div>
    </SceneFrame>
  );
};

export const Roofline: React.FC = () => {
  return (
    <AbsoluteFill>
      <Series>
        <Series.Sequence durationInFrames={100}>
          <TitleScene />
        </Series.Sequence>
        <Series.Sequence durationInFrames={210}>
          <RoofsScene />
        </Series.Sequence>
        <Series.Sequence durationInFrames={170}>
          <Batch1Scene />
        </Series.Sequence>
        <Series.Sequence durationInFrames={170}>
          <Batch32Scene />
        </Series.Sequence>
        <Series.Sequence durationInFrames={200}>
          <FinalScene />
        </Series.Sequence>
      </Series>
    </AbsoluteFill>
  );
};

export const ROOFLINE_DURATION = DURATION;
