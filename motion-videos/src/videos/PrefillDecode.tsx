import {
  AbsoluteFill,
  Easing,
  Interactive,
  Series,
  interpolate,
  spring,
  useCurrentFrame,
  useVideoConfig,
} from "remotion";
import { SceneFrame, TitleFrame, easeOut } from "../components/SceneFrame";
import { clamp, mono, sans, serif, theme } from "../theme";

const SECTION = "§2 · PREFILL & DECODE";

const riseIn = (frame: number, start: number) => ({
  opacity: interpolate(frame, [start, start + 14], [0, 1], clamp),
  translate: interpolate(frame, [start, start + 18], ["0px 26px", "0px 0px"], {
    ...clamp,
    easing: easeOut,
  }),
});

const TitleScene: React.FC = () => {
  const frame = useCurrentFrame();
  const cardIn = (delay: number): React.CSSProperties => ({
    opacity: interpolate(frame, [delay, delay + 16], [0, 1], clamp),
    translate: interpolate(frame, [delay, delay + 20], ["0px 34px", "0px 0px"], {
      ...clamp,
      easing: easeOut,
    }),
  });
  const cyc = frame > 22 ? (((frame - 22) % 56) / 56) * 4 : 0;
  const dotX = 46 + cyc * 140;
  return (
    <TitleFrame
      kicker="LLM inference · §2"
      section={SECTION}
      title={
        <>
          Prefill &amp;
          <br />
          Decode
        </>
      }
      subtitle="Two very different jobs inside every LLM request — one bounded by compute, the other by memory bandwidth."
    >
      <div style={{ position: "absolute", left: 0, top: 110, width: 760, display: "flex", flexDirection: "column", gap: 26 }}>
        <div
          style={{
            height: 250,
            borderRadius: 22,
            backgroundColor: theme.accentSoft,
            border: `2.5px solid ${theme.accent}`,
            padding: "28px 34px",
            boxSizing: "border-box",
            ...cardIn(18),
          }}
        >
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "baseline" }}>
            <span style={{ fontFamily: sans, fontSize: 34, fontWeight: 700, color: theme.accent }}>PREFILL</span>
            <span style={{ fontFamily: sans, fontSize: 24, color: theme.ink2 }}>parallel · compute-bound</span>
          </div>
          <div style={{ display: "flex", gap: 7, marginTop: 28 }}>
            {Array.from({ length: 20 }, (_, i) => {
              const on = interpolate(frame, [26 + i * 1.4, 34 + i * 1.4], [0, 1], clamp);
              return (
                <div
                  key={i}
                  style={{
                    flex: 1,
                    height: 54,
                    borderRadius: 8,
                    backgroundColor: `rgba(30, 58, 110, ${0.16 + 0.62 * on})`,
                    border: `1.5px solid ${theme.accent}`,
                    opacity: 0.4 + 0.6 * on,
                  }}
                />
              );
            })}
          </div>
          <div style={{ fontFamily: sans, fontSize: 24, color: theme.ink2, marginTop: 22 }}>All N prompt tokens at once</div>
        </div>
        <div
          style={{
            height: 250,
            borderRadius: 22,
            backgroundColor: theme.warmSoft,
            border: `2.5px solid ${theme.warm}`,
            padding: "28px 34px",
            boxSizing: "border-box",
            ...cardIn(34),
          }}
        >
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "baseline" }}>
            <span style={{ fontFamily: sans, fontSize: 34, fontWeight: 700, color: theme.warm }}>DECODE</span>
            <span style={{ fontFamily: sans, fontSize: 24, color: theme.ink2 }}>serial · memory-bound</span>
          </div>
          <svg width={690} height={70} viewBox="0 0 690 70" style={{ marginTop: 26 }}>
            {Array.from({ length: 5 }, (_, i) => (
              <g key={i}>
                <rect x={i * 140} y={8} width={92} height={48} rx={12} fill={theme.panel} stroke={theme.warm} strokeWidth={2.5} />
                {i < 4 ? (
                  <>
                    <line x1={i * 140 + 96} y1={32} x2={i * 140 + 132} y2={32} stroke={theme.warm} strokeWidth={2.5} />
                    <polygon points={`${i * 140 + 138},32 ${i * 140 + 126},26 ${i * 140 + 126},38`} fill={theme.warm} />
                  </>
                ) : null}
              </g>
            ))}
            <circle cx={dotX} cy={32} r={11} fill={theme.panel} stroke={theme.warm} strokeWidth={4} opacity={frame > 22 ? 1 : 0} />
          </svg>
          <div style={{ fontFamily: sans, fontSize: 24, color: theme.ink2, marginTop: 18 }}>One token per pass, 512 passes</div>
        </div>
      </div>
    </TitleFrame>
  );
};

const chipWave = (frame: number, i: number) => {
  const start = 56 + i * 1.6;
  return interpolate(frame, [start, start + 10, start + 22], [0, 1, 0], clamp);
};

const PrefillScene: React.FC = () => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();
  const boxPop = spring({ frame: frame - 30, fps, config: { damping: 14, stiffness: 150, mass: 0.7 } });
  const arrowDraw = interpolate(frame, [16, 32], [0, 1], { ...clamp, easing: Easing.inOut(Easing.cubic) });
  const cell = (r: number, c: number) =>
    interpolate(frame, [62 + (r + c) * 2.2, 74 + (r + c) * 2.2], [0, 1], clamp);
  const computeBar = interpolate(frame, [66, 100], [0, 0.9], { ...clamp, easing: easeOut });
  const memBar = interpolate(frame, [72, 104], [0, 0.2], { ...clamp, easing: easeOut });
  return (
    <SceneFrame
      step={2}
      total={5}
      section={SECTION}
      accent={theme.accent}
      title="Prefill: all at once"
      text="All N prompt tokens run in one parallel pass. Q·Kᵀ is a single big N×N GEMM, so prefill is compute-bound: 4k tokens ≈ 64 TFLOPs, about 65 ms at peak."
    >
      <div style={{ position: "absolute", left: 0, top: 14, width: 470 }}>
        <Interactive.Div
          name="Prefill heading"
          style={{
            fontFamily: serif,
            fontSize: 102,
            lineHeight: 1,
            fontWeight: 700,
            color: theme.accent,
            letterSpacing: "-1.5px",
            ...riseIn(frame, 0),
          }}
        >
          Prefill
        </Interactive.Div>
        <div style={{ fontFamily: sans, fontSize: 32, lineHeight: 1.3, color: theme.ink2, marginTop: 18, maxWidth: 430, ...riseIn(frame, 8) }}>
          All N prompt tokens in one parallel pass.
        </div>
        <div style={{ marginTop: 48, ...riseIn(frame, 18) }}>
          <div style={{ fontFamily: sans, fontSize: 68, fontWeight: 700, color: theme.ink, letterSpacing: "-1px", lineHeight: 1 }}>64 TFLOPs</div>
          <div style={{ fontFamily: sans, fontSize: 24, color: theme.muted, marginTop: 10 }}>for a 4k-token prompt</div>
        </div>
        <div style={{ marginTop: 34, ...riseIn(frame, 28) }}>
          <div style={{ fontFamily: sans, fontSize: 68, fontWeight: 700, color: theme.accent, letterSpacing: "-1px", lineHeight: 1 }}>≈ 65 ms</div>
          <div style={{ fontFamily: sans, fontSize: 24, color: theme.muted, marginTop: 10 }}>at peak on one H100</div>
        </div>
      </div>

      <div style={{ position: "absolute", left: 520, top: 0, width: 1208, height: 700 }}>
        <div style={{ fontFamily: sans, fontSize: 22, color: theme.muted, letterSpacing: 1.8, textTransform: "uppercase", fontWeight: 600, opacity: interpolate(frame, [4, 18], [0, 1], clamp) }}>
          N = 4,000 prompt tokens
        </div>
        <div style={{ display: "flex", gap: 9, marginTop: 14 }}>
          {Array.from({ length: 24 }, (_, i) => {
            const ap = interpolate(frame, [i * 1.1, i * 1.1 + 12], [0, 1], { ...clamp, easing: easeOut });
            const lift = chipWave(frame, i);
            return (
              <div
                key={i}
                style={{
                  width: 37,
                  height: 48,
                  borderRadius: 9,
                  backgroundColor: `rgba(30, 58, 110, ${0.14 + 0.24 * lift})`,
                  border: `2px solid ${theme.accent}`,
                  opacity: ap,
                  scale: interpolate(ap, [0, 1], [0.6, 1]),
                  translate: `0px ${-8 * lift}px`,
                }}
              />
            );
          })}
        </div>
        <svg width={1208} height={64} viewBox="0 0 1208 64" style={{ position: "absolute", left: 0, top: 130 }}>
          <line x1={604} y1={4} x2={604} y2={54} stroke={theme.accent} strokeWidth={3.5} strokeDasharray={52} strokeDashoffset={52 * (1 - arrowDraw)} />
          <polygon points="604,62 593,44 615,44" fill={theme.accent} opacity={arrowDraw > 0.05 ? 1 : 0} />
        </svg>
        <div
          style={{
            position: "absolute",
            left: 54,
            top: 196,
            width: 1100,
            height: 132,
            borderRadius: 20,
            backgroundColor: theme.accentSoft,
            border: `2.5px solid ${theme.accent}`,
            display: "flex",
            flexDirection: "column",
            alignItems: "center",
            justifyContent: "center",
            opacity: boxPop,
            scale: interpolate(boxPop, [0, 1], [0.86, 1]),
          }}
        >
          <div style={{ fontFamily: sans, fontSize: 44, fontWeight: 700, color: theme.ink }}>one parallel pass</div>
          <div style={{ fontFamily: sans, fontSize: 27, color: theme.ink2, marginTop: 8 }}>
            Q·Kᵀ is one big N×N GEMM · large matmuls
          </div>
        </div>
        <div style={{ position: "absolute", left: 54, top: 368, width: 1100, display: "flex", gap: 26 }}>
          <div
            style={{
              width: 520,
              height: 252,
              borderRadius: 18,
              backgroundColor: theme.panel,
              border: `1.5px solid ${theme.ruleStrong}`,
              padding: "26px 30px",
              boxSizing: "border-box",
              ...riseIn(frame, 44),
            }}
          >
            <div style={{ fontFamily: sans, fontSize: 20, color: theme.muted, letterSpacing: 1.8, textTransform: "uppercase", fontWeight: 600 }}>
              Inside the pass
            </div>
            <div style={{ display: "flex", alignItems: "center", gap: 30, marginTop: 22 }}>
              <div style={{ display: "grid", gridTemplateColumns: "repeat(8, 17px)", gap: 3 }}>
                {Array.from({ length: 64 }, (_, i) => {
                  const r = Math.floor(i / 8);
                  const c = i % 8;
                  const w = cell(r, c);
                  return (
                    <div
                      key={i}
                      style={{
                        width: 17,
                        height: 17,
                        borderRadius: 4,
                        backgroundColor: `rgba(30, 58, 110, ${0.1 + 0.82 * w})`,
                      }}
                    />
                  );
                })}
              </div>
              <div style={{ fontFamily: sans, fontSize: 28, lineHeight: 1.35, color: theme.ink, fontWeight: 600, maxWidth: 250 }}>
                Attention is one big N×N matrix
              </div>
            </div>
          </div>
          <div
            style={{
              width: 554,
              height: 252,
              borderRadius: 18,
              backgroundColor: theme.panel,
              border: `1.5px solid ${theme.ruleStrong}`,
              padding: "26px 32px",
              boxSizing: "border-box",
              ...riseIn(frame, 54),
            }}
          >
            <div style={{ fontFamily: sans, fontSize: 20, color: theme.muted, letterSpacing: 1.8, textTransform: "uppercase", fontWeight: 600 }}>
              Compute-bound
            </div>
            <div style={{ marginTop: 26 }}>
              <div style={{ display: "flex", justifyContent: "space-between", fontFamily: sans, fontSize: 24, color: theme.ink2, marginBottom: 8 }}>
                <span>compute</span>
                <span style={{ fontWeight: 700, color: theme.accent }}>the limit</span>
              </div>
              <div style={{ height: 26, borderRadius: 8, backgroundColor: theme.code, overflow: "hidden" }}>
                <div style={{ height: 26, width: `${computeBar * 100}%`, borderRadius: 8, backgroundColor: theme.accent }} />
              </div>
            </div>
            <div style={{ marginTop: 26 }}>
              <div style={{ display: "flex", justifyContent: "space-between", fontFamily: sans, fontSize: 24, color: theme.ink2, marginBottom: 8 }}>
                <span>memory traffic</span>
                <span style={{ color: theme.muted }}>barely matters</span>
              </div>
              <div style={{ height: 26, borderRadius: 8, backgroundColor: theme.code, overflow: "hidden" }}>
                <div style={{ height: 26, width: `${memBar * 100}%`, borderRadius: 8, backgroundColor: theme.warm }} />
              </div>
            </div>
          </div>
        </div>
      </div>
    </SceneFrame>
  );
};

const DecodeScene: React.FC = () => {
  const frame = useCurrentFrame();
  const cardLeft = (i: number) => 14 + i * 206;
  const cardCenter = (i: number) => 92 + i * 206;
  const idxPos = frame >= 74 ? Math.floor((frame - 74) / 12) : -1;
  const active = idxPos >= 0 ? idxPos % 6 : -1;
  const cyc = frame >= 74 ? (((frame - 74) % 72) / 72) * 4 : 0;
  const dotX = cardCenter(0) + cyc * 206;
  const dotOpacity = frame >= 74 ? interpolate(cyc, [0, 0.2, 3.8, 4], [0, 1, 1, 0], clamp) : 0;
  const railProgress = interpolate(frame, [78, 188], [0, 1], clamp);
  const cursorX = 44 + railProgress * 1012;
  return (
    <SceneFrame
      step={3}
      total={5}
      section={SECTION}
      accent={theme.warm}
      title="Decode: one at a time"
      text="Decode emits one token per pass along a serial chain: 512 output tokens mean 512 steps, and no step can start before the last one ends."
    >
      <div style={{ position: "absolute", left: 0, top: 14, width: 470 }}>
        <Interactive.Div
          name="Decode heading"
          style={{
            fontFamily: serif,
            fontSize: 102,
            lineHeight: 1,
            fontWeight: 700,
            color: theme.warm,
            letterSpacing: "-1.5px",
            ...riseIn(frame, 0),
          }}
        >
          Decode
        </Interactive.Div>
        <div style={{ fontFamily: sans, fontSize: 32, lineHeight: 1.3, color: theme.ink2, marginTop: 18, maxWidth: 430, ...riseIn(frame, 8) }}>
          One token per pass, along a serial chain.
        </div>
        <div style={{ marginTop: 48, ...riseIn(frame, 18) }}>
          <div style={{ fontFamily: sans, fontSize: 68, fontWeight: 700, color: theme.ink, letterSpacing: "-1px", lineHeight: 1 }}>×512 steps</div>
          <div style={{ fontFamily: sans, fontSize: 24, color: theme.muted, marginTop: 10 }}>for 512 output tokens</div>
        </div>
        <div style={{ fontFamily: sans, fontSize: 27, lineHeight: 1.4, color: theme.ink2, marginTop: 36, maxWidth: 420, ...riseIn(frame, 30) }}>
          No step can start before the last one ends.
        </div>
      </div>

      <div style={{ position: "absolute", left: 520, top: 0, width: 1208, height: 700 }}>
        {Array.from({ length: 5 }, (_, i) => {
          const appear = interpolate(frame, [8 + i * 11, 22 + i * 11], [0, 1], { ...clamp, easing: easeOut });
          const isActive = active === i;
          return (
            <div
              key={i}
              style={{
                position: "absolute",
                left: cardLeft(i),
                top: 60,
                width: 156,
                height: 124,
                borderRadius: 18,
                backgroundColor: isActive ? theme.warmSoft : theme.panel,
                border: `${isActive ? 3.5 : 2.5}px solid ${isActive ? theme.warm : theme.ruleStrong}`,
                display: "flex",
                flexDirection: "column",
                alignItems: "center",
                justifyContent: "center",
                boxSizing: "border-box",
                opacity: appear * (active === -1 || isActive || idxPos < 0 ? 1 : 0.62),
                translate: `0px ${interpolate(appear, [0, 1], [26, 0])}px`,
                scale: isActive ? 1.05 : 1,
              }}
            >
              <div style={{ fontFamily: sans, fontSize: 30, fontWeight: 700, color: isActive ? theme.warm : theme.ink }}>step {i + 1}</div>
              <div style={{ fontFamily: sans, fontSize: 23, color: theme.ink2, marginTop: 8 }}>1 token</div>
            </div>
          );
        })}
        <div style={{ position: "absolute", left: 1024, top: 96, fontFamily: sans, fontSize: 34, fontWeight: 700, color: theme.warm, opacity: interpolate(frame, [58, 74], [0, 1], clamp) }}>
          ×512 steps
        </div>
        <svg width={1208} height={260} viewBox="0 0 1208 260" style={{ position: "absolute", left: 0, top: 0 }}>
          {Array.from({ length: 4 }, (_, i) => {
            const draw = interpolate(frame, [32 + i * 9, 44 + i * 9], [0, 1], clamp);
            const x1 = cardLeft(i) + 162;
            const x2 = cardLeft(i) + 200;
            return (
              <g key={i}>
                <line x1={x1} y1={122} x2={x2} y2={122} stroke={theme.muted} strokeWidth={2.5} strokeDasharray={38} strokeDashoffset={38 * (1 - draw)} opacity={draw > 0.02 ? 1 : 0} />
                <polygon points={`${x2 + 6},122 ${x2 - 6},115 ${x2 - 6},129`} fill={theme.muted} opacity={draw > 0.6 ? 1 : 0} />
              </g>
            );
          })}
          <circle cx={dotX} cy={122} r={14} fill={theme.panel} stroke={theme.warm} strokeWidth={4} opacity={dotOpacity} />
        </svg>

        <div
          style={{
            position: "absolute",
            left: 14,
            top: 330,
            width: 1160,
            height: 300,
            borderRadius: 20,
            backgroundColor: theme.panel,
            border: `1.5px solid ${theme.ruleStrong}`,
            padding: "30px 40px",
            boxSizing: "border-box",
            ...riseIn(frame, 48),
          }}
        >
          <div style={{ fontFamily: sans, fontSize: 20, color: theme.muted, letterSpacing: 1.8, textTransform: "uppercase", fontWeight: 600 }}>
            Serial dependency
          </div>
          <svg width={1080} height={110} viewBox="0 0 1080 110" style={{ marginTop: 12 }}>
            <line x1={44} y1={40} x2={1056} y2={40} stroke={theme.ruleStrong} strokeWidth={2} />
            {Array.from({ length: 36 }, (_, i) => {
              const tx = 44 + i * 28.9;
              const passed = interpolate(cursorX, [tx - 24, tx + 24], [0, 1], clamp);
              return (
                <g key={i}>
                  <line x1={tx} y1={i % 4 === 0 ? 22 : 30} x2={tx} y2={58} stroke={theme.ruleStrong} strokeWidth={2} />
                  <line x1={tx} y1={i % 4 === 0 ? 22 : 30} x2={tx} y2={58} stroke={theme.accent} strokeWidth={2.5} opacity={passed} />
                </g>
              );
            })}
            <line x1={cursorX} y1={12} x2={cursorX} y2={68} stroke={theme.warm} strokeWidth={3} opacity={frame > 74 ? 1 : 0} />
            <circle cx={cursorX} cy={40} r={8} fill={theme.warm} opacity={frame > 74 ? 1 : 0} />
            <text x={44} y={96} fontFamily={sans} fontSize={24} fill={theme.ink2}>
              512 passes, one after another
            </text>
            <text x={1056} y={96} textAnchor="end" fontFamily={sans} fontSize={24} fill={theme.muted}>
              no overlap
            </text>
          </svg>
          <div style={{ display: "flex", gap: 18, marginTop: 8 }}>
            {["step 1", "step 2", "step 3", "…"].map((label, i) => (
              <div
                key={label}
                style={{
                  fontFamily: sans,
                  fontSize: 24,
                  fontWeight: 600,
                  color: theme.warm,
                  backgroundColor: theme.warmSoft,
                  border: `1.5px solid ${theme.warm}`,
                  borderRadius: 10,
                  padding: "8px 18px",
                  opacity: interpolate(frame, [60 + i * 8, 72 + i * 8], [0, 1], clamp),
                }}
              >
                {label}
              </div>
            ))}
          </div>
        </div>
      </div>
    </SceneFrame>
  );
};

const ReadsScene: React.FC = () => {
  const frame = useCurrentFrame();
  const scanPhase = ((frame + 10) % 130) / 130;
  const computeBar = interpolate(frame, [64, 102], [0, 0.045], { ...clamp, easing: easeOut });
  const memBar = interpolate(frame, [70, 108], [0, 1], { ...clamp, easing: easeOut });
  return (
    <SceneFrame
      step={4}
      total={5}
      section={SECTION}
      accent={theme.warm}
      title="What each decode step reads"
      text="Each step does tiny maths but re-reads about 16 GB of weights plus the whole KV cache: little compute, huge memory traffic."
    >
      <div style={{ position: "absolute", left: 0, top: 14, width: 470 }}>
        <Interactive.Div
          name="Reads heading"
          style={{
            fontFamily: serif,
            fontSize: 64,
            lineHeight: 1.05,
            fontWeight: 700,
            color: theme.ink,
            letterSpacing: "-0.8px",
            ...riseIn(frame, 0),
          }}
        >
          What each step reads
        </Interactive.Div>
        <div style={{ fontFamily: sans, fontSize: 30, lineHeight: 1.3, color: theme.ink2, marginTop: 18, maxWidth: 430, ...riseIn(frame, 8) }}>
          Decode is memory-bandwidth bound.
        </div>
        <div style={{ marginTop: 46, ...riseIn(frame, 18) }}>
          <div style={{ fontFamily: sans, fontSize: 78, fontWeight: 700, color: theme.warm, letterSpacing: "-1.5px", lineHeight: 1 }}>16 GB</div>
          <div style={{ fontFamily: sans, fontSize: 24, color: theme.muted, marginTop: 10 }}>of weights re-read every step</div>
        </div>
        <div style={{ marginTop: 34, ...riseIn(frame, 28) }}>
          <div style={{ fontFamily: sans, fontSize: 46, fontWeight: 700, color: theme.ink, letterSpacing: "-0.5px", lineHeight: 1 }}>16 GFLOPs</div>
          <div style={{ fontFamily: sans, fontSize: 24, color: theme.muted, marginTop: 10 }}>of maths — negligible by comparison</div>
        </div>
      </div>

      <div style={{ position: "absolute", left: 520, top: 0, width: 1208, height: 700 }}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "baseline", opacity: interpolate(frame, [4, 18], [0, 1], clamp) }}>
          <span style={{ fontFamily: sans, fontSize: 22, color: theme.muted, letterSpacing: 1.8, textTransform: "uppercase", fontWeight: 600 }}>
            Weights · 32 layers
          </span>
          <span style={{ fontFamily: sans, fontSize: 24, color: theme.warm, fontWeight: 600 }}>re-read every decode step</span>
        </div>
        <div style={{ display: "flex", gap: 6, marginTop: 14, height: 132 }}>
          {Array.from({ length: 32 }, (_, i) => {
            const appear = interpolate(frame, [i * 0.9, i * 0.9 + 12], [0, 1], clamp);
            const d = Math.abs((i + 0.5) / 32 - scanPhase);
            const boost = Math.max(0, 1 - d * 5.5);
            return (
              <div
                key={i}
                style={{
                  flex: 1,
                  borderRadius: 9,
                  backgroundColor: `rgba(30, 58, 110, ${0.14 + 0.8 * boost})`,
                  border: `1.5px solid ${theme.accent}`,
                  opacity: appear,
                  scale: interpolate(appear, [0, 1], [0.7, 1]),
                }}
              />
            );
          })}
        </div>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginTop: 18, opacity: interpolate(frame, [30, 46], [0, 1], clamp) }}>
          <span style={{ fontFamily: sans, fontSize: 26, color: theme.ink2 }}>A moving scan of the whole model, every single step</span>
          <span style={{ fontFamily: sans, fontSize: 25, fontWeight: 600, color: theme.warm, backgroundColor: theme.warmSoft, border: `1.5px solid ${theme.warm}`, borderRadius: 10, padding: "8px 18px" }}>
            + the whole KV cache
          </span>
        </div>

        <div
          style={{
            position: "absolute",
            left: 0,
            top: 292,
            width: 1160,
            height: 330,
            borderRadius: 20,
            backgroundColor: theme.panel,
            border: `1.5px solid ${theme.ruleStrong}`,
            padding: "30px 40px",
            boxSizing: "border-box",
            ...riseIn(frame, 46),
          }}
        >
          <div style={{ fontFamily: sans, fontSize: 20, color: theme.muted, letterSpacing: 1.8, textTransform: "uppercase", fontWeight: 600 }}>
            Work per decode step
          </div>
          <div style={{ marginTop: 26 }}>
            <div style={{ display: "flex", justifyContent: "space-between", fontFamily: sans, fontSize: 26, color: theme.ink2, marginBottom: 10 }}>
              <span>compute · 16 GFLOPs</span>
              <span style={{ color: theme.accent, fontWeight: 700 }}>tiny</span>
            </div>
            <div style={{ height: 30, borderRadius: 9, backgroundColor: theme.code, overflow: "hidden" }}>
              <div style={{ height: 30, width: `${computeBar * 100}%`, minWidth: 14, borderRadius: 9, backgroundColor: theme.accent }} />
            </div>
          </div>
          <div style={{ marginTop: 28 }}>
            <div style={{ display: "flex", justifyContent: "space-between", fontFamily: sans, fontSize: 26, color: theme.ink2, marginBottom: 10 }}>
              <span>memory · ~16 GB</span>
              <span style={{ color: theme.warm, fontWeight: 700 }}>the bottleneck</span>
            </div>
            <div style={{ height: 30, borderRadius: 9, backgroundColor: theme.code, overflow: "hidden" }}>
              <div style={{ height: 30, width: `${memBar * 100}%`, borderRadius: 9, backgroundColor: theme.warm }} />
            </div>
          </div>
          <div style={{ fontFamily: sans, fontSize: 30, fontWeight: 700, color: theme.warm, marginTop: 26, opacity: interpolate(frame, [100, 118], [0, 1], clamp) }}>
            little compute, huge traffic
          </div>
        </div>
      </div>
    </SceneFrame>
  );
};

const CeilingScene: React.FC = () => {
  const frame = useCurrentFrame();
  const ms = interpolate(frame, [16, 52], [0, 4.8], { ...clamp, easing: easeOut });
  const tok = Math.round(interpolate(frame, [52, 88], [0, 210], { ...clamp, easing: easeOut }));
  return (
    <SceneFrame
      step={5}
      total={5}
      section={SECTION}
      accent={theme.accent}
      title="The bandwidth ceiling"
      text="Step time is bytes moved ÷ bandwidth: 16 GB ÷ 3.35 TB/s ≈ 4.8 ms — a single-stream ceiling near 210 tokens/s."
    >
      <div style={{ position: "absolute", left: 0, top: 14, width: 430 }}>
        <Interactive.Div
          name="Ceiling heading"
          style={{
            fontFamily: serif,
            fontSize: 66,
            lineHeight: 1.05,
            fontWeight: 700,
            color: theme.ink,
            letterSpacing: "-0.8px",
            ...riseIn(frame, 0),
          }}
        >
          The bandwidth ceiling
        </Interactive.Div>
        <div style={{ fontFamily: sans, fontSize: 30, lineHeight: 1.35, color: theme.ink2, marginTop: 20, maxWidth: 400, ...riseIn(frame, 8) }}>
          Decode step time is not a compute problem. It is bytes moved ÷ bandwidth.
        </div>
      </div>

      <div style={{ position: "absolute", left: 500, top: 0, width: 1228, height: 700 }}>
        <div
          style={{
            height: 262,
            borderRadius: 22,
            backgroundColor: theme.panel,
            border: `1.5px solid ${theme.ruleStrong}`,
            padding: "36px 44px",
            boxSizing: "border-box",
            ...riseIn(frame, 10),
          }}
        >
          <div style={{ fontFamily: mono, fontSize: 28, color: theme.muted, letterSpacing: 0.5 }}>
            step time = bytes moved ÷ bandwidth
          </div>
          <div style={{ display: "flex", alignItems: "baseline", gap: 20, marginTop: 30 }}>
            <span style={{ fontFamily: sans, fontSize: 44, color: theme.ink2 }}>16 GB ÷ 3.35 TB/s ≈</span>
            <span style={{ fontFamily: sans, fontSize: 118, fontWeight: 700, lineHeight: 1, color: theme.ink, letterSpacing: "-2px", fontVariantNumeric: "tabular-nums" }}>
              {ms.toFixed(1)}
            </span>
            <span style={{ fontFamily: sans, fontSize: 48, fontWeight: 600, color: theme.ink2 }}>ms</span>
          </div>
        </div>

        <div style={{ display: "flex", gap: 26, marginTop: 28 }}>
          <div
            style={{
              width: 520,
              height: 256,
              borderRadius: 20,
              backgroundColor: theme.accentSoft,
              border: `2.5px solid ${theme.accent}`,
              padding: "30px 36px",
              boxSizing: "border-box",
              ...riseIn(frame, 42),
            }}
          >
            <div style={{ fontFamily: sans, fontSize: 20, color: theme.accent, letterSpacing: 1.8, textTransform: "uppercase", fontWeight: 700 }}>
              Single-stream ceiling
            </div>
            <div style={{ display: "flex", alignItems: "baseline", gap: 16, marginTop: 20 }}>
              <span style={{ fontFamily: sans, fontSize: 96, fontWeight: 700, lineHeight: 1, color: theme.accent, letterSpacing: "-2px", fontVariantNumeric: "tabular-nums" }}>
                ≈ {tok}
              </span>
              <span style={{ fontFamily: sans, fontSize: 36, fontWeight: 600, color: theme.accent }}>tokens/s</span>
            </div>
            <div style={{ fontFamily: sans, fontSize: 24, color: theme.ink2, marginTop: 18 }}>ignoring KV reads</div>
          </div>
          <div
            style={{
              width: 682,
              height: 256,
              borderRadius: 20,
              backgroundColor: theme.panel,
              border: `1.5px solid ${theme.ruleStrong}`,
              padding: "30px 38px",
              boxSizing: "border-box",
              ...riseIn(frame, 52),
            }}
          >
            <div style={{ fontFamily: sans, fontSize: 20, color: theme.muted, letterSpacing: 1.8, textTransform: "uppercase", fontWeight: 600 }}>
              The two numbers in every SLO
            </div>
            <div style={{ fontFamily: sans, fontSize: 36, fontWeight: 700, color: theme.ink, marginTop: 22 }}>
              TTFT <span style={{ color: theme.accent }}>≈ prefill latency</span>
            </div>
            <div style={{ fontFamily: sans, fontSize: 36, fontWeight: 700, color: theme.ink, marginTop: 14 }}>
              TPOT <span style={{ color: theme.warm }}>≈ decode step latency</span>
            </div>
            <div style={{ fontFamily: sans, fontSize: 24, color: theme.muted, marginTop: 20 }}>
              Every optimization in this book moves one of these two.
            </div>
          </div>
        </div>
      </div>
    </SceneFrame>
  );
};

export const PrefillDecode: React.FC = () => {
  return (
    <AbsoluteFill>
      <Series>
        <Series.Sequence durationInFrames={100}>
          <TitleScene />
        </Series.Sequence>
        <Series.Sequence durationInFrames={200}>
          <PrefillScene />
        </Series.Sequence>
        <Series.Sequence durationInFrames={200}>
          <DecodeScene />
        </Series.Sequence>
        <Series.Sequence durationInFrames={200}>
          <ReadsScene />
        </Series.Sequence>
        <Series.Sequence durationInFrames={140}>
          <CeilingScene />
        </Series.Sequence>
      </Series>
    </AbsoluteFill>
  );
};
