import {
  AbsoluteFill,
  Easing,
  Interactive,
  Series,
  interpolate,
  spring,
  useCurrentFrame,
} from "remotion";
import { SceneFrame, TitleFrame, easeOut } from "../components/SceneFrame";
import { clamp, mono, sans, serif, theme } from "../theme";

const SECTION = "§9 · CONTINUOUS BATCHING";
const STEPS = 5;
const DURATION = 850;

const X0 = 150;
const STEP_W = 118;
const BAR_H = 52;
const ROWS = [60, 132, 204, 276];
const FINISH_REQUEST = [7, 9, 11, 10];
const FINISH_CONTINUOUS = [3, 5, 7, 9];
const BAR_COLORS = [theme.accent, theme.green, theme.warm, theme.muted];

const stepX = (step: number) => X0 + step * STEP_W;

const riseIn = (frame: number, start: number) => ({
  opacity: interpolate(frame, [start, start + 14], [0, 1], clamp),
  translate: interpolate(frame, [start, start + 18], ["0px 26px", "0px 0px"], {
    ...clamp,
    easing: easeOut,
  }),
});

const GanttBase: React.FC = () => (
  <>
    {Array.from({ length: 13 }, (_, k) => (
      <line key={k} x1={X0 + k * STEP_W} y1={44} x2={X0 + k * STEP_W} y2={350} stroke={theme.rule} strokeWidth={1.5} />
    ))}
    <line x1={X0} y1={350} x2={X0 + 12 * STEP_W} y2={350} stroke={theme.ruleStrong} strokeWidth={2} />
    {Array.from({ length: 12 }, (_, k) => (
      <text key={k} x={X0 + (k + 0.5) * STEP_W} y={28} textAnchor="middle" fontFamily={sans} fontSize={24} fill={theme.muted}>
        {k + 1}
      </text>
    ))}
    {ROWS.map((y, i) => (
      <text key={i} x={126} y={y + 35} textAnchor="end" fontFamily={sans} fontSize={28} fill={theme.ink}>
        Request {i + 1}
      </text>
    ))}
  </>
);

const SceneHeading: React.FC<{ title: string; note: string; opacity?: number }> = ({ title, note, opacity = 1 }) => (
  <div style={{ position: "absolute", left: 0, top: 0, display: "flex", alignItems: "baseline", gap: 24, opacity }}>
    <span style={{ fontFamily: serif, fontSize: 54, fontWeight: 700, color: theme.ink, letterSpacing: "-0.6px" }}>{title}</span>
    <span style={{ fontFamily: sans, fontSize: 25, color: theme.muted }}>{note}</span>
  </div>
);

const TitleScene: React.FC = () => {
  const frame = useCurrentFrame();
  return (
    <TitleFrame
      kicker="LLM inference · §9"
      section={SECTION}
      title={
        <>
          Continuous
          <br />
          Batching
        </>
      }
      subtitle="Why request-level batches leave the GPU idle — and how scheduling every single decode step fixes it."
    >
      <div style={{ position: "absolute", left: 0, top: 130, width: 720 }}>
        {FINISH_REQUEST.map((finish, i) => {
          const grow = interpolate(frame, [18 + i * 6, 54 + i * 6], [0, 1], { ...clamp, easing: easeOut });
          const tail = interpolate(frame, [62 + i * 6, 92 + i * 6], [0, 1], { ...clamp, easing: easeOut });
          return (
            <div key={i} style={{ display: "flex", alignItems: "center", gap: 18, marginBottom: 20 }}>
              <span style={{ width: 106, fontFamily: sans, fontSize: 22, color: theme.muted, textAlign: "right" }}>req {i + 1}</span>
              <div style={{ position: "relative", width: 560, height: 44, borderRadius: 8, backgroundColor: theme.code, border: `1.5px solid ${theme.rule}` }}>
                <div style={{ position: "absolute", left: 0, top: 0, height: 44, width: (finish / 12) * 560 * grow, borderRadius: 8, backgroundColor: theme.accent }} />
                {finish < 11 ? (
                  <div
                    style={{
                      position: "absolute",
                      left: (finish / 12) * 560,
                      top: 0,
                      height: 44,
                      width: ((11 - finish) / 12) * 560 * tail,
                      borderRadius: 8,
                      backgroundColor: theme.warmSoft,
                      border: `2px dashed ${theme.warm}`,
                      boxSizing: "border-box",
                    }}
                  />
                ) : null}
              </div>
            </div>
          );
        })}
        <div style={{ marginLeft: 124, marginTop: 10, fontFamily: sans, fontSize: 22, color: theme.warm, opacity: interpolate(frame, [84, 100], [0, 1], clamp) }}>
          warm blocks = padded, wasted compute
        </div>
      </div>
    </TitleFrame>
  );
};

const RequestLevelScene: React.FC = () => {
  const frame = useCurrentFrame();
  const callouts = [
    { n: "1", text: "all start together", at: 22 },
    { n: "2", text: "each runs to its own length", at: 96 },
    { n: "3", text: "batch waits for the slowest", at: 156 },
  ];
  return (
    <SceneFrame
      step={2}
      total={STEPS}
      section={SECTION}
      accent={theme.warm}
      title="All four start together"
      text="Request-level batching queues until a full group forms, then runs every request to completion: req 1 finishes at step 7, req 2 at 9, req 4 at 10 — the longest, req 3, runs to step 11."
    >
      <SceneHeading title="Request-level batching" note="one group, one barrier at the end" />
      <svg width={1728} height={440} viewBox="0 0 1728 440" style={{ position: "absolute", left: 0, top: 74 }}>
        <GanttBase />
        <line x1={X0} y1={44} x2={X0} y2={350} stroke={theme.warm} strokeWidth={3} opacity={interpolate(frame, [4, 18], [0, 1], clamp)} />
        {ROWS.map((y, i) => {
          const finish = FINISH_REQUEST[i];
          const grow = interpolate(frame, [14 + i * 8, 82 + i * 8], [0, 1], { ...clamp, easing: Easing.out(Easing.cubic) });
          const labelOpacity = interpolate(frame, [82 + i * 8, 94 + i * 8], [0, 1], clamp);
          const tailOn = finish < 11;
          const tail = tailOn ? interpolate(frame, [100 + i * 10, 146 + i * 10], [0, 1], { ...clamp, easing: easeOut }) : 0;
          return (
            <g key={i}>
              <rect x={X0} y={y} width={finish * STEP_W * grow} height={BAR_H} rx={9} fill={theme.accent} />
              <text x={stepX(finish) + 14} y={y + 35} fontFamily={sans} fontSize={23} fill={theme.ink2} opacity={labelOpacity}>
                step {finish}
              </text>
              {tailOn ? (
                <rect
                  x={stepX(finish)}
                  y={y}
                  width={(11 - finish) * STEP_W * tail}
                  height={BAR_H}
                  rx={9}
                  fill={theme.warmSoft}
                  stroke={theme.warm}
                  strokeWidth={2.5}
                  strokeDasharray="10 8"
                />
              ) : null}
            </g>
          );
        })}
        <text x={stepX(7) + 24} y={ROWS[0] + 34} fontFamily={sans} fontSize={24} fontWeight={600} fill={theme.warm} opacity={interpolate(frame, [132, 146], [0, 1], clamp)}>
          padded / wasted
        </text>
      </svg>
      <div style={{ position: "absolute", left: 0, top: 560, width: 1728, display: "flex", alignItems: "center", gap: 22 }}>
        {callouts.map((c, i) => (
          <div key={c.n} style={{ display: "flex", alignItems: "center", gap: 22 }}>
            <div
              style={{
                display: "flex",
                alignItems: "center",
                gap: 16,
                padding: "18px 26px",
                borderRadius: 16,
                backgroundColor: theme.panel,
                border: `1.5px solid ${theme.ruleStrong}`,
                ...riseIn(frame, c.at),
              }}
            >
              <span style={{ fontFamily: mono, fontSize: 24, fontWeight: 700, color: theme.warm }}>{c.n}</span>
              <span style={{ fontFamily: sans, fontSize: 28, color: theme.ink, fontWeight: 600 }}>{c.text}</span>
            </div>
            {i < callouts.length - 1 ? (
              <span style={{ fontFamily: sans, fontSize: 30, color: theme.muted, opacity: interpolate(frame, [c.at + 14, c.at + 26], [0, 1], clamp) }}>→</span>
            ) : null}
          </div>
        ))}
      </div>
    </SceneFrame>
  );
};

const WasteScene: React.FC = () => {
  const frame = useCurrentFrame();
  const wasted = Math.round(interpolate(frame, [16, 50], [0, 7], { ...clamp, easing: easeOut }));
  const tails = [
    { req: 1, n: 4, at: 20 },
    { req: 2, n: 2, at: 30 },
    { req: 4, n: 1, at: 40 },
  ];
  return (
    <SceneFrame
      step={3}
      total={STEPS}
      section={SECTION}
      accent={theme.warm}
      title="Finished slots are padded"
      text="After a request finishes its slot sits padded, not reused: 7 of 44 slot-steps are wasted compute while the batch waits for request 3."
    >
      <SceneHeading title="Where the compute goes" note="warm = reserved but idle" />
      <svg width={1728} height={440} viewBox="0 0 1728 440" style={{ position: "absolute", left: 0, top: 74 }}>
        <GanttBase />
        {ROWS.map((y, i) => {
          const finish = FINISH_REQUEST[i];
          const tailOn = finish < 11;
          const pulse = tailOn ? 0.5 + 0.5 * Math.sin((frame - 10) / 9 + i) : 0;
          return (
            <g key={i}>
              <rect x={X0} y={y} width={finish * STEP_W} height={BAR_H} rx={9} fill={theme.accent} opacity={0.28} />
              {tailOn ? (
                <rect
                  x={stepX(finish)}
                  y={y}
                  width={(11 - finish) * STEP_W}
                  height={BAR_H}
                  rx={9}
                  fill={theme.warmSoft}
                  stroke={theme.warm}
                  strokeWidth={2.5 + pulse * 1.5}
                  strokeDasharray="10 8"
                  opacity={interpolate(frame, [4 + i * 4, 18 + i * 4], [0.2, 1], clamp)}
                />
              ) : null}
            </g>
          );
        })}
        <text x={stepX(7) + 24} y={ROWS[0] + 34} fontFamily={sans} fontSize={24} fontWeight={600} fill={theme.warm}>
          padded / wasted
        </text>
      </svg>
      <div style={{ position: "absolute", left: 126, top: 548, display: "flex", alignItems: "center", gap: 54 }}>
        <div style={{ display: "flex", alignItems: "baseline", gap: 18 }}>
          <span style={{ fontFamily: sans, fontSize: 110, fontWeight: 700, color: theme.warm, lineHeight: 1, letterSpacing: "-2px", fontVariantNumeric: "tabular-nums" }}>
            {wasted}
          </span>
          <div>
            <div style={{ fontFamily: sans, fontSize: 30, fontWeight: 700, color: theme.ink }}>slot-steps wasted</div>
            <div style={{ fontFamily: sans, fontSize: 25, color: theme.muted, marginTop: 6 }}>of 44 total (16%) — the batch waits for request 3</div>
          </div>
        </div>
        <div style={{ display: "flex", gap: 18 }}>
          {tails.map((t) => (
            <div
              key={t.req}
              style={{
                padding: "16px 22px",
                borderRadius: 16,
                backgroundColor: theme.warmSoft,
                border: `2px solid ${theme.warm}`,
                ...riseIn(frame, t.at),
              }}
            >
              <div style={{ fontFamily: sans, fontSize: 26, fontWeight: 700, color: theme.warm }}>request {t.req}</div>
              <div style={{ fontFamily: sans, fontSize: 24, color: theme.ink2, marginTop: 2 }}>
                {t.n} padded {t.n === 1 ? "step" : "steps"}
              </div>
            </div>
          ))}
        </div>
      </div>
    </SceneFrame>
  );
};

const ContinuousScene: React.FC = () => {
  const frame = useCurrentFrame();
  const playhead = interpolate(frame, [84, 190], [0, 9.2], clamp);
  const playX = X0 + playhead * STEP_W;
  const playStep = Math.min(12, Math.max(1, Math.floor(playhead) + 1));
  const playOpacity = interpolate(frame, [80, 90], [0, 1], clamp);
  return (
    <SceneFrame
      step={4}
      total={STEPS}
      section={SECTION}
      accent={theme.green}
      title="Schedule every step"
      text="Continuous batching lets finished sequences leave and waiting ones join every step: req 1 leaves at step 3, req 2 at 5, req 3 at 7, req 4 at 9."
    >
      <SceneHeading title="Continuous batching" note="join and leave on every decode step" />
      <svg width={1728} height={440} viewBox="0 0 1728 440" style={{ position: "absolute", left: 0, top: 74 }}>
        <GanttBase />
        {ROWS.map((y, i) => {
          const finish = FINISH_CONTINUOUS[i];
          const grow = interpolate(frame, [10 + i * 9, 66 + i * 9], [0, 1], { ...clamp, easing: Easing.out(Easing.cubic) });
          const passFrame = 84 + (finish / 9.2) * 106;
          const labelOpacity = interpolate(frame, [passFrame, passFrame + 10], [0, 1], clamp);
          return (
            <g key={i}>
              <rect x={X0} y={y} width={finish * STEP_W * grow} height={BAR_H} rx={9} fill={BAR_COLORS[i]} />
              <text x={stepX(finish) + 14} y={y + 35} fontFamily={sans} fontSize={23} fill={theme.ink2} opacity={labelOpacity}>
                leaves · step {finish}
              </text>
            </g>
          );
        })}
        <g opacity={playOpacity}>
          <line x1={playX} y1={44} x2={playX} y2={350} stroke={theme.accent} strokeWidth={3} />
          <circle cx={playX} cy={44} r={8} fill={theme.accent} />
          <rect x={Math.min(1730 - 115, Math.max(4, playX - 54))} y={362} width={110} height={36} rx={9} fill={theme.accent} />
          <text x={Math.min(1730 - 115, Math.max(4, playX - 54)) + 55} y={387} textAnchor="middle" fontFamily={sans} fontSize={22} fontWeight={700} fill={theme.paper}>
            step {playStep}
          </text>
        </g>
      </svg>
      <div style={{ position: "absolute", left: 0, top: 570, width: 1728, display: "flex", gap: 22 }}>
        {[
          { text: "finished sequences leave", at: 30 },
          { text: "waiting ones join", at: 70 },
          { text: "no padding, ever", at: 110 },
        ].map((c) => (
          <div
            key={c.text}
            style={{
              padding: "18px 28px",
              borderRadius: 16,
              backgroundColor: theme.greenSoft,
              border: `2px solid ${theme.green}`,
              fontFamily: sans,
              fontSize: 28,
              fontWeight: 600,
              color: theme.green,
              ...riseIn(frame, c.at),
            }}
          >
            {c.text}
          </div>
        ))}
      </div>
    </SceneFrame>
  );
};

const ResultScene: React.FC = () => {
  const frame = useCurrentFrame();
  const bar1 = interpolate(frame, [10, 36], [0, 1], { ...clamp, easing: easeOut });
  const bar2 = interpolate(frame, [24, 50], [0, 1], { ...clamp, easing: easeOut });
  const pop = spring({ frame: frame - 46, fps: 30, config: { damping: 13, stiffness: 150 } });
  return (
    <SceneFrame
      step={5}
      total={STEPS}
      section={SECTION}
      accent={theme.green}
      title="No padding, more throughput"
      text="The batch grows and shrinks every step to fit whoever is live. Orca reported up to ~37× throughput over request-level baselines on GPT-3-175B."
    >
      <div style={{ position: "absolute", left: 0, top: 10, width: 760 }}>
        <Interactive.Div
          name="Comparison heading"
          style={{
            fontFamily: serif,
            fontSize: 56,
            fontWeight: 700,
            color: theme.ink,
            letterSpacing: "-0.6px",
            lineHeight: 1.1,
          }}
        >
          Same four requests, less waiting
        </Interactive.Div>
        <div style={{ marginTop: 44, ...riseIn(frame, 8) }}>
          <div style={{ display: "flex", justifyContent: "space-between", fontFamily: sans, fontSize: 26, color: theme.ink2, marginBottom: 10 }}>
            <span style={{ fontWeight: 600 }}>Request-level</span>
            <span style={{ color: theme.warm, fontWeight: 600 }}>all four done at step 11</span>
          </div>
          <div style={{ height: 48, borderRadius: 10, backgroundColor: theme.code, overflow: "hidden" }}>
            <div style={{ height: 48, width: `${bar1 * 100}%`, borderRadius: 10, backgroundColor: theme.warm }} />
          </div>
        </div>
        <div style={{ marginTop: 30, ...riseIn(frame, 20) }}>
          <div style={{ display: "flex", justifyContent: "space-between", fontFamily: sans, fontSize: 26, color: theme.ink2, marginBottom: 10 }}>
            <span style={{ fontWeight: 600 }}>Continuous</span>
            <span style={{ color: theme.accent, fontWeight: 600 }}>all four done at step 9</span>
          </div>
          <div style={{ height: 48, borderRadius: 10, backgroundColor: theme.code, overflow: "hidden" }}>
            <div style={{ height: 48, width: `${bar2 * (9 / 11) * 100}%`, borderRadius: 10, backgroundColor: theme.accent }} />
          </div>
        </div>
        <div style={{ display: "flex", alignItems: "center", gap: 22, marginTop: 44, ...riseIn(frame, 34) }}>
          <div style={{ padding: "20px 28px", borderRadius: 16, backgroundColor: theme.warmSoft, border: `2px solid ${theme.warm}` }}>
            <div style={{ fontFamily: sans, fontSize: 22, color: theme.warm, fontWeight: 700, letterSpacing: 1.4, textTransform: "uppercase" }}>Wasted slot-steps</div>
            <div style={{ fontFamily: sans, fontSize: 44, fontWeight: 700, color: theme.warm, marginTop: 4 }}>
              7 <span style={{ color: theme.muted, fontSize: 32 }}>→</span> <span style={{ color: theme.green }}>0</span>
            </div>
          </div>
          <div style={{ fontFamily: sans, fontSize: 27, lineHeight: 1.4, color: theme.ink2, maxWidth: 330 }}>
            Slots are reused the moment a request finishes.
          </div>
        </div>
      </div>

      <div style={{ position: "absolute", left: 836, top: 10, width: 892 }}>
        <div
          style={{
            borderRadius: 26,
            backgroundColor: theme.greenSoft,
            border: `2.5px solid ${theme.green}`,
            padding: "40px 44px",
            boxSizing: "border-box",
            opacity: pop,
            scale: interpolate(pop, [0, 1], [0.9, 1]),
          }}
        >
          <div style={{ fontFamily: sans, fontSize: 22, color: theme.green, fontWeight: 700, letterSpacing: 2, textTransform: "uppercase" }}>
            Orca · GPT-3-175B (2022)
          </div>
          <div style={{ display: "flex", alignItems: "baseline", gap: 20, marginTop: 18 }}>
            <span style={{ fontFamily: sans, fontSize: 118, fontWeight: 700, color: theme.green, lineHeight: 1, letterSpacing: "-2.5px" }}>~37×</span>
            <span style={{ fontFamily: sans, fontSize: 54, fontWeight: 700, color: theme.ink }}>throughput</span>
          </div>
          <div style={{ fontFamily: sans, fontSize: 30, lineHeight: 1.4, color: theme.ink2, marginTop: 18 }}>
            over request-level baselines at the same latency, by scheduling every decode step.
          </div>
        </div>
        <div style={{ display: "flex", gap: 20, marginTop: 32 }}>
          {["no padding", "batch grows and shrinks", "schedule every step"].map((label, i) => (
            <div
              key={label}
              style={{
                padding: "18px 26px",
                borderRadius: 16,
                backgroundColor: theme.panel,
                border: `1.5px solid ${theme.ruleStrong}`,
                fontFamily: sans,
                fontSize: 27,
                fontWeight: 600,
                color: theme.ink,
                ...riseIn(frame, 62 + i * 10),
              }}
            >
              {label}
            </div>
          ))}
        </div>
      </div>
    </SceneFrame>
  );
};

export const ContinuousBatching: React.FC = () => {
  return (
    <AbsoluteFill>
      <Series>
        <Series.Sequence durationInFrames={100}>
          <TitleScene />
        </Series.Sequence>
        <Series.Sequence durationInFrames={240}>
          <RequestLevelScene />
        </Series.Sequence>
        <Series.Sequence durationInFrames={120}>
          <WasteScene />
        </Series.Sequence>
        <Series.Sequence durationInFrames={220}>
          <ContinuousScene />
        </Series.Sequence>
        <Series.Sequence durationInFrames={170}>
          <ResultScene />
        </Series.Sequence>
      </Series>
    </AbsoluteFill>
  );
};

export const CONTINUOUS_DURATION = DURATION;
