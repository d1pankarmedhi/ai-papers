import type { ReactNode } from "react";
import { AbsoluteFill, Easing, Interactive, interpolate, useCurrentFrame } from "remotion";
import { clamp, mono, sans, serif, theme } from "../theme";

export const easeOut = Easing.bezier(0.16, 1, 0.3, 1);

const pad = (n: number) => String(n).padStart(2, "0");

export const Backdrop: React.FC = () => {
  return (
    <>
      <AbsoluteFill style={{ backgroundColor: theme.paper }} />
      <AbsoluteFill
        style={{
          backgroundImage: `radial-gradient(circle, ${theme.rule} 1.8px, transparent 2.2px)`,
          backgroundSize: "42px 42px",
          opacity: 0.55,
        }}
      />
    </>
  );
};

export const Header: React.FC<{ section: string }> = ({ section }) => {
  const frame = useCurrentFrame();
  return (
    <div
      style={{
        position: "absolute",
        left: 96,
        top: 50,
        width: 1728,
        display: "flex",
        justifyContent: "space-between",
        fontFamily: sans,
        fontSize: 20,
        letterSpacing: 2.2,
        textTransform: "uppercase",
        color: theme.muted,
        fontWeight: 600,
        opacity: interpolate(frame, [0, 14], [0, 1], clamp),
      }}
    >
      <span>LLM inference from first principles</span>
      <span>{section}</span>
    </div>
  );
};

export const TitleFrame: React.FC<{
  kicker: string;
  section: string;
  title: ReactNode;
  subtitle: string;
  children?: ReactNode;
}> = ({ kicker, section, title, subtitle, children }) => {
  const frame = useCurrentFrame();
  const rise = interpolate(frame, [4, 28], ["0px 44px", "0px 0px"], {
    ...clamp,
    easing: easeOut,
  });
  const titleOpacity = interpolate(frame, [4, 24], [0, 1], clamp);
  const subRise = interpolate(frame, [14, 38], ["0px 24px", "0px 0px"], {
    ...clamp,
    easing: easeOut,
  });
  const subOpacity = interpolate(frame, [14, 32], [0, 1], clamp);
  return (
    <AbsoluteFill>
      <Backdrop />
      <Header section={section} />
      <div
        style={{
          position: "absolute",
          left: 96,
          top: 0,
          width: 1728,
          height: 1080,
          display: "flex",
          alignItems: "center",
          gap: 80,
        }}
      >
        <div style={{ width: children ? 880 : 1400 }}>
          <div
            style={{
              fontFamily: sans,
              fontSize: 24,
              fontWeight: 700,
              letterSpacing: 3,
              textTransform: "uppercase",
              color: theme.accent,
              opacity: titleOpacity,
            }}
          >
            {kicker}
          </div>
          <Interactive.Div
            name="Video title"
            style={{
              fontFamily: serif,
              fontSize: 122,
              lineHeight: 1.0,
              letterSpacing: "-2px",
              color: theme.ink,
              marginTop: 22,
              fontWeight: 700,
              opacity: titleOpacity,
              translate: rise,
            }}
          >
            {title}
          </Interactive.Div>
          <Interactive.Div
            name="Video subtitle"
            style={{
              fontFamily: sans,
              fontSize: 36,
              lineHeight: 1.35,
              color: theme.ink2,
              marginTop: 32,
              maxWidth: 800,
              opacity: subOpacity,
              translate: subRise,
            }}
          >
            {subtitle}
          </Interactive.Div>
        </div>
        {children ? (
          <div style={{ flex: 1, position: "relative", height: 760 }}>{children}</div>
        ) : null}
      </div>
    </AbsoluteFill>
  );
};

export const SceneFrame: React.FC<{
  step: number;
  total: number;
  title: string;
  text: string;
  section: string;
  accent?: string;
  children: ReactNode;
}> = ({ step, total, title, text, section, accent = theme.accent, children }) => {
  const frame = useCurrentFrame();
  const contentOpacity = interpolate(frame, [2, 16], [0, 1], clamp);
  const contentTranslate = interpolate(frame, [2, 18], ["0px 24px", "0px 0px"], {
    ...clamp,
    easing: easeOut,
  });
  const capOpacity = interpolate(frame, [6, 22], [0, 1], clamp);
  const capTranslate = interpolate(frame, [6, 22], ["0px 14px", "0px 0px"], {
    ...clamp,
    easing: easeOut,
  });
  return (
    <AbsoluteFill>
      <Backdrop />
      <Header section={section} />
      <div
        style={{
          position: "absolute",
          left: 96,
          top: 112,
          width: 1728,
          height: 700,
          opacity: contentOpacity,
          translate: contentTranslate,
        }}
      >
        {children}
      </div>
      <div
        style={{
          position: "absolute",
          left: 96,
          top: 836,
          width: 1728,
          display: "flex",
          gap: 30,
          borderTop: `1.5px solid ${theme.ruleStrong}`,
          paddingTop: 20,
          opacity: capOpacity,
          translate: capTranslate,
        }}
      >
        <div style={{ width: 112, flexShrink: 0 }}>
          <div
            style={{
              fontFamily: mono,
              fontSize: 24,
              fontWeight: 700,
              color: accent,
              letterSpacing: 1.5,
            }}
          >
            {pad(step)} / {pad(total)}
          </div>
          <div
            style={{
              fontFamily: sans,
              fontSize: 18,
              fontWeight: 600,
              letterSpacing: 2.2,
              textTransform: "uppercase",
              color: theme.muted,
              marginTop: 6,
            }}
          >
            step
          </div>
        </div>
        <div style={{ flex: 1 }}>
          <Interactive.Div
            name="Step title"
            style={{
              fontFamily: sans,
              fontSize: 32,
              fontWeight: 700,
              color: theme.ink,
              lineHeight: 1.2,
              letterSpacing: -0.2,
            }}
          >
            {title}
          </Interactive.Div>
          <Interactive.Div
            name="Step caption"
            style={{
              fontFamily: sans,
              fontSize: 27,
              lineHeight: 1.34,
              color: theme.ink2,
              marginTop: 8,
              maxWidth: 1580,
            }}
          >
            {text}
          </Interactive.Div>
        </div>
      </div>
    </AbsoluteFill>
  );
};
